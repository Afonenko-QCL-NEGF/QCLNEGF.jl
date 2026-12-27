module LinkedModularCandidateLimitTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const rule = (;level=5,guard_order=8,cell_rule=:resonance,cell_moments=true)
const step_options = (;quadrature=:adaptive,cell_level=rule.level,rule.guard_order,
    rule.cell_rule,rule.cell_moments,cell_support=:refine,check_pairs=true)

@testset "Цена сохранённых отметок и прежняя стоимость обращения к G" begin
    axis = (7,147,2)
    candidates = LT.linked_modular_cell_candidates_plan
    plan = LT.linked_modular_cell_plan
    @test candidates(axis...)==candidates(axis...;cell_candidate_limit=4096)
    upper = candidates(axis...;cell_candidate_limit=8192)
    @test upper.capacity==6762
    @test upper==candidates(axis...;cell_candidate_limit=typemax(Int))
    @test candidates(7,300,2;cell_candidate_limit=8192).capacity==8192
    for cell_support in (:none,:audit,:refine)
        p = plan(axis...,3,1;rule...,cell_support)
        r = plan(axis...,3,1;rule...,cell_support,cell_candidate_limit=8192)
        @test p==plan(axis...,3,1;rule...,cell_support,cell_candidate_limit=4096)
        @test r==plan(axis...,3,1;rule...,cell_support,cell_candidate_limit=6762)
        @test keys(r)==keys(p) && !hasproperty(r,:cell_candidate_limit)
        @test p.candidate_capacity==4096 && r.candidate_capacity==upper.capacity
        @test r.candidate_bytes==upper.extra_bytes
        @test r.max_nodes==p.max_nodes && r.max_real==p.max_real && r.max_complex==p.max_complex
        extra = upper.capacity-4096
        @test r.candidate_bytes-p.candidate_bytes==1024extra
        if cell_support===:refine
            @test r.pilot_nodes==p.pilot_nodes && r.pilot_bytes-p.pilot_bytes==256extra
            @test r.extra_bytes-p.extra_bytes==1280extra
        else
            @test r.extra_bytes-p.extra_bytes==1024extra
        end
    end
    for cell_candidate_limit in (0,-1)
        @test_throws ArgumentError candidates(axis...;cell_candidate_limit)
        @test_throws ArgumentError plan(axis...,3,1;rule...,cell_candidate_limit)
    end
    for cell_candidate_limit in (true,2.0)
        @test_throws TypeError candidates(axis...;cell_candidate_limit)
        @test_throws TypeError plan(axis...,3,1;rule...,cell_candidate_limit)
    end
    @test_throws ArgumentError candidates(1,typemax(Int)÷1024,1;cell_candidate_limit=typemax(Int))
    @test_throws ArgumentError plan(axis...,3,1;cell_candidate_limit=8192)
    @test_throws ArgumentError plan(axis...,3,1;rule...,cell_rule=:edge_cubic,cell_candidate_limit=1)
    @test_throws ArgumentError plan(axis...,3,1;rule...,cell_moments=false,cell_candidate_limit=1)
end

# Семь разных средних и ненулевая дисперсия дают по три отметки на
# направление. Обе грани помечены. Наибольшая пара приходит последней.
function complete_arcs()
    nz,ne,nk = 7,147,2
    mass = zeros(ComplexF64,nz,nz,ne,nk)
    m1,m2 = zero(mass),zero(mass)
    for z in 1:nz
        t = (z-4)/8
        mass[z,z,:,:] .= 1.
        m1[z,z,:,:] .= t
        m2[z,z,:,:] .= t^2+1/16
    end
    edge = fill(1/32,ne,nk)
    edge[end] = 2.
    arc = (;mass,m1,m2,edge,edge_height=2.0^-20)
    return (;op=(;nz,ne,nk,step=1.)),(;low=arc,high=arc,guard=(;scale=1.,))
end

@testset "Отсечка, короткий top, полное сохранение и отказы при подмене" begin
    q,control = complete_arcs()
    (;nz,ne,nk) = q.op
    measure = LT._modular_resonance_measure
    verify = LT._modular_candidate_record
    function plan(cell_candidate_limit)
        return LT.linked_modular_cell_plan(nz,ne,nk,0,1;rule...,cell_support=:refine,
            cell_candidate_limit)
    end
    old,allmarks,one = map(limit->measure(q,control,plan(limit)),(4096,8192,1))
    u,v,w = map(s->s.panels.summary,(old,allmarks,one))
    @test u.count==v.count==w.count==6762
    @test u.retained==4096 && u.dropped==2666 && u.status==14
    @test v.retained==6762 && v.dropped==0 && v.status==6
    @test w.retained==1 && w.dropped==6761 && w.status==u.status
    @test u.score_sum==v.score_sum==w.score_sum && u.score_max==v.score_max==w.score_max
    @test old.candidates==allmarks.candidates[1:4096]
    @test one.candidates==w.top==allmarks.candidates[1:1]
    @test u.top==v.top==allmarks.candidates[1:8]
    @test all(x->x.e==ne && x.k==nk && x.kind===:edge,u.top[1:2])
    @test verify(w,1,one.candidates;op=q.op)===nothing && verify(v,6762)===nothing
    @test_throws ArgumentError verify(v,4096)
    @test_throws ArgumentError verify((;u...,count=u.count+1,dropped=u.dropped+1),4096;op=q.op)
    @test_throws ArgumentError verify((;u...,score_max=0.),4096)
    bad = [(;only(w.top)...,k=nk+1)]
    @test_throws ArgumentError verify((;w...,top=bad),1,bad;op=q.op)
    @test_throws ArgumentError verify((;u...,dropped=0),4096)
    @test_throws ArgumentError verify((;u...,status=v.status),4096)
    @test_throws ArgumentError verify(u,4096,allmarks.candidates)
    @test_throws ArgumentError verify(u,4096,reverse(old.candidates))
    layout = plan(8192)
    @test_throws ArgumentError measure(q,control,(;layout...,candidate_capacity=8192))
    @test_throws ArgumentError measure(q,control,(;layout...,candidate_bytes=layout.candidate_bytes-1))
    @test_throws ArgumentError measure((;q...,max_bytes=layout.candidate_bytes-1),control,layout)
end

function fixture()
    (;phys,s,n,g,profiles) = joint_grid()
    q = LT.linked_modular_problem(phys,n,s,g,profiles,LT.linked_modular_model(:M5);
        shift=1,periods=3,workers=1,max_bytes=2^28,
        la_options=(;cutoff=3.5u"meV",nangle=8,order=16,phase_limit=6.))
    x = LT.linked_modular_seed(q;width=.075,mu=.031,potential=[-.014,.002,.018])
    return q,x
end

# Повторяем отбор по полным дугам, сохранённым на этом же входе.
function replay(q,r,limit)
    (;info,pilot,moments) = r.cells
    edge = only(info.history).moments.edge
    low = (;mass=r.cells.low,m1=moments.low_m1,m2=moments.low_m2,
        edge=moments.low_edge,edge_height=edge.low_height)
    high = (;mass=r.cells.high,m1=moments.high_m1,m2=moments.high_m2,
        edge=moments.high_edge,edge_height=edge.high_height)
    ref = LT._modular_cell_candidates(q,(;low,high,info.guard);cell_candidate_limit=limit)
    @test ref.summary==info.panels.summary && ref.candidates==pilot.candidates
    @test size(pilot.values,4)==length(info.refinement.limits)
    @test length(pilot.candidates)==min(limit,ref.summary.count)
    if ref.summary.dropped>0
        @test :panel_resolution in only(info.history).failures
        @test :quadrature in info.gates
    end
end

@testset "Один предел на подготовке, в пилоте и на двух свободных подстановках" begin
    q,x = fixture()
    (;nz,ne,nk) = q.op
    limit = 2
    layout = LT.linked_modular_cell_plan(nz,ne,nk,q.pad,q.workers;rule...,
        cell_support=:refine,cell_candidate_limit=limit)
    needed = q.storage.required_bytes+layout.extra_bytes
    @test_throws ArgumentError LT.linked_modular_step((;q...,max_bytes=needed-1),x;
        step_options...,cell_candidate_limit=limit)
    @test_throws ArgumentError LT._modular_cell_quadrature(q,x,(;layout...,pilot_bytes=0))
    @test_throws ArgumentError LT.linked_modular_step(q,x;cell_candidate_limit=limit)
    @test_throws ArgumentError LT.linked_modular_iterate(q,x;cell_candidate_limit=limit)
    direct = LT.linked_modular_step(q,x;step_options...)
    r = LT.linked_modular_cell_integral(q,x;rule...,cell_support=:refine,
        check_pairs=true,cell_candidate_limit=limit)
    @test r.cells.direct==direct.cells.direct
    @test r.cells.pilot.candidates==first(direct.cells.pilot.candidates,limit)
    @test r.cells.info.panels.summary.count==direct.cells.info.panels.summary.count
    replay(q,r,limit)
    saved = NamedTuple[]
    job = LT.linked_modular_iterate(q,x;step_options...,cell_candidate_limit=limit,
        prepare=:damped,steps=1,free=2,accelerator=:diagonal,
        save_step=(i,answer)->push!(saved,answer))
    prep = only(job.preparation).cell
    @test prep.compact && prep.panels==r.cells.info.panels
    @test length(saved)==2 && saved[2].used===saved[1].fresh
    for (row,answer) in zip(job.checks,saved)
        @test row.cell===answer.cells.info
        replay(q,answer,limit)
    end
end
end
