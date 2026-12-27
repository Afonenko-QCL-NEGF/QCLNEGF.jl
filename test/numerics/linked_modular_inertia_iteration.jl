module LinkedModularInertiaIterationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const opts = (;radial_rule=:gauss,radial_order=2,radial_nodes=16,radial_rank=1,radial_inertia=true)

# В M5 примеси выключены. Как в linked_modular_preparation, для пробы
# переноса задаём известное число через согласованный профиль доноров.
function problem(;target=nothing)
    (;phys,s) = joint_grid()
    if !isnothing(target)
        donor = target/(phys.f_ion*s.L₀_m^2)*u"m^-2"
        phys = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(phys,k)
            for k in fieldnames(PhysicalParameters))...)
    end
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    return LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(:M5);shift=4,periods=3,workers=1,max_bytes=2^28,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

sigma(q,x) = LT.linked_modular_sigma(x.n,x.p;q.pad,q.workers,q.max_bytes)

function inspect(q,x,info;rings=nothing)
    S = sigma(q,x)
    checks = [LT._modular_radial_inertia(q,x,S,k;max_rank=opts.radial_rank) for k in 1:q.op.nk]
    isnothing(rings) || @test checks==[r.inertia for r in rings]
    rows = reduce(vcat,checks)
    v = info.inertia
    @test v.classes==length(rows)==q.op.nk*q.line.d
    @test v.ambiguous==count(c->c.reason!==:ok,rows)
    @test v.finite_width==count(c->!c.zero,rows)
    @test v.hits==count(c->c.count>0,rows)
    @test v.poles==sum(c.count for c in rows if c.reason===:ok;init=0)
    @test v.zero_hits==count(c->c.zero && c.count>0,rows)
    @test (:radial_inertia in info.gates)==(v.ambiguous>0 || v.zero_hits>0)
    @test (:radial_subdivided in info.gates)==!LT._modular_cell_agree(v.change)
    @test !info.coverage_verified
end

# Прямые обращения на каждом общем узле. Усредняем только после
# решения всей полевой цепи, сохраняя исходные ядра LO и LA.
function direct(q,x,S,rules)
    G,L,P = zero(x.n),zero(x.n),zero(x.n)
    J = zeros(q.op.nz+1,q.op.ne,q.op.nk)
    for j in eachindex(first(rules).nodes)
        line = LT._modular_radial_line(q,[r.nodes[j] for r in rules])
        a = LT.linked_modular_green(line,x.U,S,x.n,x.p;balance=false)
        for (k,r) in enumerate(rules)
            w = r.weights[j]
            @views G[:,:,:,k] .+= w .* a.G[:,:,:,k]
            @views L[:,:,:,k] .+= w .* a.L[:,:,:,k]
            @views P[:,:,:,k] .+= w .* a.P[:,:,:,k]
            @views J[:,:,k] .+= w .* a.face_current[:,:,k]
        end
    end
    return (;G,L,P,face_current=J)
end

function check_sources(q,x,y,L,P)
    pair = LT.linked_modular_scatter(q.op,L,P;workers=1,channels=false)
    U,_ = LT._field_poisson(q.el,x.U,q.units.target_dimless,LT._modular_charge(q,L))
    @test y.n≈pair.n rtol=2.e-11 atol=2.e-12
    @test y.p≈pair.p rtol=2.e-11 atol=2.e-12
    @test y.U≈U rtol=2.e-11 atol=2.e-12
end

function check_free(q,r,row)
    (;rings,info,original,control,subdivided) = r.radial
    @test row.radial===info && all(in(row.failures),info.gates)
    @test original.used===control.used===subdivided.used===r.used
    inspect(q,r.used,info;rings)
    for (k,ring) in enumerate(rings)
        g,b = ring.control,ring.subdivided
        n = length(g.nodes)
        @test length(b.nodes)==length(b.weights)==2n==4opts.radial_order
        for side in 0:1
            idx = (1:n) .+ side*n
            @test b.nodes[idx]≈(g.nodes .+ q.radial.faces[k+side])/2 rtol=1.e-13
            @test b.weights[idx]≈g.weights/2 rtol=1.e-13
        end
    end
    view_step(t) = LT._modular_radial_view(q,t)
    change = LT._modular_cell_distance(q,view_step(r),view_step(subdivided))
    @test info.inertia.change==change
    @test all(k->hasproperty(change,k),(:profile,:L,:P,:wn,:wp,:width,:current,:power,:channel))
    d = direct(q,r.used,sigma(q,r.used),[v.subdivided for v in rings])
    for key in keys(d)
        @test d[key]≈subdivided.data[key] rtol=2.e-11 atol=2.e-12
    end
    check_sources(q,r.used,subdivided.fresh,d.L,d.P)
end

@testset "Инерция до выборки, перенос с текущей Σ и два свободных шага" begin
    base = problem()
    x = LT.linked_modular_seed(base;width=.12,mu=.031)
    plan = LT.linked_modular_radial_plan(3,21,2,0,3,4;opts...)
    plain = LT.linked_modular_radial_plan(3,21,2,0,3,4;opts...,radial_inertia=false)
    @test plan.radial_inertia && plan.classes==4 && plan.subdivided_order==8
    @test plan.max_real==plain.max_real+8==15
    @test plan.extra_bytes>=plain.extra_bytes+plan.inertia_bytes>plain.extra_bytes
    @test_throws ArgumentError LT.linked_modular_step(base,x;radial_inertia=true)
    limit = base.storage.required_bytes+plan.extra_bytes
    @test_throws ArgumentError LT.linked_modular_step((;base...,max_bytes=limit-1),x;opts...)
    old = LT.linked_modular_step(base,x;opts...,radial_inertia=false)
    @test !hasproperty(old.radial,:subdivided) && !hasproperty(old.radial.info,:inertia)

    # Полностью занять f p, затем 1/8 оставшегося (1−f)p. Направление
    # берём на тех же узлах с исходной Σ, независимо от подготовки.
    f = reshape([inv(1+exp((e-x.mu)/base.op.kT)) for e in base.op.en],1,1,:,1)
    trial = (;x...,n=f.*x.p,p=(1 .- f).*x.p)
    direction = direct(base,trial,sigma(base,x),[v.rule for v in old.radial.rings])
    L = old.data.L + direction.L + direction.P/8
    P = (7/8)*direction.P
    q = problem(target=base.units.target_dimless*sum(LT._modular_charge(base,L)))
    saved = deepcopy(x)
    states = NamedTuple[]
    t = LT.linked_modular_iterate(q,x;opts...,prepare=:transfer,steps=1,blend=1.,free=2,
        check_pairs=true,save_step=(i,r)->push!(states,r))
    prep = only(t.preparation)
    @test x==saved && prep.mode===:transfer && prep.metrics.amount==-1.
    @test prep.metrics.extension≈.125 atol=2.e-11
    @test prep.metrics.after≈1. atol=2.e-11
    @test prep.radial.evaluations==plan.max_real-1
    inspect(q,x,prep.radial)
    @test length(states)==length(t.checks)==2 && states[1].fresh===states[2].used
    check_sources(q,x,states[1].used,L,P)
    for (r,row) in zip(states,t.checks)
        @test r.radial.info.evaluations==plan.max_real
        check_free(q,r,row)
    end
    restart = LT.linked_modular_step(q,deepcopy(states[1].fresh);opts...,check_pairs=true)
    @test restart.radial.rings==states[2].radial.rings && restart.fresh==states[2].fresh
end

# При нулевой ширине первого кольца задаём общий сдвиг U так, чтобы
# наибольшая собственная величина пучка первого класса обратилась в
# ноль ровно в t. Отсчёт от первой физической энергии, без центровки.
function aligned(q,x,t)
    (;line,radial) = q
    p = length(1:line.shift:line.M)+2line.h
    g = first(line.spaces).geometry
    d = [line.z[1]+line.voltage*(j-1-line.h+g.x[i]-.5)-radial.base[i]-t*radial.slope[i]
        for j in 1:p for i in 1:line.nz]
    d[1] -= g.left
    d[end] -= g.right
    δ = eigmax(SymTridiagonal(d,-repeat([g.links;g.hop],p)[1:end-1]))
    return (;x...,U=fill(δ,line.nz))
end

@testset "Скрытый полюс внутри, на грани и после восстановления ширины" begin
    q = problem()
    x = LT.linked_modular_seed(q;width=.12,mu=.031)
    z = deepcopy(x)
    z.n[:,:,:,1] .= 0
    z.p[:,:,:,1] .= 0
    b = q.radial.faces[2]
    inside = aligned(q,z,.31b)
    boundary = aligned(q,z,b)
    damped = (;inside...,x.n,x.p)
    for (i,y) in enumerate((inside,boundary,damped))
        t = LT.linked_modular_iterate(q,y;opts...,radial_rule=:rational)
        (;rings,info) = t.result.radial
        inspect(q,y,info;rings)
        @test :radial_fallback in info.gates && info.fallback==q.op.nk
        @test (:radial_inertia in only(t.checks).failures)==(i!=3)
        candidate = first(first(rings).inertia)
        if i==1
            @test candidate.zero && candidate.count>0 && info.inertia.zero_hits>0
        elseif i==2
            @test candidate.reason===:ambiguous && info.inertia.ambiguous>0
        else
            @test info.inertia.finite_width==info.inertia.classes && info.inertia.zero_hits==0
        end
    end
end
end
