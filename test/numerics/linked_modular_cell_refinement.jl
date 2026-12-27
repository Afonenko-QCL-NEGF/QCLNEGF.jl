module LinkedModularCellRefinementTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const RULE = (;level=5,guard_order=8,cell_rule=:resonance,cell_moments=true)
const STEP = (;quadrature=:adaptive,cell_level=RULE.level,RULE.guard_order,RULE.cell_rule,
    RULE.cell_moments,check_pairs=true)

function fixture(shift)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    q = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(:M5);shift,periods=3,workers=1,max_bytes=2^28,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    x = LT.linked_modular_seed(q;width=.075,mu=.031,potential=[-.014,.002,.018])
    for k in 1:q.op.nk,e in 1:q.op.ne
        x.n[:,:,e,k] .*= 1+.08sin(.21*e+.7k)
        x.p[:,:,e,k] .*= 1+.09cos(.16*e-.4k)
    end
    return q,x
end

function plan(q;kw...)
    (;nz,ne,nk) = q.op
    return LT.linked_modular_cell_plan(nz,ne,nk,q.pad,q.workers;RULE...,kw...)
end

function check_price(p0,p,d,layout)
    calls = 1+count(!iszero,p0.low.nodes)+count(!iszero,p.high.nodes)+count(!iszero,p.shifted.nodes)
    @test calls==d.count==p0.max_real<=layout.max_real
    @test d.distinct==length(unique([0.;p.high.nodes;p.shifted.nodes]))==p.count
    @test p.low.nodes==p.high.nodes[p.low_index]
    @test length(p.high.nodes)==length(p0.high.nodes)<=layout.max_nodes
    @test isdisjoint(p.shifted.nodes,[0.;p0.low.nodes;p.high.nodes])
    @test d.changed==(p.bounds!=p0.bounds || p.orders!=p0.orders)
    @test d.changed==(d.action in (:shrink,:redistribute))
    @test !d.coverage_verified
end

# Восстановление исходной и выбранной опоры по сохранённому входу.
# Итоговые low, high, shifted вычисляем раздельно, без совместного прохода.
function replay(q,r,layout;fast=false)
    (;info,pilot,support,moments) = r.cells
    (;refinement,panels,guard) = info
    (;decision) = refinement
    x = r.used
    control = LT._modular_cell_guard_pair(q,x,layout.guard_order;moments=true)
    @test control.guard==guard && guard.points==layout.max_complex
    @test r.cells.low==control.low.mass && r.cells.high==control.high.mass
    candidates = LT._modular_cell_candidates(q,control).candidates
    @test pilot.candidates==candidates
    p0 = LT._modular_cell_panels(candidates;layout.max_nodes)
    @test p0.bounds==panels.bounds && p0.orders==panels.orders && p0.count==panels.distinct
    @test size(pilot.values)==(q.op.nz+1,q.op.ne,q.op.nk,length(p0.low.nodes))
    @test length(p0.low.nodes)<=layout.pilot_nodes
    first = LT.linked_modular_cell_phase(q,x,0.;balance=true)
    short = fast ? LT._modular_compact(q,x) : nothing
    @test pilot.values==LT._modular_cell_pilot(q,x,p0.low,false;first,short)
    stats = LT.linked_modular_cell_limits(control.low,control.high,guard.scale,p0,pilot.values)
    chosen = LT.linked_modular_cell_reselect(p0,candidates,stats;layout.max_nodes)
    @test refinement==(;stats...,decision=chosen.report)
    p = chosen.plan
    check_price(p0,p,decision,layout)
    @test info.nodes==p.high.nodes && info.weights==p.high.weights
    @test info.support.combined.nodes==p.count
    @test info.count==only(info.history).count==decision.count
    main = LT._modular_envelope(q.op.nz,q.op.ne,q.op.nk)
    combined = deepcopy(main)
    LT._modular_envelope_add!(combined,first,q.op.step)
    collect_rule(rule,envelope=nothing) = LT._modular_cell_collect(q,x,rule,false,control;
        first,short,check_pairs=true,envelope)
    low = collect_rule(p.low)
    high = collect_rule(p.high,main)
    LT._modular_envelope_merge!(combined,main)
    shifted = collect_rule(p.shifted,combined)
    @test support==(;high_min=main.minimum,high_max=main.maximum,
        union_min=combined.minimum,union_max=combined.maximum)
    answer = LT._modular_complete_step(q,x,high.data;audit=true,check_pairs=true)
    @test all(k->isequal(answer[k],r[k]),keys(answer))
    @test info.rows==high.rows && info.energy==high.energy && info.roundoff==high.roundoff
    @test all(k->moments[k]==high.moments[k],keys(high.moments))
    row = only(info.history)
    @test row.change==LT._modular_cell_distance(q,high,low)
    @test row.shifted==LT._modular_cell_distance(q,high,shifted)
    @test row.moments==LT._modular_cell_moment_report(q,control,high,low,shifted)
    @test (:pilot_resolution in row.failures)==(decision.action in (:blocked,:invalid))
    @test (:quadrature in info.gates)==!isempty(row.failures)
    @test info.reason===(isempty(row.failures) ? :consistent : :level_limit)
    @test !info.coverage_verified
end

@testset "Память пилота, предел числа узлов и закрытые режимы" begin
    q,x = fixture(-4)
    for level in 5:8
        audit = plan(q;level,cell_support=:audit)
        layout = plan(q;level,cell_support=:refine)
        @test !hasproperty(audit,:pilot_nodes) && !hasproperty(audit,:pilot_bytes)
        @test layout.pilot_nodes==(1<<(level-1))-1
        face = 8*(q.op.nz+1)*q.op.ne*q.op.nk
        @test layout.pilot_bytes==2face*layout.pilot_nodes+256layout.candidate_capacity+2^21
        @test layout.extra_bytes==audit.extra_bytes+layout.pilot_bytes
        @test layout.cell_support===:refine
        @test all(k->k in (:extra_bytes,:cell_support) || audit[k]==layout[k],keys(audit))
    end
    limited = (;q...,max_bytes=q.storage.required_bytes+plan(q;cell_support=:refine).extra_bytes-1)
    @test_throws ArgumentError LT.linked_modular_step(limited,x;STEP...,cell_support=:refine)
    @test_throws ArgumentError LT.linked_modular_step(q,x;cell_support=:refine)
    @test_throws ArgumentError plan(q;cell_support=:refine,cell_rule=:fejer2)
    @test_throws ArgumentError plan(q;cell_support=:refine,cell_moments=false)
    @test_throws ArgumentError plan(q;cell_support=:refine,level=4)

    # Вдали от спектра G почти вещественна и постоянна вдоль дуги.
    # При двух узлах на полудугу в M₁ остаётся вклад самой константы,
    # тогда как M₀ и M₂ малы. Нарушение положительности запрещает перенос.
    far = (;x...,U=fill(1.e3,q.op.nz))
    opts = (;STEP...,guard_order=2)
    old = LT.linked_modular_step(q,far;opts...,cell_support=:audit)
    new = LT.linked_modular_step(q,far;opts...,cell_support=:refine)
    a,b = old.cells,new.cells
    @test !hasproperty(a,:pilot) && !hasproperty(a.info,:refinement)
    @test b.info.support.high.invalid_low>0 && b.info.refinement.invalid>0
    @test b.info.refinement.decision.action===:invalid && !b.info.refinement.decision.changed
    @test only(b.info.history).failures==[only(a.info.history).failures;:pilot_resolution]
    @test b.info.reason===:level_limit && :quadrature in b.info.gates
    @test all(k->k===:cells || isequal(old[k],new[k]),keys(old))
    @test all(k->k===:info || isequal(a[k],b[k]),keys(a))
    @test all(k->k===:history || isequal(a.info[k],b.info[k]),keys(a.info))
    replay(q,new,plan(q;guard_order=2,cell_support=:refine))
end

@testset "Новый пилот на каждой подстановке M5" begin
    q,x = fixture(4)
    layout = plan(q;cell_support=:refine)
    r = LT.linked_modular_cell_integral(q,x;RULE...,check_pairs=true,cell_support=:refine)
    replay(q,r,layout)
    saved = NamedTuple[]
    job = LT.linked_modular_iterate(q,x;STEP...,cell_support=:refine,accelerator=:diagonal,
        prepare=:damped,steps=1,free=2,save_step=(i,answer)->push!(saved,answer))
    pre = only(job.preparation).cell
    @test pre.compact && !hasproperty(pre,:pilot) && pre.panels==r.cells.info.panels
    @test length(pre.refinement.limits)==size(r.cells.pilot.values,4)
    @test pre.refinement.decision.count==pre.count==r.cells.info.count
    a,b = saved
    @test a.used.U!=x.U && a.used.n+a.used.p!=x.n+x.p
    @test b.used===a.fresh && b===job.result
    @test a.cells.pilot.values!=b.cells.pilot.values
    @test !Base.mightalias(a.cells.pilot.values,b.cells.pilot.values)
    for (row,answer) in zip(job.checks,saved)
        @test row.cell===answer.cells.info && !hasproperty(row.cell,:pilot)
        @test row.failures==[LT.linked_modular_failures(answer.metrics,q.line.shift);row.cell.gates]
        replay(q,answer,layout;fast=true)
    end
end

@testset "Раздельная физическая проверка после переноса четырёх узлов" begin
    # Для гарантированного изменения геометрии задаём сигнал от
    # отдельного атома в промежутке. На выбранных панелях повторяем
    # сбор уже на реальной БДД, без подмены её моментов атомом.
    q,x = fixture(4)
    layout = plan(q;level=6,cell_support=:refine)
    candidates = [(;phase=f,spread=.001,score=1. / j,e=1,k=1,kind=:line)
        for (j,f) in enumerate((-.24,-.22))]
    initial = LT._modular_cell_panels(candidates;layout.max_nodes)
    atom(v) = fill(ComplexF64(v),1,1,1,1)
    arc = (;mass=atom(1.),m1=atom(.2),m2=atom(.04))
    silent = zeros(2,1,1,length(initial.low.nodes))
    stats = LT.linked_modular_cell_limits(arc,arc,1.,initial,silent)
    choice = LT.linked_modular_cell_reselect(initial,candidates,stats;layout.max_nodes)
    @test choice.report.action===:redistribute && choice.report.changed
    check_price(initial,choice.plan,choice.report,layout)
    @test LT._modular_cell_refine_failures(:blocked)==[:pilot_resolution]
    @test isempty(LT._modular_cell_refine_failures(choice.report.action))
    @test_throws ArgumentError LT._modular_cell_refine_failures(:unknown)
    control = LT._modular_cell_guard_pair(q,x,layout.guard_order;moments=true)
    first = LT.linked_modular_cell_phase(q,x,0.;balance=true)
    combined = LT._modular_cell_nested(q,x,choice.plan,false,control;first,check_pairs=true)
    for key in (:low,:high)
        single = LT._modular_cell_collect(q,x,choice.plan[key],false,control;first,check_pairs=true)
        @test isequal(combined[key],single)
    end
end

end
