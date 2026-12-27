module LinkedModularPanelsIntegrationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const RULE = (;level=5,guard_order=8,cell_rule=:resonance,cell_moments=true)
const STEP = (;quadrature=:adaptive,cell_level=RULE.level,RULE.guard_order,RULE.cell_rule,
    RULE.cell_moments,check_pairs=true)

function fixture(id)
    (;phys,s) = joint_grid()
    cells = id===:M1 ? [3,3,3] : [1,1,1]
    n = NumericalParameters(;N_z=sum(cells),N_b=3,P_basis=1,N_E=21,spatial_layer_cells=cells,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    z = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    faces = z[1 .+ [0;cumsum(cells)]]
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    return (;phys,n,s,g,id)
end

function problem(c,shift;target=nothing)
    (;phys,n,s,g,id) = c
    if !isnothing(target)
        donor = target/(phys.f_ion*s.L₀_m^2)*u"m^-2"
        phys = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(c.phys,k)
            for k in fieldnames(PhysicalParameters))...)
    end
    return LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(id);shift,periods=3,workers=1,max_bytes=2^28,phases=17,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function sample(q)
    U = collect(range(-.014,.018;length=q.op.nz))
    x = LT.linked_modular_seed(q;width=.075,mu=.031,potential=U)
    for k in 1:q.op.nk,e in 1:q.op.ne
        x.n[:,:,e,k] .*= 1+.08sin(.21*e+.7k)
        x.p[:,:,e,k] .*= 1+.09cos(.16*e-.4k)
    end
    return x
end

function plan(q;kw...)
    (;nz,ne,nk) = q.op
    return LT.linked_modular_cell_plan(nz,ne,nk,q.pad,q.workers;RULE...,kw...)
end

# Выбор повторяем по двум дугам исходного состояния. Никаких данных
# вещественной оси или прежнего шага в эту проверку не передаём.
function witness(q,x,info)
    control = LT._modular_cell_guard_pair(q,x,RULE.guard_order;moments=true)
    selection = LT._modular_cell_candidates(q,control)
    layout = plan(q)
    p = LT._modular_cell_panels(selection.candidates;layout.max_nodes)
    expected = (;selection.summary,p.bounds,p.orders,chosen=selection.candidates[p.chosen],
        omitted=length(p.omitted),unresolved=length(p.unresolved),p.reason,distinct=p.count)
    @test isequal(info.panels,expected)
    @test info.guard==control.guard && !info.coverage_verified
    entry = only(info.history)
    @test entry.level==info.level==layout.level
    @test entry.count==info.count==p.max_real<=layout.max_real
    @test p.count<=info.count && length(p.high.nodes)<=layout.max_nodes
    failures = LT._modular_cell_gates(control.guard,entry.mass)
    append!(failures,LT._modular_cell_moment_gates(entry.moments))
    LT._modular_cell_agree(entry.change) || push!(failures,:nested)
    LT._modular_cell_agree(entry.shifted) || push!(failures,:shifted)
    if !iszero(selection.summary.status) || p.reason!==:planned
        push!(failures,:panel_resolution)
    end
    @test entry.failures==failures
    @test info.reason===(isempty(failures) ? :consistent : :level_limit)
    if hasproperty(info,:nodes)
        @test info.nodes==p.high.nodes && info.weights==p.high.weights
        @test [row.phase for row in info.rows]==info.nodes
        @test [row.weight for row in info.rows]==info.weights
        gates = LT._modular_cell_balance_failures(info.energy)
        isempty(failures) || pushfirst!(gates,:quadrature)
        @test info.gates==gates
    end
    return p,control
end

function profile_gap(q,A,B)
    (;op,units) = q
    return units.spin*op.step/(2π*units.target_dimless)*sum(
        op.wk[k]*abs(real(A[i,i,e,k]-B[i,i,e,k]))
        for k in 1:op.nk,e in 1:op.ne,i in 1:op.nz)
end

# Прямые обращения на каждой фазе. Средние G,L,P, мощность и моменты
# считаем отдельно от накопителей и кэша адаптивной подстановки.
function measure(q,x,rule;balance=false)
    data = [LT.linked_modular_cell_phase(q,x,t;balance) for t in rule.nodes]
    mean(key) = sum(w*d[key] for (w,d) in zip(rule.weights,data))
    moment(key,j) = q.op.step/(2π)*sum(w*(2t)^j*d[key]
        for (t,w,d) in zip(rule.nodes,rule.weights,data))
    return (;data,G=mean(:G),L=mean(:L),P=mean(:P),real_L1=moment(:L,1),
        real_P1=moment(:P,1),real_L2=moment(:L,2),real_P2=moment(:P,2))
end

function check_integral(q,x,r)
    (;info,direct,moments) = r.cells
    p,control = witness(q,x,info)
    @test !info.compact && r.used===x && direct.used===x
    centre = LT.linked_modular_step(q,x;check_pairs=true)
    # Внутренние токи после сбора восстанавливаются по среднему L.
    # Для прямой опоры сами G,L,P должны совпасть с фазой нуль.
    for key in (:G,:L,:P)
        @test direct.data[key]==centre.data[key]
    end
    @test direct.profile==centre.profile && direct.fresh==centre.fresh
    @test direct.moments.current≈centre.moments.current rtol=2.e-9 atol=1.e-5
    @test r.cells.low==control.low.mass && r.cells.high==control.high.mass
    @test moments.low_m1==control.low.m1 && moments.high_m1==control.high.m1
    @test moments.low_m2==control.low.m2 && moments.high_m2==control.high.m2
    @test moments.low_edge==control.low.edge && moments.high_edge==control.high.edge
    high = measure(q,x,p.high;balance=true)
    entry = only(info.history)
    @test info.direct.profile≈profile_gap(q,high.L,centre.data.L) rtol=2.e-9 atol=2.e-12
    for key in (:G,:L,:P)
        @test r.data[key]≈high[key] rtol=2.e-10 atol=2.e-12
    end
    for name in (:L1,:L2,:P1,:P2)
        key = Symbol(:real_,name)
        @test moments[key]≈high[key] rtol=2.e-10 atol=2.e-12
    end
    for (sample,delta,kinetic) in ((p.low,entry.change,entry.moments.nested),
            (p.shifted,entry.shifted,entry.moments.shifted))
        other = measure(q,x,sample)
        @test delta.profile≈profile_gap(q,high.L,other.L) rtol=2.e-9 atol=2.e-12
        for name in (:L1,:L2,:P1,:P2)
            key = Symbol(:real_,name)
            D = high[key]-other[key]
            gap = maximum(sum(norm(D[:,:,e,k]) for e in 1:q.op.ne)
                for k in 1:q.op.nk)/control.guard.scale
            @test kinetic[name]≈gap rtol=2.e-9 atol=2.e-12
        end
    end
    terms = LT.linked_modular_scatter(q.op,high.L,high.P;workers=1)
    charge = LT._modular_charge(q,high.L)
    U,_ = LT._field_poisson(q.el,x.U,q.units.target_dimless,charge)
    @test r.fresh.n≈terms.n rtol=2.e-10 atol=2.e-12
    @test r.fresh.p≈terms.p rtol=2.e-10 atol=2.e-12
    @test r.profile≈charge rtol=2.e-10 atol=2.e-12
    @test r.fresh.U≈U rtol=2.e-10 atol=2.e-12
    @test all(v->!isnothing(v.pairs),r.channels)
    # Мощность на фазах требует произведений до усреднения L,P.
    powers = zeros(length(q.op.channels))
    for (t,w,d,row) in zip(p.high.nodes,p.high.weights,high.data,info.rows)
        shifted = LT._modular_cell_problem(q,t)
        direct_phase = LT._modular_complete_step(shifted,x,d;audit=false,check_pairs=true)
        @test row.current≈direct_phase.moments.current rtol=2.e-9 atol=1.e-5
        @test row.profile≈direct_phase.profile rtol=2.e-10 atol=2.e-12
        @test row.balance==direct_phase.moments.balance
        # Расхождение в канале имеет знак. В журнале фиксируется
        # наибольшая абсолютная ошибка, включая отрицательные расхождения.
        @test row.pair_error==maximum(abs(c.pairs.power_error) for c in direct_phase.channels)
        for (i,key) in pairs(q.op.channels)
            powers[i] += w*direct_phase.channels[key].power
        end
    end
    for (i,key) in pairs(q.op.channels)
        @test info.energy.powers[key]≈powers[i] rtol=2.e-9 atol=1.e-7
    end
    return p
end

function compact_iteration(q,x,raw)
    saved = NamedTuple[]
    t = LT.linked_modular_iterate(q,x;STEP...,accelerator=:diagonal,prepare=:damped,
        steps=1,blend=.5,free=2,save_step=(i,r)->push!(saved,r))
    prep = only(t.preparation)
    @test prep.cell.compact && prep.cell.panels==raw.cells.info.panels
    witness(q,x,prep.cell)
    a,b = saved
    for key in (:n,:p,:U)
        @test a.used[key]≈(x[key]+raw.fresh[key])/2 rtol=2.e-8 atol=2.e-11
    end
    @test a.fresh===b.used && t.result===b
    @test a.used.U!=x.U && a.used.n+a.used.p!=x.n+x.p
    for (row,r) in zip(t.checks,saved)
        @test !row.cell.compact && row.cell===r.cells.info
        witness(q,r.used,row.cell)
        failures = LT.linked_modular_failures(r.metrics,q.line.shift)
        @test row.failures==[failures;row.cell.gates]
    end
    @test a.cells.info.panels.summary!=prep.cell.panels.summary
    @test b.cells.info.panels.summary!=a.cells.info.panels.summary
end

# В M5 примеси ещё выключены. Выбираем число для заданного переноса
# при неизменных Γ, U и панелях. Смена доноров не меняет эти обращения.
function transfer(c,q,x,raw,rule)
    f = reshape(1 ./ (1 .+ exp.((q.op.en .- x.mu)./q.op.kT)),1,1,:,1)
    n,p = f.*x.p,(1 .- f).*x.p
    extra = zero(x.n)
    for (phase,w) in zip(rule.nodes,rule.weights)
        S = LT._modular_sigma(x.n,x.p;q.pad,q.workers,q.max_bytes,phase)
        shifted = LT._modular_cell_problem(q,phase)
        d = LT.linked_modular_green(shifted.line,x.U,S,n,p)
        extra .+= w.*d.L
    end
    L,P = raw.data.L+.4extra,raw.data.P-.4extra
    target = sum(LT._modular_charge(q,L))*q.units.target_dimless
    field = problem(c,q.line.shift;target)
    t = LT.linked_modular_iterate(field,x;STEP...,accelerator=:diagonal,prepare=:transfer,
        steps=1,free=1,blend=.5)
    row = only(t.preparation)
    @test row.cell.panels==raw.cells.info.panels
    @test row.metrics.I<1 && iszero(row.metrics.extension)
    @test row.metrics.amount≈-.4 rtol=2.e-8 atol=2.e-10
    @test row.metrics.after≈1 atol=1.e-10
    src = LT.linked_modular_scatter(field.op,L,P;workers=1)
    @test t.result.used.n≈(x.n+src.n)/2 rtol=2.e-8 atol=2.e-11
    @test t.result.used.p≈(x.p+src.p)/2 rtol=2.e-8 atol=2.e-11
end

@testset "Панели в полном шаге, обе полярности" begin
    missing_centre,blocked = Bool[],Bool[]
    for id in (:M1,:M5), shift in (-4,4)
        c = fixture(id)
        q = problem(c,shift)
        @test q.model.representation===(id===:M1 ? :wannier_5 : :bdd_coordinates)
        x = sample(q)
        before = deepcopy(x)
        r = LT.linked_modular_step(q,x;STEP...)
        p = check_integral(q,x,r)
        @test x==before
        push!(missing_centre,!any(iszero,p.high.nodes))
        push!(blocked,:panel_resolution in only(r.cells.info.history).failures)
        if id===:M5
            fast = LT.linked_modular_cell_integral(q,x;RULE...,accelerator=:diagonal,check_pairs=true)
            @test fast.cells.info.panels==r.cells.info.panels && isequal(fast.cells.direct,r.cells.direct)
            for key in (:G,:L,:P,:face_current,:collision,:excluded,:continuity)
                @test fast.data[key]≈r.data[key] rtol=2.e-10 atol=2.e-10
            end
            for key in q.op.channels
                @test fast.cells.info.energy.powers[key]≈r.cells.info.energy.powers[key] rtol=2.e-9 atol=5.e-7
            end
            shift>0 ? compact_iteration(q,x,r) : transfer(c,q,x,r,p.high)
        else
            @test_throws ArgumentError LT.linked_modular_step(q,x;STEP...,accelerator=:diagonal)
            @test_throws ArgumentError LT.linked_modular_iterate(q,x;STEP...,accelerator=:wannier)
        end
    end
    @test any(missing_centre) && any(blocked)
end

@testset "Известное тепловое число на панелях при нуле" begin
    c = fixture(:M5)
    base = problem(c,0)
    x = LT.linked_modular_seed(base;width=.075,mu=.031,potential=[-.014,.002,.018])
    raw = LT.linked_modular_cell_integral(base,x;RULE...)
    mu = x.mu+.022
    f = reshape(1 ./ (1 .+ exp.((base.op.en .- mu)./base.op.kT)),1,1,:,1)
    spectrum = raw.data.L+raw.data.P
    L,P = f.*spectrum,(1 .- f).*spectrum
    target = sum(LT._modular_charge(base,L))*base.units.target_dimless
    q = problem(c,0;target)
    t = LT.linked_modular_iterate(q,x;STEP...,accelerator=:diagonal,prepare=:thermal,
        steps=1,free=1,blend=.5)
    row = only(t.preparation)
    @test row.cell.compact && row.cell.panels==raw.cells.info.panels
    @test row.metrics.I≈1 atol=1.e-10
    @test row.mu≈mu atol=2.e-10
    used = t.result.used
    @test used.mu==row.mu && used.n≈f.*(used.n+used.p)
    src = LT.linked_modular_scatter(q.op,L,P;workers=1)
    @test used.n+used.p≈(x.n+x.p+src.n+src.p)/2 rtol=2.e-8 atol=2.e-11
    @test !only(t.checks).cell.compact
    witness(q,used,t.result.cells.info)
end

@testset "Память отбора, допустимые уровни и прежние правила" begin
    q = problem(fixture(:M5),4)
    x = sample(q)
    (;nz,ne,nk) = q.op
    candidates = LT.linked_modular_cell_candidates_plan(nz,ne,nk)
    for level in 5:8
        p = plan(q;level)
        plain = plan(q;level,cell_rule=:fejer2)
        @test p.rule===:resonance && p.check===plain.check && p.cell_moments
        @test p.candidate_capacity==candidates.capacity && p.candidate_bytes==candidates.extra_bytes
        @test p.extra_bytes==plain.extra_bytes+p.candidate_bytes && p.moment_bytes==plain.moment_bytes
        @test p.max_nodes==(1<<level)-1 && p.max_real==1+5*(1<<(level-1))
        @test p.max_complex==6RULE.guard_order
    end
    bytes = q.storage.required_bytes+plan(q).extra_bytes
    @test_throws ArgumentError LT.linked_modular_step((;q...,max_bytes=bytes-1),x;STEP...)
    @test hasproperty(LT.linked_modular_step((;q...,max_bytes=bytes),x;STEP...).cells.info,:panels)
    for level in (2,4,9)
        @test_throws ArgumentError plan(q;level)
    end
    @test_throws ArgumentError plan(q;cell_moments=false)
    @test_throws ArgumentError LT.linked_modular_step(q,x;STEP...,quadrature=:centres)
    @test_throws ArgumentError LT.linked_modular_iterate(q,x;STEP...,cell_moments=false)
    @test_throws ArgumentError LT.linked_modular_step(q,x;STEP...,radial_rule=:gauss)
    for cell_rule in (:fejer2,:edge_cubic)
        old = plan(q;level=2,cell_rule)
        @test !hasproperty(old,:candidate_bytes) && !hasproperty(old,:candidate_capacity)
        legacy = LT.linked_modular_iterate(q,x;STEP...,cell_level=2,cell_rule)
        info = only(legacy.checks).cell
        @test !hasproperty(info,:panels) && info.count==7
        @test !(:panel_resolution in only(info.history).failures)
    end
end

end
