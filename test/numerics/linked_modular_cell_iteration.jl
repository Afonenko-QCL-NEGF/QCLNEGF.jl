module LinkedModularCellIterationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const adaptive = (;quadrature=:adaptive,cell_level=2,guard_order=2)

function fixture(cells)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=sum(cells),N_b=3,P_basis=1,N_E=21,spatial_layer_cells=cells,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    i = 1 .+ [0;cumsum(cells)]
    @test maximum(abs,faces[i]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[i[2:3]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    return (;phys,n,s,g)
end

function problem(c,id,shift;target=nothing,dispersion=:causal)
    (;phys,n,s,g) = c
    if !isnothing(target)
        donor = target/(phys.f_ion*s.L₀_m^2)*u"m^-2"
        phys = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(phys,k)
            for k in fieldnames(PhysicalParameters))...)
    end
    profiles = build_profiles(phys,n,s,g)
    return LT.linked_modular_problem(phys,n,s,g,profiles,LT.linked_modular_model(id);
        shift,periods=3,workers=1,max_bytes=2^27,phases=17,dispersion,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function sample(q)
    (;nz,ne,nk) = q.op
    U = collect(range(-.014,.018;length=nz))
    x = LT.linked_modular_seed(q;width=.075,mu=.031,potential=U)
    iszero(q.line.shift) && return x
    for k in 1:nk,e in 1:ne
        x.n[:,:,e,k] .*= 1+.08sin(.21*e+.7k)
        x.p[:,:,e,k] .*= 1+.09cos(.16*e-.4k)
        if q.op.covariance===:full
            u = [.013cis(.15*e+.71j*k) for j in 1:nz]
            v = [.009cis(.23*e*j+.41k) for j in 1:nz]
            x.n[:,:,e,k] .+= Hermitian(u*u')
            x.p[:,:,e,k] .+= Hermitian(v*v')
        end
    end
    return x
end

# Прямая таблица Коши на неизменных гранях. При проверке направления
# переноса n,p меняются, а Γ берётся от исходного состояния.
function node(q,x,phase;n=x.n,p=x.p)
    (;nz,ne,nk) = q.op
    W = x.n+x.p
    S = Array{ComplexF64}(undef,nz,nz,ne+2q.pad,nk)
    LT._bdd_cell_segment!(S,W,phase-q.pad,0.,1)
    S[:,:,q.pad+1:q.pad+ne,:] .-= .5im .* W
    line = (;q.line...,z=q.op.en .+ phase*q.op.step)
    return LT.linked_modular_green(line,x.U,S,n,p;balance=true)
end

function profile_gap(q,A,B)
    (;op,units) = q
    return units.spin*op.step/(2π*units.target_dimless) *
        sum(op.wk[k]*abs(real(A[i,i,e,k]-B[i,i,e,k]))
            for k in 1:op.nk,e in 1:op.ne,i in 1:op.nz)
end

function compare_state(a,b)
    for field in (:n,:p,:U,:mu)
        @test a[field]≈b[field] rtol=2e-8 atol=2e-11
    end
end

@testset "Все профили, исходная подстановка и независимые боковые узлы" begin
    small,wide = fixture([1,1,1]),fixture([3,3,3])
    for (i,id) in enumerate((:E0,:M1,:M2,:M3,:M4,:M5,:M6,:M7,:M8,:M9,:M10))
        q = problem(i<=3 ? wide : small,id,isodd(i) ? 4 : -4)
        x = sample(q)
        saved = deepcopy(x)
        centre = LT.linked_modular_step(q,x;check_pairs=true)
        r = LT.linked_modular_step(q,x;adaptive...,check_pairs=true)
        @test !hasproperty(centre,:cells) && r.used===x && isequal(x,saved)
        (;info,direct,low,high) = r.cells
        @test info.level==2 && info.count==7 && !info.compact
        @test info.guard.points==12 && !info.coverage_verified
        @test size(low)==size(high)==size(x.n)
        @test all(isfinite,low) && all(isfinite,high)
        @test info.reason in (:consistent,:level_limit)
        @test (info.reason===:level_limit)==(:quadrature in info.gates)
        entry = only(info.history)
        @test entry.level==2 && entry.count==info.count
        @test isempty(entry.failures)==(info.reason===:consistent)
        @test info.direct==entry.change
        @test direct.used===x && !hasproperty(direct,:cells)
        compare_state(direct.fresh,centre.fresh)
        @test direct.metrics.I≈centre.metrics.I rtol=2e-12
        @test direct.moments.current≈centre.moments.current rtol=2e-9 atol=1e-5
        @test !isnothing(r.window) && hasproperty(r.metrics,:psd)
        @test all(v->!isnothing(v.pairs),r.channels)

        if id in (:M3,:M4,:M5,:M6,:M7,:M8)
            fast = LT.linked_modular_step(q,x;adaptive...,check_pairs=true,accelerator=:diagonal)
            info2 = fast.cells.info
            @test isequal(fast.cells.direct,direct)
            @test fast.cells.low==low && fast.cells.high==high
            for key in (:G,:L,:P,:face_current,:collision,:excluded,:continuity)
                @test r.data[key]≈fast.data[key] rtol=2.e-10 atol=2.e-10
            end
            compare_state(fast.fresh,r.fresh)
            @test info2.level==info.level && info2.gates==info.gates
            @test only(info2.history).failures==entry.failures
            @test info2.guard==info.guard
            @test info2.reason==info.reason
            @test fast.profile≈r.profile rtol=1e-10
            @test fast.moments.current≈r.moments.current rtol=2e-9 atol=1e-5
            for key in q.op.channels
                @test info2.energy.powers[key]≈info.energy.powers[key] rtol=2e-9 atol=5e-7
            end
        end

        # У второго уровня Фейера три равных веса. Задаём узлы вручную,
        # включая обе стороны логарифмического ядра.
        t = sqrt(2.)/4
        @test info.nodes≈[-t,0.,t] atol=2e-16
        @test info.weights≈fill(1/3,3) atol=2e-16
        a,b = node(q,x,-t),node(q,x,t)
        average(k) = (a[k]+centre.data[k]+b[k])/3
        for key in (:G,:L,:P,:face_current)
            @test direct.data[key]≈centre.data[key] rtol=2e-10 atol=2e-10
            @test r.data[key]≈average(key) rtol=2e-10 atol=2e-10
        end
        @test r.data.residual≈max.(a.residual,centre.data.residual,b.residual) atol=1e-10
        L,P = average(:L),average(:P)
        expected = LT.linked_modular_scatter(q.op,L,P)
        @test r.fresh.n≈expected.n rtol=2e-10 atol=2e-12
        @test r.fresh.p≈expected.p rtol=2e-10 atol=2e-12
        profile = LT._modular_charge(q,L)
        U,_ = LT._field_poisson(q.el,x.U,q.units.target_dimless,profile)
        @test r.profile≈profile rtol=2e-10 atol=2e-12
        @test r.fresh.U≈U rtol=2e-10 atol=2e-12
        @test info.direct.profile≈profile_gap(q,L,centre.data.L) rtol=2e-9 atol=2e-12
        @test [row.phase for row in info.rows]==info.nodes
        @test [row.weight for row in info.rows]==info.weights
        if id in (:M5,:M10)
            # Независимая двухточечная квадратура Гаусса на каждой
            # части разбиения со стыком на 7/16 ширины ячейки.
            u,v = 7/32,9/32
            z = inv(sqrt(3.))
            G = u*(node(q,x,-v-u*z).L+node(q,x,-v+u*z).L) +
                v*(node(q,x,u-v*z).L+node(q,x,u+v*z).L)
            @test entry.shifted.profile≈profile_gap(q,L,G) rtol=2e-9 atol=2e-12
            @test low≈LT.linked_modular_cell_guard(q,x;order=2).mass rtol=2e-12
            @test high≈LT.linked_modular_cell_guard(q,x;order=4).mass rtol=2e-12
            left = LT._modular_complete_step(LT._modular_cell_problem(q,-t),x,a;audit=false)
            right = LT._modular_complete_step(LT._modular_cell_problem(q,t),x,b;audit=false)
            for channel in q.op.channels
                power = sum(v.channels[channel].power for v in (left,centre,right))/3
                @test info.energy.powers[channel]≈power rtol=2e-9 atol=1.e-7
            end
        end
    end
end

@testset "Вход следующего шага из усреднённых кинетик и обновлённого U" begin
    c = fixture([1,1,1])
    q = problem(c,:M8,4)
    x = sample(q)
    raw = LT.linked_modular_step(q,x;adaptive...)
    blend = .37
    mix(k) = (1-blend).*x[k] .+ blend.*raw.fresh[k]
    wanted = (;n=mix(:n),p=mix(:p),U=mix(:U),x.mu)
    @test norm(raw.fresh.n-raw.cells.direct.fresh.n)>0
    for accelerator in (:none,:diagonal)
        seen,steps = NamedTuple[],NamedTuple[]
        out = LT.linked_modular_iterate(q,x;adaptive...,prepare=:damped,steps=1,free=2,
            accelerator,blend,observe=row->push!(seen,row),save_step=(i,r)->push!(steps,r))
        @test out.steps==length(seen)==3 && length(steps)==2
        @test [row.step for row in seen]==[1,2,3]
        @test only(out.preparation)==seen[1] && out.checks==seen[2:3]
        @test seen[1].cell.compact==(accelerator===:diagonal)
        @test seen[1].metrics.I≈raw.metrics.I rtol=2e-9 atol=2e-11
        @test all(row->row.cell.level==2 && row.cell.count==7,seen)
        compare_state(steps[1].used,wanted)
        @test steps[1].fresh===steps[2].used && out.result===steps[2]
        for (row,r) in zip(out.checks,steps)
            @test !row.cell.compact && row.cell==r.cells.info
            @test all(in(row.failures),r.cells.info.gates)
            @test row.metrics==r.metrics && row.profile==r.profile
            @test r.cells.direct.used===r.used
        end
    end
end

@testset "Полевое направление добавления на тех же узлах и той же Γ" begin
    c = fixture([1,1,1])
    base = problem(c,:M5,-4)
    x = sample(base)
    f = reshape(1 ./ (1 .+ exp.((base.op.en .- x.mu)./base.op.kT)),1,1,:,1)
    n,p = f .* x.p,(1 .- f) .* x.p
    phases = (-sqrt(2.)/4,0.,sqrt(2.)/4)
    L = sum(node(base,x,t).L for t in phases)/3
    extra = sum(node(base,x,t;n,p).L for t in phases)/3
    target = sum(LT._modular_charge(base,L+.4 .* extra))*base.units.target_dimless
    q = problem(c,:M5,-4;target)
    rows = map((:none,:diagonal)) do accelerator
        out = LT.linked_modular_iterate(q,x;adaptive...,prepare=:transfer,steps=1,
            free=1,accelerator,blend=.5)
        m = only(out.preparation).metrics
        @test m.I<1
        @test m.after≈1. atol=1e-10
        @test m.amount≈-.4 rtol=2e-8 atol=2e-10
        @test iszero(m.extension)
        out.result.used
    end
    compare_state(rows...)
end

@testset "Два тепловых корня на одних фазах при KMS на центрах" begin
    c = fixture([1,1,1])
    base = problem(c,:M5,0)
    x = sample(base)
    mu = x.mu+.022
    f = reshape(1 ./ (1 .+ exp.((base.op.en .- mu)./base.op.kT)),1,1,:,1)
    total = zero(x.n)
    for t in (-sqrt(2.)/4,0.,sqrt(2.)/4)
        g = node(base,x,t)
        total .+= (g.L .+ g.P) ./ 3
    end
    target = sum(LT._modular_charge(base,f .* total))*base.units.target_dimless
    q = problem(c,:M5,0;target)
    step = LT.linked_modular_step(q,x;adaptive...,accelerator=:diagonal)
    saved = deepcopy(step)
    control = LT.linked_modular_cell_thermal(q,step)
    @test isequal(saved,step)
    @test control.replay.count==3
    @test control.replay.mass_relative<2e-10
    @test control.replay.dyson<1e-10
    @test control.centre.mu≈mu atol=2e-10
    @test control.centre.profile≈LT._modular_charge(q,f .* total) rtol=2e-10
    measured = zero(x.n)
    for (phase,weight) in zip(step.cells.info.nodes,step.cells.info.weights)
        data = node(q,x,phase)
        axis = q.op.en .+ phase*q.op.step
        occupied = 1 ./ (1 .+ exp.((axis .- control.nodes.mu)./q.op.kT))
        measured .+= weight .* reshape(occupied,1,1,:,1) .* (data.L .+ data.P)
    end
    profile = LT._modular_charge(q,measured)
    U,_ = LT._field_poisson(q.el,x.U,q.units.target_dimless,profile)
    @test sum(profile)≈1 atol=1e-10
    @test control.nodes.profile≈profile rtol=2e-10
    @test control.nodes.U≈U atol=2e-11
    @test control.difference.U≈U-control.centre.U atol=2e-11
    @test control.difference.profile_l1≈norm(profile-control.centre.profile,1) atol=2e-10
    limited = (;q...,max_bytes=control.replay.required_bytes-1)
    @test_throws ArgumentError LT.linked_modular_cell_thermal(limited,step)
    @test_throws ArgumentError LT.linked_modular_cell_thermal(problem(c,:M5,4),step)
    states = map((:none,:diagonal)) do accelerator
        out = LT.linked_modular_iterate(q,x;adaptive...,prepare=:thermal,
            steps=1,free=1,accelerator,blend=.5)
        row = only(out.preparation)
        @test row.metrics.I≈1. atol=1e-10
        @test row.mu≈mu atol=2e-10
        @test out.result.used.mu==row.mu
        @test out.result.used.U≈.5 .* (x.U+control.centre.U) atol=2e-10
        @test out.result.metrics.kms<=1e-10
        out.result.used
    end
    compare_state(states...)
end

@testset "Кубическое расстояние до логарифмического края" begin
    old = LT._modular_cell_fejer(1)
    for level in 2:8
        fine = LT._modular_cell_fejer(level,:edge_cubic)
        @test fine.nodes[2:2:end]==old.nodes
        @test fine.nodes==-reverse(fine.nodes)
        for r in (fine,LT._modular_cell_shifted(level,:edge_cubic))
            @test minimum(r.weights)>0 && sum(r.weights)≈1
            @test all(>(0),diff(r.nodes)) && maximum(abs,r.nodes)<.5
            if level>=4
                @test dot(r.weights,r.nodes.^2)≈1/12 atol=5e-14
            end
        end
        old = fine
    end
    c = fixture([1,1,1])
    q = problem(c,:M5,-4)
    x = sample(q)
    v = LT.linked_modular_iterate(q,x;adaptive...,prepare=:damped,steps=1,free=1,
        accelerator=:diagonal,cell_rule=:edge_cubic)
    t = v.result
    r = LT.linked_modular_cell_integral(q,t.used;level=2,guard_order=2,cell_rule=:edge_cubic)
    @test t.cells.info.nodes==LT._modular_cell_fejer(2,:edge_cubic).nodes
    @test t.cells.info.nodes!=LT._modular_cell_fejer(2).nodes
    compare_state(r.fresh,t.fresh)
    @test isequal(r.cells.direct,t.cells.direct)
    @test_throws ArgumentError LT.linked_modular_step(q,x;cell_rule=:edge_cubic)
    @test_throws ArgumentError LT.linked_modular_step(q,x;adaptive...,cell_rule=:bad)
end

@testset "Ограничения адаптивной подстановки" begin
    c = fixture([1,1,1])
    q = problem(c,:M5,4)
    x = sample(q)
    step = LT.linked_modular_step
    @test_throws ArgumentError step(q,x;adaptive...,audit=false)
    for opts in ((;cell_level=-1),(;guard_order=-1),(;cell_level=4),(;guard_order=8))
        @test_throws ArgumentError step(q,x;opts...)
        @test_throws ArgumentError LT.linked_modular_iterate(q,x;opts...)
    end
    @test_throws ArgumentError step(q,x;accelerator=:diagonal)
    @test_throws ArgumentError step(q,x;adaptive...,accelerator=:block)
    for invalid in ((;quadrature=:unknown),(;cell_level=1),(;cell_level=9),
            (;guard_order=1),(;guard_order=65))
        @test_throws ArgumentError step(q,x;merge(adaptive,invalid)...)
    end
    @test_throws ArgumentError step(problem(c,:M5,4;dispersion=:truncated),x;adaptive...)
    @test_throws ArgumentError step(q,(;x...,p=-x.p);adaptive...)
    (;nz,ne,nk) = q.op
    plan = LT.linked_modular_cell_plan(nz,ne,nk,q.pad,q.workers;level=2,guard_order=2)
    @test plan.max_nodes==3 && plan.max_real==7 && plan.max_complex==12
    limited = (;q...,max_bytes=q.storage.required_bytes+plan.extra_bytes-1)
    @test_throws ArgumentError step(limited,x;adaptive...)
    @test_throws ArgumentError LT.linked_modular_iterate(q,x;adaptive...,accelerator=:diagonal,
        prepare=:transfer_newton,steps=1)
    @test_throws ArgumentError LT.linked_modular_iterate(problem(c,:M9,4),x;adaptive...,
        accelerator=:diagonal,prepare=:damped,steps=1)
    for accelerator in (:block,:wannier)
        @test_throws ArgumentError LT.linked_modular_iterate(q,x;adaptive...,accelerator,
            prepare=:damped,steps=1)
    end
end
end
