module LinkedModularWFastTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture()
    (;phys,s) = joint_grid()
    # Небольшой лист гарантирует запас незанятых состояний в тестовом
    # окне. Одинаково меняются цель числа и доноры в уравнении Пуассона.
    donor = .001/(phys.f_ion*s.L₀_m^2)*u"m^-2"
    p = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(phys,k)
        for k in fieldnames(PhysicalParameters))...)
    n = NumericalParameters(;N_z=9,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[3,3,3],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(p,n,s)
    profiles = build_profiles(p,n,s,g)
    return (;p,n,s,g,profiles)
end

function problem(c,id,shift;representation=nothing,history=0,backend=:band,dispersion=:causal)
    model = LT.linked_modular_model(id;representation)
    return LT.linked_modular_problem(c.p,c.n,c.s,c.g,c.profiles,model;
        shift,periods=5,workers=2,max_bytes=2^27,phases=17,history,backend,dispersion,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function compare(q,w,S,n,p,U)
    ref = LT.linked_modular_green(q.line,U,S,n,p)
    got = LT._modular_prepare_green(w,S,n,p,U)
    @test keys(got)==(:L,:P)
    for key in (:L,:P)
        X,Y = got[key],ref[key]
        @test size(X)==size(n) && eltype(X)===ComplexF64
        @test !Base.mightalias(X,n) && !Base.mightalias(X,p)
        for k in axes(n,4), e in axes(n,3)
            A,B = X[:,:,e,k],Y[:,:,e,k]
            @test ishermitian(A) && all(>=(0),real.(diag(A)))
            @test norm(A-B)<=2e-12*norm(B)+512nextfloat(0.)
        end
    end
    return got
end

function compare_rows(rows,ref)
    @test length(rows)==length(ref)
    for (a,b) in zip(rows,ref)
        @test a.mode===b.mode && a.step==b.step
        @test a.mu≈b.mu rtol=2e-9 atol=2e-12
        for key in keys(a.metrics)
            @test a.metrics[key]≈b.metrics[key] rtol=2e-9 atol=2e-12
        end
        @test a.mixing.clipped==b.mixing.clipped
        @test a.mixing.coeff≈b.mixing.coeff rtol=2e-9 atol=2e-11
        @test a.mixing.amount≈b.mixing.amount rtol=2e-9 atol=2e-12
    end
end

function compare_state(a,b)
    for key in (:n,:p,:U,:mu)
        @test a[key]≈b[key] rtol=2e-9 atol=2e-12
    end
end

@testset "Положительный отклик в W5 и W8 на всей опоре и при переносе" begin
    c = fixture()
    for (id,m,dispersion) in ((:M1,0,:causal),(:M1,4,:causal),(:M2,-4,:causal),
            (:M2,4,:truncated))
        q = problem(c,id,m;dispersion)
        w = LT._modular_wfast_problem(q)
        x = LT.linked_modular_seed(q;width=.08,mu=.031)
        S = LT._modular_prepare_sigma(q,x)
        initial = deepcopy((x,S))
        physical = compare(q,w,S,x.n,x.p,x.U)
        if !iszero(m)
            @test q.line.counts==[5,6]
            @test q.pad==(dispersion===:causal ? 8 : 0)
            n,p = zero(x.n),copy(x.p)
            LT._modular_reoccupy!(q.op,n,p,x.mu)
            aux = compare(q,w,S,n,p,x.U)
            @test aux.L+aux.P≈physical.P rtol=2e-10
            @test !isapprox(aux.L+aux.P,physical.L+physical.P)
        end
        @test (x,S)==initial
    end
    # Независимые линии с очень разными массами. Восстановление
    # малой линии вычитанием из спектральной функции потеряло бы её.
    q = problem(c,:M2,-4)
    w = LT._modular_wfast_problem(q)
    x = LT.linked_modular_seed(q;width=.08)
    S = LT._modular_prepare_sigma(q,x)
    n,p = zero(x.n),zero(x.p)
    n[2,2,6,1] = 0x1p-500
    p[8,8,17,1] = 0x1p-1030
    tiny = compare(q,w,S,n,p,x.U)
    @test !iszero(tiny.L) && !iszero(tiny.P)
end

@testset "Три шага подготовки и независимый свободный выход" begin
    c = fixture()
    for (id,rep,shift,mode,depth) in ((:E0,:wannier_5,0,:thermal,0),
            (:E0,:wannier_8,-4,:damped,3),(:M1,nothing,4,:transfer,0),
            (:M2,nothing,0,:thermal,0),(:M2,nothing,-4,:damped,3))
        q = problem(c,id,shift;representation=rep,history=depth)
        w = LT._modular_wfast_problem(q)
        start = LT.linked_modular_seed(q;width=.08,mu=.031)
        saved = deepcopy(start)
        expected,ref = LT._modular_prepare(q,start,mode,3,.35,identity)
        seen = NamedTuple[]
        got,rows = LT._modular_prepare(w,start,mode,3,.35,r->push!(seen,r))
        @test start==saved && rows==seen && length(rows)==3
        compare_rows(rows,ref)
        compare_state(got,expected)
        # На выходе подготовительная обёртка больше не участвует.
        a = LT.linked_modular_step(q,got;check_pairs=true)
        b = LT.linked_modular_step(q,expected;check_pairs=true)
        compare_state(a.fresh,b.fresh)
        @test a.profile≈b.profile rtol=2e-9 atol=2e-12
        @test a.moments.current≈b.moments.current rtol=2e-9 atol=2e-7
        @test LT.linked_modular_failures(a.metrics,shift)==LT.linked_modular_failures(b.metrics,shift)
        route = LT.linked_modular_iterate(q,start;prepare=mode,steps=3,free=1,
            blend=.35,check_pairs=true,accelerator=:wannier)
        compare_rows(route.preparation,ref)
        compare_state(route.result.used,expected)
        compare_state(route.result.fresh,b.fresh)
        @test route.steps==4 && route.checks[1].mode===:free
    end
end

@testset "Чередование пакетов и отказы вне области применимости" begin
    c = fixture()
    q = problem(c,:M1,4)
    w = LT._modular_wfast_problem(q)
    x = LT.linked_modular_seed(q;width=.08,mu=.031)
    # Дефицит числа требует второго отклика на исходной Σ.
    ref = (;x...,n=zero(x.n),p=x.p+x.n)
    got = deepcopy(ref)
    for (i,mode) in enumerate((:transfer,:damped,:transfer))
        ref,a = LT._modular_prepare(q,ref,mode,1,.35,identity)
        got,b = LT._modular_prepare(w,got,mode,1,.35,identity)
        i==1 && @test only(b).metrics.amount<0
        compare_rows(b,a)
        compare_state(got,ref)
    end
    @test_throws ArgumentError LT._modular_wfast_problem(problem(c,:M3,0))
    @test_throws ArgumentError LT._modular_wfast_problem(problem(c,:M1,0;backend=:direct))
    @test_throws ArgumentError LT._modular_wfast_problem((;q...,max_bytes=1))
    S = LT._modular_prepare_sigma(q,x)
    bad = copy(x.n)
    bad[1,2,1,1] = bad[2,1,1,1] = 1.e-180
    @test_throws ArgumentError LT._modular_prepare_green(w,S,bad,x.p,x.U)
    bad = copy(x.p)
    bad[1,1,1,1] = -1.e-180
    @test_throws ArgumentError LT._modular_prepare_green(w,S,x.n,bad,x.U)
    @test_throws DimensionMismatch LT._modular_prepare_green(w,S,x.n,x.p[:,:,2:end,:],x.U)
    S[1,1,1,1] += .01im
    @test_throws ArgumentError LT._modular_prepare_green(w,S,x.n,x.p,x.U)
end
end
