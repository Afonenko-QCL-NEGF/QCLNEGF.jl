module LinkedModularBandTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function fixture()
    p = reference_parameters(;V_period=0u"mV",Tᴸ=140u"K")
    s = ScaleSystem()
    n = NumericalParameters(;N_z=17,N_b=2,P_basis=1,N_k=3,N_E=41,N_φ=8,N_qz=13,
        spatial_layer_cells=[2,4,2,4,2,3],E_min=-0.3u"eV",E_max=0.5u"eV",M_E=0.04u"eV",
        k_max=0.5u"nm^-1",qz_max=4u"nm^-1",η_seed=0.5u"meV")
    g = build_grids(p,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,3,7,9,13,15,18]]-[0.,3.26,11.25,13.15,21.55,24.45,29.61])<=16eps(Float64)*30
    @test maximum(abs,faces[[1,3,7,9]]-ustrip.(u"nm",p.interfaces))<=16eps(Float64)*30
    profiles = LT.linked_sheet_profiles(p,n,s,g,22.7u"nm")
    geo,_ = LT.linked_reference_geometry(p,n,s,g,profiles;
        local_rank=n.N_z,projection_tolerance=1e-12,coordinates=true)
    return LT.linked_bdd_chain(p,n,s,g,profiles,geo;periods=3)
end

function injection(r,count)
    n,p,σ = ntuple(_->zeros(ComplexF64,r,r,count),3)
    for j in 1:count
        a = [.033cis(0.7i+0.3j) for i in 1:r]
        b = [.023cis(0.2i-0.7j) for i in 1:r]
        n[:,:,j] .= a*a'+(.031+.005j)*I
        p[:,:,j] .= b*b'+(.084-.002j)*I
        σ[:,:,j] .= a*b'+b*a' + .007j*I - .5im*(n[:,:,j]+p[:,:,j])
    end
    return (;σ,n,p)
end

function compare(obs,ref)
    @test obs.offset==ref.offset && obs.energy==ref.energy
    @test obs.G ≈ ref.G rtol=2e-10
    @test obs.anti ≈ ref.anti rtol=2e-10 atol=2e-11
    @test obs.residual < 1e-11
    if isnothing(ref.L)
        @test isnothing(obs.L) && isnothing(obs.P) && isnothing(obs.current)
        @test isnothing(obs.jump_relative) && isnothing(obs.jump_mixed)
        return
    end
    for name in (:L,:P,:A,:density,:density_p,:flow,:flow_p,:current)
        @test getproperty(obs,name) ≈ getproperty(ref,name) rtol=2e-10 atol=2e-11
    end
    @test obs.jump<1e-10
    for r in (obs,ref)
        @test r.jump==r.jump_relative
        @test r.jump_mixed≈norm(r.L+r.P-r.A)/max(norm(r.A),1.)
    end
    if !isnothing(ref.balance)
        for name in (:divergence,:collision,:excluded,:residual)
            @test getproperty(obs.balance,name) ≈ getproperty(ref.balance,name) rtol=2e-10 atol=2e-11
        end
        @test norm(obs.balance.residual)<1e-10
    else
        @test isnothing(obs.balance)
    end
end

@testset "Полосная цепь с общими торцами против полного обращения" begin
    c = fixture()
    U = collect(range(-.023,.019;length=17))
    E = .571
    # Нечётные и чётные окна, неполный последний блок, полная БДД,
    # две опоры хвостов Ванье и комплексная локальная рама источников.
    for (modes,tails,periods,r) in ((0,0,5,17),(5,1,8,17),(8,2,11,13),(5,2,4,17))
        frame = r==17 ? nothing : [cispi(2*(i-1)*(j-1)/17)/sqrt(17) for i in 1:17,j in 1:r]
        config = (;modes,tails,periods,phases=25)
        space = LT.linked_modular_band_space(c;config...)
        direct = LT.linked_modular_space(c;config...)
        @test space.offsets==direct.offsets
        @test space.plan.count==cld(periods,2tails+1)
        @test length(space.metric.upper)==length(space.metric.lower)==space.plan.count-1
        @test space.diagnostics.minimum_retained_weight ≈ direct.diagnostics.minimum_retained_weight
        @test space.diagnostics.gram_floor>0
        targets = LT.linked_modular_projector(space,space.offsets)
        @test sum(A->real(tr(A)),targets) ≈ space.plan.rank rtol=2e-11
        @test LT.linked_modular_projector(space) ≈ LT.linked_modular_projector(direct) rtol=2e-11
        for (m,A) in zip(space.offsets,targets)
            @test A ≈ LT.linked_modular_projector(direct,m) rtol=2e-11
            @test eigmin(Hermitian(A)) >= -2e-11
            @test eigmax(Hermitian(A)) <= 1+2e-11
        end
        (;σ,n,p) = injection(r,periods)
        for V in (-.031,.031)
            centres = collect(space.offsets)
            V<0 && reverse!(centres)
            opts = (;frame,centres,balance=true)
            result = LT.linked_modular_band_resolvent(space,2,E,U,V,σ,n,p;opts...)
            reference = LT.linked_modular_resolvent(direct,2,E,U,V,σ,n,p;opts...)
            @test all(r->r.band_method===:schur && isnothing(r.band_fallback),result)
            foreach(compare,result,reference)
            sorted = sort(result;by=x->x.offset)
            @test iszero(first(sorted).current[1]) && iszero(last(sorted).current[end])
            for i in 2:periods
                @test sorted[i-1].current[end] ≈ sorted[i].current[1] atol=2e-11
            end
        end
        compare(LT.linked_modular_band_resolvent(space,2,E,U,.031,σ,n,p;frame),
            LT.linked_modular_resolvent(direct,2,E,U,.031,σ,n,p;frame))
        compare(LT.linked_modular_band_resolvent(space,2,E+.04im,U,-.031,σ;frame),
            LT.linked_modular_resolvent(direct,2,E+.04im,U,-.031,σ;frame))
    end
end

@testset "Бюджет, ранг и некорректные области полосного обращения" begin
    c = fixture()
    config = (;modes=5,tails=1,periods=8,phases=19)
    plan = LT.linked_modular_band_plan(c;config...)
    @test plan.fits
    @test_throws ArgumentError LT.linked_modular_band_space(c;config...,max_bytes=Int(plan.required_bytes)-1)
    @test_throws ArgumentError LT.linked_modular_band_space(c;modes=5,tails=2,phases=4)
    long = LT.linked_modular_band_plan(c;config...,periods=400)
    @test long.required_bytes < LT.linked_modular_space_plan(c;config...,periods=400).required_bytes
    space = LT.linked_modular_band_space(c;config...)
    @test_throws ArgumentError LT.linked_modular_projector(space,8)
    @test_throws ArgumentError LT.linked_modular_projector(space,[0,0])
    wrong = (;space...,kernel=zero(space.kernel))
    @test_throws ArgumentError LT._modular_band_metric(wrong)
    (;σ,n,p) = injection(17,space.periods)
    U = zeros(17)
    @test_throws ArgumentError LT.linked_modular_band_resolvent(space,2,.61,U,.031,σ;balance=true)
    @test_throws ArgumentError LT.linked_modular_band_resolvent(space,2,.61+.01im,U,.031,σ,n,p)
    @test_throws ArgumentError LT.linked_modular_band_resolvent(space,2,.61,U,.031,σ,n,p;centres=[0,5])
    @test_throws DimensionMismatch LT.linked_modular_band_resolvent(space,2,.61,U,.031,σ[:,:,1:7])
end

@testset "Координатный шов против общей полосы с единичной рамой" begin
    c = fixture()
    space = LT.linked_modular_band_space(c;periods=4)
    U = collect(range(-.023,.019;length=17))
    @test all(isone,space.metric.diag)
    @test all(iszero,space.metric.upper) && all(iszero,space.metric.lower)
    @test_throws ArgumentError LT._modular_band_metric((;space...,kernel=zero(space.kernel)))
    broken = deepcopy(space)
    broken.metric.diag[2][1,1] = 2.
    @test_throws ArgumentError LT.linked_modular_band_resolvent(broken,2,.571,U,0.,
        zeros(ComplexF64,17,17,4))
    # Та же I в общем алгоритме произвольной рамы. Повторяем исходные
    # произведения и блочные дополнения Шура, включая обе строки баланса.
    plain = (;space...,plan=(;space.plan...,modes=space.nz))
    metric,_ = LT._modular_band_metric(plain)
    plain = (;plain...,metric)
    frames = (nothing,c.frame,[cispi(2*(i-1)*(j-1)/17)/sqrt(17) for i in 1:17,j in 1:13])
    for (frame,V) in zip(frames,(0.,-.031,.031))
        r = isnothing(frame) ? space.nz : size(frame,2)
        (;σ,n,p) = injection(r,space.periods)
        input = deepcopy((σ,n,p))
        centres = [1,-2,0,-1]
        args = (2,.571,U,V,σ,n,p)
        for balance in (false,true)
            obs = LT.linked_modular_band_resolvent(space,args...;frame,centres,balance)
            ref = LT.linked_modular_band_resolvent(plain,args...;frame,centres,balance)
            foreach(compare,obs,ref)
            @test all(a->!Base.mightalias(a.G,σ),obs)
            @test (σ,n,p)==input
        end
        upper = (2,.571+.027im,U,V,σ)
        obs = LT.linked_modular_band_resolvent(space,upper...;frame,centres)
        ref = LT.linked_modular_band_resolvent(plain,upper...;frame,centres)
        foreach(compare,obs,ref)
        if r==space.nz
            H = LT._modular_open_hamiltonian(space,2,U,V)
            ops = LT._modular_band_operators(space,.571,H,σ,n,p,frame,true)
            @test ops.Σ===σ && ops.N===n && ops.P===p
        end
    end
end
end
