module LinkedMatsubaraEquilibriumTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_la_reference.jl")

function equilibrium_case()
    phys,s = physical_at(0.),ScaleSystem()
    n = NumericalParameters(;N_z=sites,N_b=sites,P_basis=1,N_E=count_E,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=rings,k_max=.2u"nm^-1",
        N_φ=angle_count,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    @test maximum(abs,[g.x.-g.wˣ./2;last(g.x)+last(g.wˣ)/2] .- collect(0:3)./3)<16eps()
    profiles = LT.linked_sheet_profiles(phys,n,s,g,5u"nm")
    geo,_ = LT.linked_reference_geometry(phys,n,s,g,profiles;
        local_rank=3,projection_tolerance=1e-12)
    chain = LT.linked_bdd_chain(phys,n,s,g,profiles,geo;periods=3)
    Q = ComplexF64.(chain.frame)
    opt = ScatteringOptions(LO=true,acoustic=false,impurity=false,IFR=false,alloy=false)
    lo = LT.linked_reference_kernels(phys,s,g,profiles,Q,opt;lo_longitudinal=:continuum).kernel
    la = LT.linked_inelastic_la(phys,s,g,Q;max_bytes=2^23,cutoff=cap,order=20,
        phase_limit=6.,nangle=angle_count,workers=2)
    a = LT.linked_equilibrium_problem(merge(geo,(local_frame=Q,)),phys,s,g,
        LT.with_inelastic_la(lo,la),zeros(ComplexF64,3,3,2,5))
    return a.problem,chain,(;a.thermal_energy,a.phonon_energy,
        electrostatics=(;profiles,grids=g,scales=s))
end

@testset "Открытая цепь с листом доноров и тепловыми фононами" begin
    p,chain,args = equilibrium_case()
    solve(;kw...) = LT.linked_matsubara_equilibrium(p,chain;args...,kw...)
    for bad in ((;workers=0),(;free_steps=7),(;poisson_steps=0),(;tolerance=NaN),
            (;grid=:invalid),(;thermal_energy=0.),(;phonon_energy=-1.))
        @test_throws ArgumentError solve(;bad...)
    end
    @test_throws ArgumentError LT.linked_matsubara_equilibrium(p,
        merge(chain,(frame=-chain.frame,));args...)
    first_step = solve(;max_dress=1,workers=1)
    @test first_step.status===:budget && isnothing(first_step.control)
    @test isnothing(first_step.previous) && iszero(first_step.used)
    @test iszero(first_step.potential) && first_step.bare_mu==first_step.mu
    @test first_step.history[1].number ≈ 1. atol=1e-11
    @test sum(first_step.raw_profile) ≈ 1. atol=2e-11
    @test !iszero(first_step.fresh)
    trace = NamedTuple[]
    out = solve(;observe=x->push!(trace,x),workers=1)
    @test out.status===:converged && out.control.passed
    @test length(out.control.indices)==33
    @test trace == out.history && out.free_count==8
    @test any(x->x.action===:poisson,trace)
    @test all(x->x.action===:free && x.delta_mu==0 && x.r_P<=1e-9 &&
        x.r_sigma<=1e-12 && x.r_green<=1e-11,trace[end-8:end])
    @test sum(out.profile) ≈ 1. atol=1e-11
    @test norm(out.profile-out.raw_profile,1)<=2e-11
    @test norm(out.used-out.fresh)<1e-10
    @test abs(dot(out.potential,args.electrostatics.grids.wˣ))<1e-10
    again = solve(;workers=2,compress=true,grid=:refined)
    @test again.status===:converged
    @test length(again.indices)>length(out.indices)
    @test norm(out.profile-again.profile,1)<1e-10
    @test out.mu ≈ again.mu atol=1e-10
    @test out.potential ≈ again.potential atol=1e-10
    @test !hasproperty(out,:contour)
    @test !hasproperty(solve(;max_dress=1,contour=true),:contour)
    @test_throws ArgumentError LT.linked_contour_grid(0,.1,.1)
    @test_throws ArgumentError LT.linked_contour_grid(5,.1,NaN)
    @test_throws ArgumentError LT.linked_contour_grid(5,-.1,.1)
    grid = LT.linked_contour_grid(64,.367,.04308666)
    @test (grid.pad,grid.length,grid.stride)==(64,960,1)
    calls = NamedTuple[]
    check = solve(;workers=2,contour=true,observe_contour=x->push!(calls,x))
    @test check.status===:converged
    @test check.contour.passed
    @test check.contour.profile_L1<=1e-10
    @test check.mu==out.mu && check.potential==out.potential
    for (i,rule) in enumerate(check.contour.rules)
        t = rule.report
        @test t.passed && t.free_count>=8 && t.profile_L1<=1e-10 && t.r_P<=1e-9
        @test count(row->row.index==i,calls)==length(t.history)
        @test abs(sum(t.by_ring)-1)<1e-10 && abs(t.number-1)<1e-10
        @test size(rule.used)==size(rule.fresh)==size(rule.previous)==(3,3,t.length,2)
        @test all(x->max(x.r_sigma,x.r_green)<=1e-8,t.history[end-7:end])
    end
    @testset "Переход с двух контуров и повтор свободного входа" begin
        advance(;initial=check,kw...) = LT.linked_matsubara_field(p,chain,initial;
            args...,stride=1,steps=12,workers=2,seed=.005,kw...)
        @test_throws ArgumentError advance(;initial=out)
        for bad in ((;steps=0),(;stride=0),(;stride=10000),(;free_steps=7),
                (;workers=0),(;seed=0.),(;grid=:refined))
            @test_throws ArgumentError advance(;bad...)
        end
        @test_throws ArgumentError LT._field_centres((;chain...,x=reverse(chain.x)),
            args.electrostatics.grids)
        @test advance(;max_dress=1,stride=-1).status===:zero_budget
        @test !LT._field_zero_dissipative(fill(1e-30im,1,1))
        direct = advance()
        @test direct.status===:budget && direct.free_count==0 && !direct.resume
        @test direct.lower.passed && direct.bridge.passed && direct.bridge.minimum_psd>=-1e-10
        @test direct.bridge.zero_audit.passed && direct.bridge.kms<=1e-10
        @test length(direct.bridge.zero_audit.channel_kms)==5
        @test maximum(direct.bridge.zero_audit.channel_kms)<=1e-10
        @test !isnothing(direct.history[11].prediction)
        @test all(x->x.mode===:prepare && abs(x.number-1)<1e-10,direct.history)
        trial = (;direct.rule,direct.shift,check.potential,check.mu,direct.lower,
            prepared=direct.state.used)
        replay = advance(;steps=2,restart=trial)
        @test replay.resume && replay.status===:drift && replay.free_count==0
        @test replay.bridge.zero_audit==direct.bridge.zero_audit
        @test first(replay.history).mode===:replay && last(replay.history).mode===:free
        @test all(x->iszero(x.amount),replay.history)
        @test first(replay.history).current ≈ last(direct.history).current atol=1e-7
        @test replay.state.used.n ≈ direct.state.fresh.n rtol=1e-11
        @test_throws ArgumentError advance(;stride=-1,restart=trial)
        @test_throws ArgumentError advance(;restart=(;trial...,mu=nextfloat(check.mu)))
    end
end
end
