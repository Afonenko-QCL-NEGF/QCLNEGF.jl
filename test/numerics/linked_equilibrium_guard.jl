module LinkedEquilibriumGuardTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_la_reference.jl")

function equilibrium_input()
    x = prepare(;bias=0.)
    q = ComplexF64[1 0 0;0 .6 .8;0 -.8 .6]
    geom = merge(x.geom,(;local_frame=q))
    # Помимо совместимой с LA сетки берём ненулевую оптическую ветвь.
    profiles = build_profiles(x.phys,x.n,x.s,x.g)
    opt = ScatteringOptions(LO=true,acoustic=false,impurity=false,IFR=false,alloy=false)
    lo = LT.linked_reference_kernels(x.phys,x.s,x.g,profiles,q,opt;lo_longitudinal=:continuum).kernel
    la = LT.linked_inelastic_la(x.phys,x.s,x.g,q;max_bytes=2^23,cutoff=cap,order=20,
        phase_limit=6.,nangle=angle_count,workers=2)
    build(v) = LT.linked_equilibrium_problem(geom,x.phys,x.s,x.g,v,x.anchor).problem
    return build(LT.with_inelastic_la(lo,la)),build(lo)
end

@testset "Прямая приёмка теплового шага после защищённой БПФ" begin
    p,elastic = equilibrium_input()
    args = (;thermal_energy=p.v.la.kT,phonon_energy=.2,seed_broadening=.05,eta=.05,
        tolerance=1e-8,max_dress=140,free_steps=2,spectral_scatter=true,
        packed_vertices=true,packed_kinetics=true)
    budget = LT.la_guard_storage(p.nz,p.r,p.nk,p.ne,length(p.v.la.emission)-1,2).peak
    options = (;max_bytes=budget)
    for bad in ((;),true,(;max_bytes=budget,mode=:slow),(;max_bytes=budget-1),
            (;options...,audit_period=25),(;options...,audit_period=1.5))
        @test_throws ArgumentError LT.linked_equilibrium(p;args...,la_guard=bad)
    end
    @test_throws ArgumentError LT.linked_equilibrium(p;args...,la_guard=options,
        spectral_scatter=false,packed_vertices=false,packed_kinetics=false)
    @test_throws ArgumentError LT.linked_equilibrium(elastic;args...,la_guard=options)

    direct = LT.linked_equilibrium(p;args...)
    @test !hasproperty(direct,:la_guard) && !hasproperty(first(direct.history),:la_check)
    seen = Symbol[]
    observe = row -> row.stage == :dress && push!(seen,row.la_check.mode)
    guarded = LT.linked_equilibrium(p;args...,la_guard=options,observe)
    @test guarded.dressed_converged && direct.dressed_converged
    @test seen == [r.la_check.mode for r in guarded.history]
    @test first(seen) == :audit && :fft in seen
    @test seen[end-2] in (:freeze,:audit) && seen[end-1:end]==[:direct,:direct]
    @test all(r->r.r_sigma≤args.tolerance,last(guarded.history,3))
    info = guarded.la_guard
    @test info.direct_only && !info.shutdown
    @test info.calls == length(seen)
    @test info.audits == count(in((:freeze,:audit)),seen)
    @test info.direct == info.audits+count(==(:direct),seen)
    @test getproperty.(guarded.free,:collision_method)==[:packed_pair,:coordinate]
    @test guarded.last_dressed.μ ≈ direct.last_dressed.μ atol=1e-12
    @test guarded.source ≈ direct.source rtol=2e-12
    @test guarded.occupation ≈ direct.occupation rtol=2e-12
    @test guarded.source == LT.scatter_packed!(similar(guarded.source),guarded.occupation,p.v)

    # На каждом аудите дальше передаётся точный прямой ответ.
    reference = LT.linked_equilibrium(p;args...,max_dress=3)
    checked = LT.linked_equilibrium(p;args...,max_dress=3,la_guard=(;options...,audit_period=1))
    @test !checked.dressed_converged
    @test checked.la_guard.audits == 3
    @test checked.source == reference.source
    @test getproperty.(checked.history,:r_sigma) == getproperty.(reference.history,:r_sigma)
end
end
