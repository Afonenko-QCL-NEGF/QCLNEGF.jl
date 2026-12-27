module LinkedModularStepTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

@testset "Наследование вариантов, один переключатель на переход" begin
    choices = [LT.linked_modular_model(i==0 ? "E0" : "M$i") for i in 0:10]
    fields = (:lo,:representation,:representation,:groups,:la,:impurity,:alloy,:ifr,:covariance,:groups)
    for (a,b,f) in zip(choices,choices[2:end],fields)
        @test [k for k in keys(a) if k!==:id && a[k]!=b[k]]==[f]
    end
    for id in (:E0,:M1,:M2,:M3,:M4,:M5,:M6,:M7,:M8,:M9,:M10)
        @test LT.linked_modular_model(id)==LT.linked_modular_model(String(id))
    end
    @test_throws ArgumentError LT.linked_modular_model(:other)
    @test_throws ArgumentError LT.linked_modular_model(:M1;representation=:wannier_8)
end

function grid()
    (;phys,s)=joint_grid()
    n=NumericalParameters(;N_z=9,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[3,3,3],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g=build_grids(phys,n,s)
    profiles=build_profiles(phys,n,s,g)
    return (;phys,n,s,g,profiles)
end
function build(c,m;shift=0,backend=:band,max_bytes=2^27,representation=nothing,
        dispersion=:causal,workers=2,history=0)
    model = LT.linked_modular_model(m;representation)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,model;
        shift,periods=3,backend,dispersion,workers,max_bytes,phases=9,history,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

@testset "Общая подстановка и баланс на одних источниках при обоих знаках" begin
    c = grid()
    for model in (:E0,:M1,:M2,:M3,:M4,:M5,:M6,:M7,:M8,:M9,:M10)
        q=build(c,model)
        @test q.op.en==c.g.ε && q.line.voltage==0
        @test (:LO in q.op.channels)==(model!==:E0)
        x=LT.linked_modular_seed(q;width=.04)
        result=LT.linked_modular_step(q,x;check_pairs=true)
        @test result.used===x && result.fresh.mu===x.mu
        @test result.metrics.I≈sum(result.profile)
        @test result.metrics.jump<1.e-10
        @test result.metrics.kms<1.e-10
        @test result.metrics.psd_relative>=-1.e-10
        @test maximum(abs,result.moments.current)<1.e-5
        @test isapprox(sum(ch.power for ch in result.channels),result.metrics.fresh;atol=1.e-9)
        @test keys(result.channels)==q.op.channels
        @test q.storage.required_bytes<=q.max_bytes
        if model==:E0
            @test iszero(result.channels.acoustic.pairs.power)
            @test q.groups.groups==q.op.ne
        end
    end
    for shift in (-4,4), m in (:M1,:M10)
        q=build(c,m;shift)
        q0=build(c,m;shift,backend=:direct,workers=1)
        x=LT.linked_modular_seed(q;width=.04)
        out=LT.linked_modular_step(q,x)
        ref=LT.linked_modular_step(q0,x)
        for key in (:G,:L,:P,:face_current)
            @test isapprox(out.data[key],ref.data[key];rtol=5.e-10,atol=1.e-10)
        end
        @test out.profile≈ref.profile rtol=5.e-10
        @test out.fresh.U≈ref.fresh.U rtol=5.e-9 atol=5.e-12
        @test abs(out.metrics.current_mean-ref.metrics.current_mean)<=1.e-5
        @test !haskey(out.metrics,:kms)
        @test out.metrics.continuity_max<1.e-5
        @test out.metrics.jump<1.e-10
        @test maximum(abs,out.moments.local_error)<1.e-5
        next=LT.linked_modular_step(q,out.fresh;audit=false)
        @test next.used===out.fresh && isnothing(next.window)
        truncated=LT.linked_modular_step(build(c,m;shift,dispersion=:truncated),x)
        @test !isapprox(truncated.data.G,out.data.G;rtol=1.e-13)
        @test_throws ArgumentError LT.linked_modular_step(q,(;x...,mu=NaN))
        @test_throws ArgumentError LT.linked_modular_seed(q;width=0.)
    end
    @test_throws ArgumentError build(c,:M1;max_bytes=1000)
    @test_throws ArgumentError build(c,:M1;shift=21)
    @test_throws ArgumentError build(c,:M1;dispersion=:omitted)
end
end
