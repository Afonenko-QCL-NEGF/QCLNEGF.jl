module LinkedModularRadialSuccessTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

# Один класс в поле, семь энергий, два торца. Даже весь спектр
# 3(7+2)=27 помещается в одну формулу с 32 узлами. В этом тесте
# существенны фактические полюса в знаменателе и прямой контроль.
@testset "M5 в поле с полюсами в общей радиальной мере" begin
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,spatial_layer_cells=[1,1,1],
        N_E=7,E_min=-20u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    q = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(:M5);shift=1,periods=3,workers=1,max_bytes=2^27,
        la_options=(;cutoff=19u"meV",nangle=8,order=16,phase_limit=6.))
    @test q.op.channels==(:LO,:acoustic) && q.op.stride==2 && q.pad==1
    @test q.op.lo_groups==2 && q.op.other_groups==1 && q.op.la===:inelastic_paired
    x = LT.linked_modular_seed(q;width=.12,mu=.031)
    r = LT.linked_modular_step(q,x;radial_rule=:rational,radial_order=32,
        radial_nodes=32,radial_rank=27,check_pairs=true)
    (;rings,info,original,control) = r.radial
    @test all(v->v.search.complete && v.search.count==v.search.maximum_rank==27,rings)
    @test any(v->v.rule.mode===:rational && !isempty(v.rule.poles),rings)
    @test info.fallback==0 && info.evaluations==97 && isempty(info.gates)
    @test r.used===original.used===control.used===x
    @test all(c->c.pairs.absorption>0 && c.pairs.emission>0,r.channels)
    @test max(info.direct.L,info.direct.P)>1.e-8
    @test !info.coverage_verified
end
end
