module LinkedModularOffgridIterationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem(id,shift;cells=[1,1,1],history=0,width=.12)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=sum(cells),N_b=3,P_basis=1,N_E=21,spatial_layer_cells=cells,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    idx = 1 .+ [0;cumsum(cells)]
    @test maximum(abs,faces[idx]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[idx[2:3]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    model = LT.linked_modular_model(id)
    q = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),model;
        shift,periods=3,workers=1,max_bytes=2^28,phases=17,history,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    plan = LT.linked_modular_plan(phys,n,s,g,model;
        shift,periods=3,workers=1,max_bytes=2^28,phases=17,history,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    return q,plan
end

@testset "Прямое обновление каждой фазы и общего потенциала" begin
    for (id,shift,cells,acc) in ((:M3,0,[1,1,1],:diagonal),(:M5,4,[1,1,1],:diagonal),
            (:M10,-4,[1,1,1],:block),(:M1,3,[3,3,3],:wannier))
        base,plan = problem(id,shift;cells,history=2)
        s = 3
        p = LT.linked_modular_offgrid_plan(plan,base.model,s;max_bytes=base.max_bytes)
        q = LT.linked_modular_offgrid(base,s)
        @test p.required_bytes>=q.storage.required_bytes
        @test q.offgrid==p.offgrid && p.step==q.op.step==base.op.step/s
        @test q.op.en[2:3:end]==base.op.en && q.el.grids.ε==q.op.en
        @test q.line.shift==p.shift==shift*s
        @test q.pad==p.pad==base.pad*s
        @test q.line.spaces===base.line.spaces
        @test q.groups.groups==s*base.groups.groups
        @test_throws ArgumentError LT.linked_modular_offgrid_plan(plan,base.model,s;
            max_bytes=p.required_bytes-1)
        @test_throws ArgumentError LT.linked_modular_offgrid((;base...,max_bytes=q.storage.required_bytes-1),s)
        @test_throws ArgumentError LT.linked_modular_offgrid(q,s)
        @test_throws ArgumentError LT.linked_modular_offgrid(base,4)
        x = LT.linked_modular_seed(q;width=.09,mu=.031)
        t = LT.linked_modular_iterate(q,x;prepare=iszero(shift) ? :thermal : :damped,
            accelerator=acc,steps=2,free=2,check_pairs=true)
        r = t.result
        @test size(r.fresh.n,3)==plan.ne*s
        @test all(isfinite,r.metrics)
        previous = LT.linked_modular_step(q,r.used;check_pairs=true)
        @test r.data.L≈previous.data.L rtol=2.e-12
        @test r.fresh.U≈previous.fresh.U rtol=2.e-12
        @test r.fresh.n≈previous.fresh.n rtol=2.e-12
        @test r.fresh.p≈previous.fresh.p rtol=2.e-12
        v = LT.linked_modular_offgrid_control(base,q,r)
        @test v.centres.used.n==r.used.n[:,:,2:3:end,:]
        @test all(isfinite,v.info.sources) && all(isfinite,v.info.integral)
        @test v.info.dispersion>0 && v.info.sources.used_p>0 && v.info.integral.L>0
        @test v.centres.data.G≈v.transfer.data.G[:,:,2:3:end,:] rtol=2.e-10
        if iszero(shift)
            @test v.transfer.metrics.kms<1.e-10
        else
            @test v.transfer.used.p==repeat(v.centres.used.p;inner=(1,1,s,1))
            @test v.centres.data.P≈v.transfer.data.P[:,:,2:3:end,:] rtol=2.e-10
        end
        nochange = LT.linked_modular_offgrid_control(base,q,v.transfer)
        @test maximum(abs,values(nochange.info.sources))<1.e-9
        @test nochange.info.dispersion<1.e-10
    end
end

end
