module LinkedRadialSourcesTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

@testset "Площадь и раздельные источники" begin
    parent = [0.,4.,9.]
    faces = [0.,1.,4.,6.,9.]
    a = reshape(ComplexF64[2,6,9,4],1,1,1,4)
    x = (;r=a,n=2a,p=3a,h=(1-im)*a,U=[7.])
    y = LT.linked_radial_sources(x,parent,faces;fold=true)
    @test vec(y.r) ≈ [5.,6.]
    @test y.n==2y.r && y.p≈3y.r && y.h≈(1-im)*y.r
    @test y.U==x.U && y.U!==x.U
    z = LT.linked_radial_sources(y,parent,faces)
    @test vec(z.r) ≈ [5.,5.,6.,6.]
    for k in (:r,:n,:p,:h)
        @test sum(vec(z[k]).*diff(faces)) ≈ sum(vec(x[k]).*diff(faces))
        @test LT.linked_radial_sources(z,parent,faces;fold=true)[k] ≈ y[k]
    end
    @test_throws ArgumentError LT.linked_radial_sources(y,parent,[0.,1.,3.,9.])
    @test_throws ArgumentError LT.linked_radial_sources(y,parent,[0.,4.,4.,9.])
    @test_throws ArgumentError LT.linked_radial_sources(y,parent,[0.,4.,10.])
    @test_throws DimensionMismatch LT.linked_radial_sources(x,parent,faces)
    @test_throws DimensionMismatch LT.linked_radial_sources((;x...,h=y.h),parent,faces;fold=true)
end

@testset "Произведение до свёртки и первый момент" begin
    plan = LT._field_children([0.,4.],[0.,1.,4.])
    p = (;r=1,spin_degeneracy=2,current_scale=4π^2,energy_scale_eV=.1)
    w = (;centre=2:3,step=1.,voltage=1.,lower=[-1.,0.,1.,2.])
    x = reshape(complex.([1.,3.,5.,1.]),1,1,2,2)
    y = reshape(complex.([4.,1.,2.,3.]),1,1,2,2)
    q = LT._field_radial_products(p,w,plan,(;n=x,p=zero(x)),(;L=zero(y),P=y))
    @test vec(q.joint.collision) ≈ [34.,12.]
    @test vec(q.separate.collision) ≈ [40.,15.]
    @test vec(q.covariance.collision) ≈ [-6.,-3.]
    @test vec(q.covariance.power) ≈ [.3,-.15]
    swapped = LT._field_radial_products(p,w,plan,(;p=x,n=zero(x)),(;P=zero(y),L=y))
    @test swapped.covariance.power ≈ -q.covariance.power
end

@testset "Повторный вход в Дайсон" begin
    (;p,chain,thermal,lower,state,args) = joint_input()
    el = args.electrostatics
    faces = LT._annular_faces(el.grids).^2
    parent = [0.,last(faces)]
    function check(ctx,step,lo)
        X = step.used
        a = LT.linked_radial_step(ctx,X,el,parent,faces;products=true)
        for (i,key) in enumerate((:used,:fresh))
            q = a.radial.products[key]
            @test vec(q.joint.collision)≈a.currents.collision[:,i] atol=1e-10
            @test sum(q.joint.power)≈a.currents.balance[key] atol=1e-10
            for kind in (:collision,:power)
                @test q.joint[kind]-q.separate[kind]≈q.covariance[kind] atol=1e-10
            end
        end
        split = LT.linked_radial_step(ctx,X,el,parent,faces;average_input=true)
        @test split.data==a.data && split.charge==a.charge && split.used===X
        @test all(k->split.fresh[k]!=a.fresh[k],(:r,:n,:p,:h))
        same = LT.linked_radial_step(ctx,X,el,faces,faces;average_input=true)
        @test same.fresh==a.fresh
        @test a.used===X && a.currents.direct≈step.currents.direct
        b = LT.linked_radial_step(ctx,X,el,parent,faces;average=true)
        @test b.physical_validation===:pending && b.radial.average
        @test b.used.U==X.U && b.transfer.amount==0
        for k in (:r,:n,:p,:h)
            expected = sum(X[k][:,:,:,i]*p.wk[i] for i in eachindex(p.wk))/sum(p.wk)
            @test all(i->b.used[k][:,:,:,i]≈expected,eachindex(p.wk))
        end
        c = LT.linked_radial_step(ctx,b.fresh,el,parent,faces)
        @test c.used===b.fresh && c.transfer.amount==0
        bad = (;el...,grids=(;κ=el.grids.κ,wᵏ=el.grids.wᵏ.^2))
        @test_throws ArgumentError LT.linked_radial_step(ctx,X,bad,parent,faces)
    end
    LT.linked_bdd_replay(p,chain,thermal,lower;args...,stride=1,workers=1,state,measure=check)
end
end
