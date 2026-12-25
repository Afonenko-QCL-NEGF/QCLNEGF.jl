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
        # Две независимые узловые подстановки. При фиксированной вершине
        # усреднение их выходов линейно, усреднение входов Дайсона нет.
        t = 4π .* [0.;cumsum(p.wk)]
        base = chain.radial
        function sample(sign)
            node = t[1:end-1] .+ (0.5+sign/sqrt(12)).*diff(t)
            c = (;ctx.chain...,diagonal=base.base .+ base.slope .* transpose(node))
            LT._field_map((;ctx...,chain=c),X,el;audit=false)
        end
        l,r = sample(-1),sample(1)
        paired = LT.linked_radial_step(ctx,X,el,parent,faces;radial_order=2,products=true)
        repeated = LT.linked_bdd_replay(p,chain,thermal,lower;args...,stride=1,workers=1,state=X,radial_order=2)
        @test repeated.radial_order==2 && repeated.fresh==paired.fresh
        @test repeated.check.r_identity<1e-8
        common=(;args...,stride=1,workers=1,state=X,radial_order=2,drive_boundary=:shared_paired)
        shared=LT.linked_bdd_replay(p,chain,thermal,lower;common...)
        @test shared.drive_boundary===:shared_paired
        @test shared.check.r_identity<1e-8 && iszero(shared.transfer.amount)
        @test shared.currents.balance.seam_L1<1e-6
        @test abs(shared.currents.balance.collision_used)<1e-6
        @test abs(shared.currents.balance.collision_fresh)<1e-6
        dyson=LT.linked_bdd_replay(p,chain,thermal,lower;common...,mode=:dyson)
        integral=LT.linked_bdd_replay(p,chain,thermal,lower;common...,mode=:integrate)
        @test dyson.data==integral.data==shared.data
        @test integral.charge==shared.charge
        @test_throws ArgumentError LT.linked_bdd_replay(p,chain,thermal,lower;common...,drive_boundary=:shared)
        @test paired.radial.order==2 && iszero(paired.transfer.amount)
        @test abs(paired.currents.balance.collision_fresh)<1e-6
        @test minimum(LT._field_positivity((paired.fresh.n,paired.fresh.p),1)) >= -1e-10
        for key in (:r,:n,:p,:h,:U)
            @test paired.fresh[key] ≈ (l.fresh[key]+r.fresh[key])/2 rtol=1e-10 atol=1e-12
        end
        for key in (:G,:Y,:L,:P)
            @test paired.data[key] ≈ (l.data[key]+r.data[key])/2 rtol=1e-10
        end
        for key in (:current,:direct,:flux)
            @test paired.currents[key] ≈ (l.currents[key]+r.currents[key])/2 atol=1e-7
        end
        @test paired.charge.profile ≈ (l.charge.profile+r.charge.profile)/2
        @test paired.fresh.n != a.fresh.n
        early = LT.linked_radial_step(ctx,paired.fresh,el,parent,faces;radial_order=2,average=true)
        after = LT.linked_radial_step(ctx,paired.fresh,el,parent,faces;radial_order=2)
        @test after.used===paired.fresh && after.used.U==early.used.U
        @test after.data.G != early.data.G && after.data.Y != early.data.Y
        @test after.charge.profile != early.charge.profile
        for order in (-1,true,1.5,129)
            @test_throws ArgumentError LT.linked_radial_step(ctx,X,el,parent,faces;radial_order=order)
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
