module LinkedRadialVertexTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

@testset "Матричная вершина до усреднения выходов" begin
    (;p,chain,thermal,lower,state,args) = joint_input()
    function check(ctx,step,lo)
        (;op,w) = ctx
        lines = [LT.linked_radial_lines(ctx,step,lo,k) for k in 1:2]
        @test all(a->a.jump_error<1e-10,lines)
        @test_throws ArgumentError LT.linked_radial_lines(ctx,step,lo,0)
        wrong = (;step...,data=(;step.data...,Y=zero(step.data.Y)))
        @test_throws ArgumentError LT.linked_radial_lines(ctx,wrong,lo,1)
        @test_throws ArgumentError LT.linked_radial_weights(ctx,lines[1],0)
        @test_throws DimensionMismatch LT.linked_radial_weights(ctx,(;lines[1]...,L=zeros(1)),1)
        for j in (1,cld(length(w.centre),2),length(w.centre))
            W = [LT.linked_radial_weights(ctx,a,j) for a in lines]
            @test_throws ArgumentError LT.linked_radial_vertex(op,W[1],1,3)
            @test_throws ArgumentError LT.linked_radial_vertex(op,W[1],1,2;subtract=0)
            @test_throws DimensionMismatch LT.linked_radial_vertex(op,(;W[1]...,p=zeros(1)),1,2)
            product(nodes,mu) = LT.linked_radial_product(op,W,nodes,mu,1;anchor=1)
            @test_throws ArgumentError product([1,1],op.wk)
            @test_throws ArgumentError product([1,2],[-1.,2.])
            @test_throws DimensionMismatch product([1,2],[1.])
            ref = LT.linked_annular_reference(ctx,step.used,1,j;
                κ=args.electrostatics.grids.κ,matrices=true)
            single(ref) = LT.linked_radial_product(op,W[1:1],[1],op.wk[1:1],2;anchor=1,reference=ref)
            @test_throws ArgumentError single((;ref...,closure=1.))
            @test_throws ArgumentError single((;ref...,j=j+1))
            @test_throws ArgumentError single((;ref...,integral=(;ref.integral...,G=ref.integral.G+im*I)))
            @test_throws ArgumentError LT.linked_radial_product(op,[W[1],(;W[2]...,j=j+1)],
                1:2,op.wk,2;anchor=1)
            @test_throws ArgumentError single((;ref...,hi=2ref.hi))
            improved = single(ref)
            @test improved.corrected.impurity.n != improved.direct.impurity.n
            @test improved.corrected.LO.n ≈ improved.direct.LO.n
            Q = op.frame
            cov = op.covariance[:,:,end,LT._la_pair(1,2)]
            @test improved.corrected.impurity.n ≈ Q'*(cov.*(Q*ref.integral.L*Q'))*Q
            for ko in 1:2
                integration = LT.linked_radial_product(op,W,1:2,op.wk,ko;anchor=1)
                @test integration.physical_validation===:pending
                direct = [LT.linked_radial_vertex(op,W[k],k,ko) for k in 1:2]
                mean = map((a,b)->op.wk[1]*a+op.wk[2]*b,LT._radial_matrices.(W)...)
                base = LT.linked_radial_vertex(op,mean,1,ko)
                residual = LT.linked_radial_vertex(op,W[2],2,ko;subtract=1)
                for name in (:r,:n,:p,:h)
                    total = zeros(ComplexF64,p.r,p.r)
                    for ch in LT.COLLISION_CHANNELS
                        exact = sum(op.wk[k]*direct[k][ch][name] for k in 1:2)
                        @test exact ≈ base[ch][name]+op.wk[2]*residual[ch][name] rtol=2e-12
                        @test integration.direct[ch][name] ≈ exact
                        @test integration.leading[ch][name] ≈ base[ch][name]
                        @test integration.remainder[ch][name] ≈ op.wk[2]*residual[ch][name]
                        total .+= exact
                    end
                    @test total ≈ step.fresh[name][:,:,j,ko] rtol=1e-10 atol=1e-14
                end
                @test !iszero(residual.impurity.n)
                @test iszero(residual.alloy.n)
            end
        end
    end
    LT.linked_bdd_replay(p,chain,thermal,lower;args...,stride=1,workers=1,state,measure=check)
end
end
