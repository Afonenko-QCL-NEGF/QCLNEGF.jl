module LinkedAnnularUpdateTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

@testset "Отдельные меры одного шага при пересборке пяти инжекций" begin
    (;p,chain,thermal,lower,state,args) = joint_input()
    κ = args.electrostatics.grids.κ
    saved = deepcopy(state)
    @test_throws ArgumentError LT.linked_bdd_replay(p,chain,thermal,lower;args...,stride=0,workers=1,state)
    for stride in (1,-1)
        function check(ctx,step,lo)
            for (k,j,axis) in ((1,1,:energy),(2,length(ctx.w.centre)÷2,:k2))
                x = LT.linked_annular_update(ctx,step,lo,k,j;κ,axis,method=:direct,order=4,
                    scan=2,max_evaluations=96,atol=1.e-6,rtol=0.)
                @test length(x.injections)==5 && x.changes.source_error<=1.e-10
                @test x.changes.measurement_change==map(-,x.used.value,x.changes.original)
                @test x.changes.solution_change==map(-,x.updated.value,x.used.value)
                for key in keys(x.updated.value)
                    total = sum(v->v.value[key],x.injections)
                    err = x.updated.error[key]+sum(v->v.error[key],x.injections)
                    @test norm(total-x.updated.value[key],Inf)<=err+1.e-10
                end
                failed = LT.linked_annular_update(ctx,step,lo,k,j;κ,axis,method=:direct,max_evaluations=0)
                @test !failed.used.accepted && isnothing(failed.changes.measurement_change)
                @test isnothing(failed.changes.solution_change)
            end
            fake = (;step.fresh...,n=copy(step.fresh.n))
            fake.n[1,1,1,1] += .01
            @test_throws ArgumentError LT.linked_annular_update(ctx,(;step...,fresh=fake),lo,1,1;κ)
        end
        LT.linked_bdd_replay(p,chain,thermal,lower;args...,stride,workers=1,state,measure=check)
        @test state==saved
    end
end
end
