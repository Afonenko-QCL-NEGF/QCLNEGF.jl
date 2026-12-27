module LinkedModularLAReplayTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

@testset "Маска LA из радиусов и углов перед группировкой" begin
    (;phys,s,n,g,profiles) = joint_grid()
    cutoff,nangle = 3.5u"meV",8
    la_options = (;cutoff,nangle,order=16,phase_limit=6.)
    q = LT.linked_modular_problem(phys,n,s,g,profiles,LT.linked_modular_model(:M5);
        shift=1,periods=3,workers=1,max_bytes=2^27,la_options)
    inherited = LT.linked_modular_offgrid(q,3)
    setup = LT._modular_la_group_setup(inherited,phys,la_options,1)
    trial = LT._modular_la_group_terms(inherited,setup)
    for (step,stride,t,u,expected) in
            ((q.op.step,3,trial.original,trial.original_rings,trial.original_support),
            (inherited.op.step,1,trial.fine,trial.fine_rings,trial.fine_support))
        C,A = u.covariance,t.covariance
        replay(c,a;angles=nangle) = LT.linked_modular_la_replay(phys,s,g,step,c,a;
            cutoff,nangle=angles,stride)
        record = replay(C,A)
        @test record.hv==setup.coarse.a.hv
        @test record.support==expected
        @test_throws ArgumentError replay(C,2 .* A)
        @test_throws ArgumentError replay(C[:,:,:,1:2],A)
        @test_throws ArgumentError replay(C,A;angles=0)
        @test_throws ArgumentError replay(-C,A)
        if stride==1
            r = first(record.support.rows)
            i = first(r.kinematic)
            j = findfirst(p->!iszero(C[:,1,1,p]),axes(C,4))
            @test i in r.opened_ids && !isnothing(j)
            # Добавляем запрещённую пару, компенсируя её разрешённой.
            # Групповое среднее при этом не меняется.
            D = copy(C)
            w = record.support.pairs
            D[:,1,1,i] .= (w[j].weight/(2w[i].weight)) .* C[:,1,1,j]
            D[:,1,1,j] ./= 2
            @test sum(p->w[p].weight .* D[:,1,1,p],axes(D,4))≈A[:,1,1,1]
            @test_throws ArgumentError replay(D,A)
            @test_throws ArgumentError replay(C,A;angles=1)
        end
    end
end
end
