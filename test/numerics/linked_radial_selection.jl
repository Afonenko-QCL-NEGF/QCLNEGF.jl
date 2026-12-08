module LinkedRadialSelectionTests

using LinearAlgebra, Test
import QCLNEGF.LinkedTransport as LT

function radial_fixture(nodes, orbital)
    e = [-2.,-1.,0.,1.,2.]
    transfers = LT.linked_energy_transfers(e,0.35)
    edges = [0.;(nodes[1:end-1]+nodes[2:end])/2;last(nodes)]
    w = diff(edges.^2)/(4π)
    nk = length(nodes)
    q = reshape(ComplexF64[1,0],2,1)
    modes = zeros(ComplexF64,6,3)
    for i in 1:3
        modes[2i-1,i] = 1
    end
    h = zeros(ComplexF64,3,3,nk)
    covariance = zeros(2,2,nk,nk)
    for (i,k) in enumerate(nodes)
        h[:,:,i] = Matrix(Diagonal([-0.2,orbital(k),0.3]))
        for (j,k′) in enumerate(nodes)
            covariance[:,:,i,j] .= (1+k^2+k′^2)/10
        end
    end
    kernels = LT.LocalCollisionKernels(q,w,[0.05,0.],zeros(2),zeros(1,2),
        zeros(nk,nk),complex.(covariance),covariance,transfers.plus,transfers.minus,0.)
    p = LT.LinkedProblem(e,transfers.weights,w,modes,1,[-1,0,1],0.11,1,
        h,ones(3,nk),zeros(ComplexF64,1,1,nk,5),kernels;
        spin_degeneracy=2,current_scale=1,density_scale=1,target_dimless=0.05)
    seed = zeros(1,2,length(e),nk,5)
    seed[1,1,:,:,1] .= 0.1
    seed[1,2,:,:,1] .= 0.2
    return p,seed
end

# Independent scalar Dyson oracle. The Hilbert integral of the plateau
# with two linear ramps follows by integrating by parts; the derivative is
# +1 on [-3,-2] and -1 on [2,3]. The local coordinate frame sees only the
# central mode in this decoupled fixture.
function scalar_kinetic(e,h,kinetic)
    primitive(x) = iszero(x) ? 0. : x*(log(abs(x))-1)
    integral = primitive(-2-e)-primitive(-3-e)-primitive(3-e)+primitive(2-e)
    shift = 0.3*integral/(2π)
    return kinetic/((e-h-shift)^2+(0.3/2)^2)
end

@testset "Linked projection can use two ring workers from a worker task" begin
    if Threads.nthreads(:default) >= 2
        p, seed = radial_fixture([0.,0.5,1.], k->0.02+k/10)
        faces_nm = [0.,1.,3.]
        reference = LT.linked_spatial_probe(p,seed,faces_nm;workers=1)
        results = Vector{typeof(reference)}(undef,2)
        Threads.@threads :static for i in 1:2
            results[i] = LT.linked_spatial_probe(p,seed,faces_nm;workers=2)
        end
        @test all(==(reference),results)
    end
end

@testset "Local k selection compares both kinetic fields on common energy samples" begin
    old_nodes = [0.,0.5,1.]
    candidates = [0.,0.25,0.5,0.75,1.]
    orbital(k) = k==0.25 ? 0.65 : 0.02
    old,seed = radial_fixture(old_nodes,orbital)
    target,_ = radial_fixture(candidates,orbital)
    controls = LT.LinkedRadialRefinement(relative_tolerance=0.1,absolute_tolerance=0.0001,max_nodes=4)
    selected = LT.select_linked_radial(old,target,seed,old_nodes,candidates,controls)
    @test selected.nodes == [0.,0.25,0.5,1.]
    @test selected.diagnostics.probe_nodes == [0.25,0.75]
    @test selected.diagnostics.energy_samples == 9
    @test selected.diagnostics.selected_nodes == [0.25]
    @test selected.diagnostics.violating_probes == 1
    @test !selected.diagnostics.node_limit_reached
    @test selected.diagnostics.lesser_scores[2] < 1e-10
    @test selected.diagnostics.greater_scores[2] < 1e-10

    energies = collect(-2.:0.5:2.)
    weights = [0.25;fill(0.5,7);0.25] .* (0.5^2/(4π))
    for (kinetic,score) in zip((0.1,0.2),
            (selected.diagnostics.lesser_scores[1],selected.diagnostics.greater_scores[1]))
        old_field = [scalar_kinetic(e,0.02,kinetic) for e in energies]
        probe_field = [scalar_kinetic(e,0.65,kinetic) for e in energies]
        expected = sqrt(sum(weights.*abs2.(probe_field-old_field))) /
            (controls.absolute_tolerance + controls.relative_tolerance*
                 sqrt(max(sum(weights.*abs2.(old_field)),sum(weights.*abs2.(probe_field)))))
        @test score ≈ expected rtol=1e-11
        @test score > 1
    end

    kept = [1,2,3,5]
    @test selected.problem.h == target.h[:,:,kept]
    @test selected.problem.v.lo_covariance == target.v.lo_covariance[:,:,kept,kept]
    @test dot(selected.problem.wk,selected.seed[1,1,1,:,1]) ≈ dot(old.wk,seed[1,1,1,:,1])
    @test LT.restrict_linked_radial(target,candidates,selected.nodes).weights == selected.problem.weights
    @test_throws ArgumentError LT.restrict_linked_radial(target,candidates,[0.,0.32,1.])
    @test_throws ArgumentError LT.restrict_linked_radial(target,candidates,[0.,0.25,0.5])

    cap = LT.LinkedRadialRefinement(relative_tolerance=0.1,absolute_tolerance=0.0001,max_nodes=3)
    limited = LT.select_linked_radial(old,target,seed,old_nodes,candidates,cap)
    @test limited.problem === old
    @test limited.seed === seed
    @test limited.diagnostics.node_limit_reached
    @test isempty(limited.diagnostics.selected_nodes)
    @test_throws ArgumentError LT.select_linked_radial(old,target,seed,old_nodes,candidates,
        LT.LinkedRadialRefinement(relative_tolerance=0.1,absolute_tolerance=0.0001,max_nodes=2))
end

end
