module LinkedSpatialTransferTests

using LinearAlgebra, Test
import QCLNEGF.LinkedTransport as LT

function spatial_problem(q,period_mode;voltage=0.1,weights=[0.15,0.35])
    energy = [-1.0,-0.25,0.5,1.0]
    transfer = LT.linked_energy_transfers(energy,0.3)
    nz,r = size(q)
    nk = length(weights)
    modes = zeros(ComplexF64,3nz,3)
    for j in 1:3
        modes[(j-1)*nz+1:j*nz,j] = period_mode
    end
    h = repeat(reshape(ComplexF64.(Matrix(Diagonal([-0.1,0.13,0.3]))),3,3,1),1,1,nk)
    covariance = zeros(nz,nz,nk,nk)
    kernels = LT.LocalCollisionKernels(q,weights,fill(0.05,nz),zeros(nz),
        zeros(1,nz),zeros(nk,nk),complex.(covariance),covariance,
        transfer.plus,transfer.minus,0.1)
    return LT.LinkedProblem(energy,transfer.weights,weights,modes,1,[-1,0,1],voltage,1,
        h,ones(nz+1,nk),zeros(ComplexF64,r,r,nk,length(LT.COLLISION_CHANNELS)),kernels;
        spin_degeneracy=2,current_scale=1,density_scale=1,target_dimless=0.02)
end

@testset "Linked spatial transfer on nested physical cells" begin
    old_faces = [0.,1.,3.]
    target_faces = [0.,0.25,1.,2.4,3.]
    interface = [1.]
    # Independently specify the old unit envelopes embedded on unequal cells.
    u = ComplexF64[sqrt(0.25),sqrt(0.75),0,0]
    v = ComplexF64[0,0,sqrt(0.7),sqrt(0.3)]
    w = ComplexF64[sqrt(0.75),-sqrt(0.25),0,0]
    x = ComplexF64[0,0,sqrt(0.3),-sqrt(0.7)]
    old = spatial_problem(Matrix{ComplexF64}(I,2,2),ComplexF64[1,0])
    target = spatial_problem(hcat((u+v)/sqrt(2),im*(u-v)/sqrt(2),w),u)
    source = zeros(4,2,old.ne,old.nk,length(LT.COLLISION_CHANNELS))
    for c in 1:2, e in 1:old.ne, k in 1:old.nk, channel in 1:length(LT.COLLISION_CHANNELS)
        amplitude = 0.007*(e+k+channel)
        source[:,c,e,k,channel] = amplitude .* [0.5+c,2.0-c/2,0.2,-0.35]
    end

    tolerance = 5e-13 # Small-matrix BLAS roundoff, not a mesh-acceptance threshold.
    result = LT.transfer_linked_spatial_source(old,target,source,old_faces,target_faces;
        interfaces_nm=interface,loss_tolerance=tolerance)
    @test size(result.seed) == (9,2,old.ne,old.nk,length(LT.COLLISION_CHANNELS))
    @test result.subspace_loss <= tolerance
    @test result.mode_subspace_loss <= tolerance
    @test result.max_weighted_trace_loss <= tolerance
    empty_source = LT.transfer_linked_spatial_source(old,target,zero(source),old_faces,target_faces;
        interfaces_nm=interface,loss_tolerance=tolerance)
    @test iszero(empty_source.seed)
    @test iszero(empty_source.weighted_trace_loss)
    # Exact gauge action in the two source directions, zero along w.
    gauge = ComplexF64[1 1; -im im; 0 0]/sqrt(2)
    output = zeros(ComplexF64,3,3)
    for c in 1:2, e in 1:old.ne, k in 1:old.nk, channel in 1:length(LT.COLLISION_CHANNELS)
        a,b,re,imaginary = source[:,c,e,k,channel]
        exact = gauge * ComplexF64[a re+im*imaginary; re-im*imaginary b] * gauge'
        LT.unpack_hermitian!(output,result.seed[:,c,e,k,channel])
        @test output ≈ exact atol=5e-16 rtol=5e-15
        @test eigmin(Hermitian(output)) >= -5e-16
    end

    # Projecting one known envelope outside Q loses a nonzero trace while
    # leaving the mode span and physical mesh fixed.
    loss_fraction = 0.01
    lossy = spatial_problem(hcat(u,sqrt(1-loss_fraction)*v+sqrt(loss_fraction)*w,x),u)
    result_lossy = LT.transfer_linked_spatial_source(old,lossy,source,old_faces,target_faces;
        interfaces_nm=interface,loss_tolerance=0.02)
    @test result_lossy.subspace_loss ≈ loss_fraction rtol=1e-13
    expected_trace_loss = [loss_fraction*(2-c/2)/(2.5+c/2)
        for c in 1:2, _ in 1:length(LT.COLLISION_CHANNELS)]
    @test result_lossy.weighted_trace_loss ≈ expected_trace_loss atol=5e-16 rtol=5e-13

    # A prior k transfer can round the same ring areas differently. Use the
    # actual target quadrature in the trace, independently of the accepted
    # roundoff compatibility of the ring measures.
    reweighted = spatial_problem(hcat(u,v,w),u;weights=old.wk.*(1+8e-13))
    roundoff = LT.transfer_linked_spatial_source(old,reweighted,source,old_faces,target_faces;
        interfaces_nm=interface,loss_tolerance=1e-11)
    @test roundoff.weighted_trace_loss ≈ fill(-8e-13,2,length(LT.COLLISION_CHANNELS)) atol=2e-15
    altered = spatial_problem(hcat(u,v,w),u;weights=old.wk.*[1-1e-6,1+1e-6])
    @test_throws ArgumentError LT.transfer_linked_spatial_source(old,altered,source,old_faces,target_faces;
        interfaces_nm=interface,loss_tolerance=1e-4)
    @test_throws ArgumentError LT.transfer_linked_spatial_source(old,lossy,source,old_faces,target_faces;
        interfaces_nm=interface,loss_tolerance=loss_fraction/2)

    wrong_mode = spatial_problem(hcat(u,v,w),v)
    @test_throws ArgumentError LT.transfer_linked_spatial_source(old,wrong_mode,source,old_faces,target_faces;
        interfaces_nm=interface,loss_tolerance=tolerance)
    @test_throws ArgumentError LT.transfer_linked_spatial_source(old,target,source,old_faces,
        [0.,0.25,1.1,2.4,3.];interfaces_nm=interface,loss_tolerance=tolerance)
    @test_throws ArgumentError LT.transfer_linked_spatial_source(old,target,source,old_faces,
        [0.,0.25,1.,2.4,3.1];interfaces_nm=interface,loss_tolerance=tolerance)
    @test_throws ArgumentError LT.transfer_linked_spatial_source(old,target,source,old_faces,target_faces;
        interfaces_nm=[0.5],loss_tolerance=tolerance)
    invalid = copy(source)
    invalid[1,1,1,1,1] *= -1
    @test_throws ArgumentError LT.transfer_linked_spatial_source(old,target,invalid,old_faces,target_faces;
        interfaces_nm=interface,loss_tolerance=tolerance)

    fresh = LT.advance_linked(target,result.seed;mixing=0.25,workers=1)
    @test size(fresh.next) == size(result.seed)
    @test length(fresh.result.summary["projected_fresh"]["raw_profile_A_cm2"]) == target.nz+1
end
end
