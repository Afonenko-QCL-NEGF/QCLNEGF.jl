module LinkedRadialTransferTests

using LinearAlgebra, Test
import QCLNEGF.LinkedTransport as LT

function linked_problem(nodes; bias=0.21, weights_scale=1.)
    axis = [-2.,-1.,0.,1.,2.]
    ne,nk = length(axis),length(nodes)
    transfer = LT.linked_energy_transfers(axis,0.35)
    edges = [0.;(nodes[1:end-1]+nodes[2:end])/2;last(nodes)]
    weights = diff(edges.^2) .* weights_scale/(4π)
    q = ComplexF64[1 0; 0 1; 0 0]
    modes = zeros(ComplexF64,9,6)
    for (period,row) in enumerate(1:3:7)
        modes[row:row+1,2period-1:2period] .= q[1:2,:]
    end
    h = zeros(ComplexF64,6,6,nk)
    for (i,k) in enumerate(nodes)
        h[:,:,i] = Matrix(Diagonal([0.05,0.31,0.18,0.62,0.29,0.81] .+ 0.1k^2))
    end
    cov = repeat(reshape(Matrix{Float64}(I,3,3),3,3,1,1),1,1,nk,nk)
    kernels = LT.LocalCollisionKernels(q,weights,[0.03,0.05,0.],zeros(3),
        zeros(1,3),zeros(nk,nk),complex.(cov).*0.1,cov.*0.02,transfer.plus,transfer.minus,0.1)
    p = LT.LinkedProblem(axis,transfer.weights,weights,modes,2,[-1,0,1],bias,1,
        h,ones(4,nk),zeros(ComplexF64,2,2,nk,5),kernels;
        spin_degeneracy=2,current_scale=1,density_scale=1,target_dimless=0.02)
    seed = zeros(4,2,ne,nk,5)
    for i in 1:nk
        seed[1,1,:,i,1] .= 0.01i
        seed[2,1,:,i,1] .= 0.005i
        seed[1,2,:,i,1] .= 0.032-0.002i
        seed[2,2,:,i,1] .= 0.014+0.002i
        seed[3,1,:,i,1] .= 0.001i
    end
    return p,seed
end

@testset "Linked radial transfer across unequal annuli" begin
    original,target = [0.,1.],[0.,0.25,1.]
    old,seed = linked_problem(original)
    new,_ = linked_problem(target)
    result = LT.transfer_linked_radial_source(old,new,seed,original,target)
    @test isapprox(result[:,:,:,1,:],seed[:,:,:,1,:];rtol=1e-15)
    @test isapprox(result[:,:,:,3,:],seed[:,:,:,2,:];rtol=1e-15)
    @test result[:,:,:,2,:] ≈ 0.625seed[:,:,:,1,:] + 0.375seed[:,:,:,2,:] rtol=1e-15
    @test dropdims(sum(result.*reshape(new.wk,1,1,1,:,1);dims=4);dims=4) ≈
        dropdims(sum(seed.*reshape(old.wk,1,1,1,:,1);dims=4);dims=4) rtol=1e-14
    for j in axes(result,4), c in 1:2
        field = zeros(ComplexF64,2,2)
        LT.unpack_hermitian!(field,view(result,:,c,3,j,1))
        @test eigmin(Hermitian(field)) > 0
    end
    biased,_ = linked_problem(target;bias=0.22)
    @test_throws ArgumentError LT.transfer_linked_radial_source(old,biased,seed,original,target)
    expanded,_ = linked_problem([0.,0.25,1.2])
    @test_throws ArgumentError LT.transfer_linked_radial_source(old,expanded,seed,original,[0.,0.25,1.2])
    rescaled,_ = linked_problem(target;weights_scale=2.)
    @test_throws ArgumentError LT.transfer_linked_radial_source(old,rescaled,seed,original,target)
    advance = LT.advance_linked(new,result;mixing=0.4,workers=1)
    @test size(advance.next,4) == 3
    @test advance.result.summary["projected_input"]["raw_sheet_cm2"] > 0
    @test advance.result.summary["projected_input"]["raw_holes_cm2"] > 0
end

end
