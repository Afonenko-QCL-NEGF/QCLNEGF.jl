module LinkedGaussRadialTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Composite Gaussian radial measure" begin
    p,n,s = reference_parameters(),baseline_numerics(),ScaleSystem()
    g = build_grids(p,n,s)
    orders = [10,16,16,n.N_k-42]
    edges = [0.,1/64,1/16,1/4,1.]
    exact = LT.linked_gauss_radial(g,edges,orders)
    kmax = last(g.κ)
    @test 0 < first(exact.κ) < last(exact.κ) < kmax
    @test length(exact.κ)==n.N_k
    for m in 0:12
        @test dot(exact.wᵏ,(exact.κ./kmax).^(2m)) ≈ kmax^2/(4π*(m+1)) rtol=2e-13
    end
    @test_throws ArgumentError LT.linked_gauss_radial(exact,edges,orders)
    @test_throws ArgumentError LT.linked_gauss_radial(g,reverse(edges),orders)
    @test_throws ArgumentError LT.linked_gauss_radial(g,edges,[10,16,16,20])
end
end
