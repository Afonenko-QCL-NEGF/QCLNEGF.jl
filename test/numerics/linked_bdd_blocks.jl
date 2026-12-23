module LinkedBDDBlockTests
using Test, LinearAlgebra, Random
import QCLNEGF.LinkedTransport as LT

@testset "Запись по кольцам и чтение по позициям без потери когерентности" begin
    rng=MersenneTwister(48)
    shape=(4,4,11,3,4)
    A=randn(rng,ComplexF64,shape)
    A .+= conj.(permutedims(A,(2,1,3,4,5)))
    B=zeros(shape)
    C=similar(A)
    for k=1:3,j=1:4,lo=1:5:11
        ix=lo:min(lo+4,11)
        @views LT.linked_bdd_pack!(B[:,:,ix,k,j],A[:,:,ix,k,j])
    end
    @test sizeof(B)*2==sizeof(A)
    @test all(B[2,2,:,:,:].==imag.(A[1,2,:,:,:]))
    for j=1:4
        @views LT.linked_bdd_unpack!(C[:,:,:,:,j],B[:,:,:,:,j])
    end
    @test C==A
    @test_throws DimensionMismatch LT.linked_bdd_pack!(zeros(4,4,11),A)
    @test_throws DimensionMismatch LT.linked_bdd_unpack!(C,zeros(3,4,11,3,4))
    A[2,2,1,1,1]+=im*eps()
    @test_throws ArgumentError LT.linked_bdd_pack!(B,A)
    A=copy(C)
    A[4,1,end,end,end]+=im
    @test_throws ArgumentError LT.linked_bdd_pack!(B,A)
    B[1,1,end,end,end]=NaN
    @test_throws ArgumentError LT.linked_bdd_unpack!(C,B)
end
end
