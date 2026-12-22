module LinkedFrozenMuTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT
@testset "Один μ без перенормировки" begin
    E=[-3.,-1.,1.,3.]
    A=[.16 .32 .12 .04; .04 .48 .68 .16]
    out=LT._field_frozen_mu(A,E,.9)
    @test out.mu≈0 atol=1e-12
    @test out.profile≈A*(1 ./ (1 .+exp.(E./.9))) atol=1e-12
    @test LT._field_frozen_mu(A,E.+.25,.9).mu≈.25 atol=1e-12
    @test LT._field_frozen_mu(.95A,E,.9).mu>0
    @test_throws ArgumentError LT._field_frozen_mu(-A,E,.9)
    @test_throws ArgumentError LT._field_frozen_mu(.3A,E,.9)
    @test_throws ArgumentError LT._field_frozen_mu(A,E,0.)
end
end
