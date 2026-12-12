module LinkedAdjointTests
using Test, LinearAlgebra, SparseArrays
import QCLNEGF.LinkedTransport as LT

# Прежняя формула только для малых тестовых входов.
function old_error(w,plus,minus)
    forward = w.*plus
    return norm(forward-(w.*minus)')/max(norm(forward),floatmin(Float64))
end

function shifts(n)
    w = [1. + mod(i,3) for i in 1:n]
    plus = sparse(1:n-1,2:n,fill(0.25,n-1),n,n)
    minus = sparse(2:n,1:n-1,0.25 .* w[1:end-1] ./ w[2:end],n,n)
    return w,plus,minus
end

function memory_cost(n)
    args = shifts(n)
    LT._checked_lo_adjoint(args...)
    return @allocated LT._checked_lo_adjoint(args...)
end

@testset "Разреженный LO-перенос сохраняет взвешенную сопряжённость" begin
    w,plus,minus = shifts(7)
    @test norm(plus-minus') > 0.1
    @test LT._checked_lo_adjoint(w,plus,minus) == old_error(w,plus,minus) == 0.
    z = spzeros(7,7)
    @test LT._checked_lo_adjoint(w,z,z) == 0.
    @test_throws ArgumentError LT._checked_lo_adjoint(w,z,minus)
    for factor in (1-5e-13,1+5e-13)
        reverse = factor*minus
        old = old_error(w,plus,reverse)
        @test 0. < old < 1e-12
        @test LT._checked_lo_adjoint(w,plus,reverse) == old
    end
    for factor in (1-2e-12,1+2e-12)
        reverse = factor*minus
        @test old_error(w,plus,reverse) > 1e-12
        @test_throws ArgumentError LT._checked_lo_adjoint(w,plus,reverse)
    end
    @test_throws ArgumentError LT._checked_lo_adjoint(w,plus,copy(plus'))
    # Возрастание в восемь раз при фиксированном числе диагоналей.
    small = memory_cost(128)
    large = memory_cost(1024)
    @test 0 < large < 16small
end
end
