module LinkedModularDiagonalSigmaTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function lift(X)
    nz,ne,nk = size(X)
    Y = zeros(ComplexF64,nz,nz,ne,nk)
    for k in 1:nk, e in 1:ne, i in 1:nz
        Y[i,i,e,k] = X[i,e,k]
    end
    return Y
end

function injections(ne)
    n = [.011+.001i+.0014*e+.002k for i in 1:4,e in 1:ne,k in 1:3]
    p = [.14-.001i-.0011*e+.003k for i in 1:4,e in 1:ne,k in 1:3]
    return n,p
end

@testset "Диагональная Σᴿ на рабочей полосе и во внешних периодах" begin
    for (ne,pad) in ((1,0),(1,3),(2,0),(8,1),(9,12),(21,8),(73,4))
        n,p = injections(ne)
        saved = copy(n),copy(p)
        S = LT._modular_diagonal_sigma(n,p;pad,workers=3)
        @test S isa Array{ComplexF64,3} && size(S)==(4,ne+2pad,3)
        @test S==LT._modular_diagonal_sigma(n,p;pad)
        @test lift(S)==LT.linked_modular_sigma(lift(n),lift(p);pad,workers=2)
        @test (n,p)==saved
        interior = S[:,pad+1:pad+ne,:]
        @test -2imag.(interior)==n+p
        # В :truncated полный путь выставляет pad=0. Внутренность
        # совпадает с центральным окном :causal до округления двух БПФ.
        @test interior≈LT._modular_diagonal_sigma(n,p) rtol=2e-12
        if pad>0
            for outer in (S[:,1:pad,:],S[:,end-pad+1:end,:])
                @test all(isreal,outer) && !iszero(outer)
            end
        end
    end

    # Одна крайняя ненулевая ячейка. Проверяем оба крайних лага и
    # отсутствие утечки в другие координаты и кольца без полной Σ.
    n = zeros(2,11,3)
    p = zero(n)
    p[2,end,3] = 2.
    S = LT._modular_diagonal_sigma(n,p;pad=3)
    @test iszero(S[1,:,:]) && iszero(S[:,:,1:2])
    s = S[2,:,3]
    @test s[14]≈-im atol=2e-12
    @test s[15]≈log(3)/π atol=2e-12
    @test s[13]≈-log(3)/π atol=2e-12
    @test s[1]≈log(12.5/13.5)/π atol=2e-12
    @test s[end]≈log(3.5/2.5)/π atol=2e-12
end

@testset "Самостоятельные допуски инжекций и граница памяти" begin
    n,p = injections(9)
    nz,ne,nk = size(n)
    pad,workers = 4,3
    # Для 9+4 ячеек нужны ровно 25 лагов, уже гладкая длина БПФ.
    slots = min(workers,nz*nk,Threads.nthreads(:default))
    limit = sizeof(ComplexF64)*(nz*(ne+2pad)*nk+25*(slots+1))
    sigma = LT._modular_diagonal_sigma
    @test sigma(n,p;pad,workers,max_bytes=limit)==sigma(n,p;pad)
    @test_throws ArgumentError sigma(n,p;pad,workers,max_bytes=limit-1)
    @test_throws ArgumentError LT.linked_modular_sigma(lift(n),lift(p);pad,workers,max_bytes=limit)
    @test_throws ArgumentError sigma(n,p;pad=-1)
    @test_throws ArgumentError sigma(n,p;pad=typemax(Int))
    @test_throws ArgumentError sigma(n,p;workers=0)
    @test_throws ArgumentError sigma(n,p;max_bytes=0)
    @test_throws ArgumentError sigma(complex.(n),p)
    @test_throws DimensionMismatch sigma(n,p[:,:,1])
    @test_throws DimensionMismatch sigma(n[:,1:end-1,:],p)
    @test_throws DimensionMismatch sigma(n[:,1:0,:],p[:,1:0,:])

    # Малый блок рядом с большим. Отрицательность нельзя скрыть
    # глобальным масштабом, противоположной линией или суммой n+p.
    x = copy(n)
    x[:,2,1] .= 1.e-7
    x[1,2,1] = -5.e-18
    @test lift(sigma(x,p))==LT.linked_modular_sigma(lift(x),lift(p))
    for value in (-2.e-17,NaN,Inf)
        x[1,2,1] = value
        @test_throws ArgumentError sigma(x,p)
        @test_throws ArgumentError sigma(p,x)
    end
end
end
