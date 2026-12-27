module LinkedModularInertiaTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport: linked_modular_inertia as inertia

failure(reason,zero) = (;reason,low=-1,high=-1,count=-1,zero)

@testset "Инерция эрмитова пучка и ненулевая ширина" begin
    # Полюса 1/4 и 3/4. Взятие вещественной части поэлементно
    # ошибочно поместило бы оба в центральный интервал.
    A = ComplexF64[.5 .25im; -.25im .5]
    @test inertia(A,I,.375,.625)==(;reason=:ok,low=1,high=1,count=0,zero=true)
    expected = (;reason=:ok,low=2,high=1,count=1,zero=true)
    @test inertia(A,I,.125,.375)==expected
    T = ComplexF64[1 .5im; .25 1]
    @test inertia(T'*A*T,T'*T,.125,.375)==expected
    @test inertia(Diagonal([.25,.5,1.5]),Diagonal([.5,1.,2.]),.25,.625)==
        (;reason=:ok,low=3,high=1,count=2,zero=true)

    # Ранг ширины равен единице. Даже Γ существенно меньше ε‖A‖
    # оставляет только кандидатов. Проверяем знак по всему спектру Γ.
    v = ComplexF64[1,im]
    Γ = 2.0^-60*(v*v')
    B = A + .5im*Γ
    @test inertia(B,I,.125,.375)==(;expected...,zero=false)
    @test inertia(-B',I,-.375,-.125)==(;reason=:ok,low=1,high=0,count=1,zero=false)
    @test inertia(B,I,.25,.375)==failure(:ambiguous,false)
    @test inertia(B',I,.125,.375)==failure(:noncausal,false)
    indefinite = ComplexF64[1 2im; -2im 1]
    @test inertia(A+.5im*indefinite,I,.125,.375)==failure(:noncausal,false)
end

# Прямая опора на всём пучке без дополнений Шура.
function reference(blocks,d,hop,lo,hi)
    n,p = length(d),length(blocks)
    A = zeros(ComplexF64,n*p,n*p)
    for (j,K) in enumerate(blocks)
        rows = (j-1)*n+1:j*n
        A[rows,rows] .= K
        if j<p
            A[j*n,j*n+1] = A[j*n+1,j*n] = hop
        end
    end
    D = Matrix{ComplexF64}(Diagonal(repeat(d,p)))
    roots = eigvals(Hermitian(A),Hermitian(D))
    return (;reason=:ok,low=count(>(lo),roots),high=count(>(hi),roots),
        count=count(t->lo<t<hi,roots),zero=true)
end

@testset "БДД с одним швом, смена знака и перестановка торцов" begin
    blocks = [ComplexF64[.125 .125im; -.125im .625],
        ComplexF64[1.125 .25; .25 .5],ComplexF64[-.5 .125+.125im; .125-.125im 2.]]
    d,hop,lo,hi = [.5,2.],-.125,0.,.75
    expected = reference(blocks,d,hop,lo,hi)
    @test 0<expected.count<length(d)*length(blocks)
    B = cat(blocks...;dims=3)
    original = copy(B)
    for link in (hop,-hop)
        @test inertia(blocks,d,link,lo,hi)==expected
        @test inertia(B,d,link,lo,hi)==expected
        @test inertia(reverse(B;dims=(1,2,3)),reverse(d),link,lo,hi)==expected
    end
    @test B==original
    B[1,1,end] += 2.0^-60*im
    @test inertia(B,d,hop,lo,hi)==(;expected...,zero=false)
    B[1,1,1] -= .125im
    @test inertia(B,d,hop,lo,hi)==failure(:noncausal,false)
end

@testset "Повторная проверка текущих U и Σ" begin
    A = fill(.375+0im,1,1,2)
    check() = inertia(A,[1.],-.125,.125,.4375)
    start = (;reason=:ok,low=2,high=1,count=1,zero=true)
    @test check()==start
    A .-= .5
    @test check()==(;reason=:ok,low=0,high=0,count=0,zero=true)
    A .-= -.5 - 2.0^-60*im
    @test check()==(;start...,zero=false)
end

@testset "Неопределённая граница и неположительная метрика" begin
    # Первый блок сингулярен. Вся матрица разрешима, но частичный
    # проход не даёт безопасного ответа.
    @test inertia(zeros(1,1,2),[1.],1.,0.,.5)==failure(:ambiguous,true)
    @test inertia([0. 1.; 1. 0.],I,0.,.5)==(;reason=:ok,low=1,high=1,count=0,zero=true)
    @test inertia(fill(1+64eps(Float64),1,1),I,1.,2.)==failure(:ambiguous,true)
    x = 2.0^48
    @test inertia(fill(x+1,1,1),[x],1.,2.)==failure(:ambiguous,true)
    A = [.5 .125; .125 .75]
    for D in (Diagonal([1.,0.]),fill(2.,2,2),[1. 2.; 2. 1.],[1. .25; .5 1.])
        @test inertia(A,D,0.,1.)==failure(:slope,true)
    end
    @test inertia([A],[-1.,1.],0.,0.,1.)==failure(:slope,true)
    @test inertia(fill(NaN,1,1),I,0.,1.)==failure(:nonfinite,false)
    @test_throws DimensionMismatch inertia([A],[1.],0.,0.,1.)
    @test_throws DimensionMismatch inertia(A,ones(2,1),0.,1.)
    @test_throws ArgumentError inertia(A,I,1.,0.)
    @test_throws ArgumentError inertia([A],ones(2),im,0.,1.)
end
end
