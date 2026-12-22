module LinkedBddLimiterTests
using Test, LinearAlgebra, QCLNEGF
import QCLNEGF.LinkedTransport as LT

@testset "Граница положительности матриц Безье" begin
    # Вблизи λ=1 старый выбор 1/2 меняет наклон почти вдвое.
    for x in (.996447604824379, .013, 1.02)
        before=LT._bdd_hermite_factor(t->t<x,:dyadic)
        after=LT._bdd_hermite_factor(t->t<x,:continuous)
        @test before==(x>1 ? 1. : x<1/64 ? 0. : .5)
        @test after≈(x>1 ? 1. : x*(1-1.e-10)) atol=4e-14 rtol=0
    end
    @test LT._bdd_hermite_factor(_->false,:continuous)==0.
    @test_throws ArgumentError LT._bdd_hermite_factor(_->true,:other)
    # Отражение меняет левую и правую матрицы местами.
    W=ComplexF64[1 .2im;-.2im 1]
    Z=similar(W)
    for sign in (-1,1)
        D=sign*3W
        F=zero(W)
        guarded(t)=LT._area_controls!(Z,W,D,F,1.,1.,t)
        λ=LT._bdd_hermite_factor(guarded,:continuous)
        @test λ≈(1-1.e-10)/1.2 atol=4e-14 rtol=0
        @test guarded(λ) && !guarded(λ*(1+2e-10))
    end
    nodes=[(;phase=0.,weight=1.)]
    for count in (5,7)
        g=LT._area_lattice(nodes,count)
        K=LT._area_lattice_kernel(g,17,1.3)
        fft=LT._area_lattice_fft(g,17)
        A=repeat(W,1,1,17)
        b=LT._area_lattice_lines(A,g,K,fft,1)
        c=LT._area_lattice_lines(A,g,K,fft,2;limiter=:continuous)
        @test all(isone,c.factors) && b==c
        A[:,:,8:end].*=.02
        d=LT._area_lattice_lines(A,g,K,fft,1;limiter=:continuous)
        e=LT._area_lattice_lines(A,g,K,fft,2;limiter=:continuous)
        @test any(<(1),d.factors) && d==e
        @test all(isfinite,d.R) && all(isfinite,d.H)
    end
end
end
