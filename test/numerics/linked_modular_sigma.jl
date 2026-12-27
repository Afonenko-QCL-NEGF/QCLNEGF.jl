module LinkedModularSigmaTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Аналитический интеграл по реальным краям ячейки. Отдельны и выбор
# начала энергии, и масштаб, и путь суммирования по исходному окну.
@views function explicit_sigma(n,p,pad;origin=-.8125,step=.03125)
    nz,_,ne,nk = size(n)
    out = zeros(ComplexF64,nz,nz,ne+2pad,nk)
    for row in 1:ne+2pad, src in 1:ne
        E = origin+(row-pad-1)*step
        source = origin+(src-1)*step
        left,right = source-step/2,source+step/2
        pv = (log(abs(E-left))-log(abs(E-right)))/(2π)
        coefficient = complex(pv,left<E<right ? -.5 : 0.)
        out[:,:,row,:] .+= coefficient.*(n[:,:,src,:].+p[:,:,src,:])
    end
    return out
end

function injections(ne)
    n = zeros(ComplexF64,3,3,ne,2)
    p = similar(n)
    for k in 1:2, e in 1:ne
        x = [cis(.71*e)+k,.3im,.6sin(k+e)]
        y = [.17im*e,-.73,cis(.27*k)]
        n[:,:,e,k] .= .02I+x*x'
        p[:,:,e,k] .= .07I+y*y'
    end
    return n,p
end

@testset "Постоянные ячейки Γ, ПВ и продолжение Σᴿ" begin
    # Включены узкое окно, разные длины БПФ, полоса шире исходного окна
    # и обе крайние разности индексов, где циклическое наложение опаснее.
    tol = 2e-12
    for (ne,pad) in ((1,0),(1,3),(2,0),(8,1),(9,12),(30,17),(73,4))
        n,p = injections(ne)
        saved = copy(n),copy(p)
        S = LT.linked_modular_sigma(n,p;pad,workers=2,max_bytes=2^23)
        @test size(S)==(3,3,ne+2pad,2)
        @test (n,p)==saved
        expected = explicit_sigma(n,p,pad)
        @test S≈expected rtol=tol
        @test S≈explicit_sigma(n,p,pad;origin=.625,step=.125) rtol=tol
        # Прямой путь БДД использует таблицу интеграла Коши и BLAS.
        R = LT._bdd_cell_segment!(similar(S),n+p,-pad,0.,1)
        R[:,:,pad+1:pad+ne,:] .-= .5im.*(n.+p)
        @test S≈R rtol=tol
        interior = LT.linked_modular_sigma(n,p)
        @test S[:,:,pad+1:pad+ne,:]≈interior rtol=tol
        for k in 1:2, row in 1:ne+2pad
            A = S[:,:,row,k]
            if 1<=row-pad<=ne
                @test im*(A-A')≈n[:,:,row-pad,k]+p[:,:,row-pad,k] rtol=tol
            else
                @test ishermitian(A)
                @test !iszero(A)
            end
        end
    end

    # Одна заселённая ячейка у правого края без периодического замыкания.
    n = zeros(ComplexF64,1,1,11,1)
    n[1,1,end,1] = 2.
    p = zero(n)
    s = vec(LT.linked_modular_sigma(n,p;pad=3))
    @test s[14]≈-im atol=tol
    @test s[15]≈log(3)/π atol=tol
    @test s[13]≈-log(3)/π atol=tol
    @test s[1]≈log(12.5/13.5)/π atol=tol
    @test s[end]≈log(3.5/2.5)/π atol=tol
    @test LT._modular_sigma(-n,p;pad=3,check_positive=false)≈
        -LT.linked_modular_sigma(n,p;pad=3) rtol=tol

    @testset "Контроль входа и ресурсов" begin
        n,p = injections(9)
        @test_throws ArgumentError LT.linked_modular_sigma(n,p;pad=-1)
        @test_throws ArgumentError LT.linked_modular_sigma(n,p;pad=typemax(Int))
        @test_throws ArgumentError LT.linked_modular_sigma(n,p;workers=0)
        @test_throws ArgumentError LT.linked_modular_sigma(n,p;max_bytes=sizeof(n))
        @test_throws DimensionMismatch LT.linked_modular_sigma(n,p[:,:,:,1])
        @test_throws DimensionMismatch LT.linked_modular_sigma(n[:,1:2,:,:],p[:,1:2,:,:])
        @test_throws ArgumentError LT.linked_modular_sigma(-n,p)
        bad = copy(n)
        bad[1,2,1,1] += .2im
        @test_throws ArgumentError LT.linked_modular_sigma(bad,p)
        @test_throws ArgumentError LT._modular_sigma(bad,p;check_positive=false)
        bad[1,2,1,1] = NaN
        @test_throws ArgumentError LT.linked_modular_sigma(bad,p)
    end
end
end
