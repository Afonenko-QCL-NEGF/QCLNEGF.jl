module LinkedCausalLinesTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT
@testset "Одна ширина на двух контурах" begin
    # Несимметричная комплексная эрмитова матрица и неравные веса.
    n=zeros(ComplexF64,2,2,5,2)
    p=similar(n)
    for k=1:2, e=1:5
        a=[1.,k+im*e]
        b=[e-2im,k]
        n[:,:,e,k]=a*a'
        p[:,:,e,k]=b*b'
    end
    y=.71
    s=LT.linked_causal_lines(n,p,y)
    @test s.n===n && s.p===p
    @test s==LT.linked_causal_lines(n,p,y;workers=2)
    g=LT.gauss_rule(32)
    width=n+p
    for k=1:2, j=1:5
        # Независимая квадратура по сегментам. На действительной оси
        # вычитается значение при x=j, его PV берётся аналитически.
        ref=zero(width[:,:,1,k])
        pv=width[:,:,j,k].*(log(j/(6-j))/(2π))
        for i=0:5
            l=i==0 ? zero(ref) : width[:,:,i,k]
            u=i==5 ? zero(ref) : width[:,:,i+1,k]
            for (x,w) in zip(g.nodes,g.weights)
                t=(1+x)/2
                m=(1-t)*l+t*u
                ref .+= w.*m./(4π*(j-i-t+im*y))
                pv .+= w.*(m.-width[:,:,j,k])./(4π*(j-i-t))
            end
        end
        @test s.h[:,:,j,k] ≈ ref atol=1e-12
        @test s.r[:,:,j,k] ≈ pv atol=1e-12
        @test ishermitian(s.r[:,:,j,k])
        H=s.h[:,:,j,k]
        @test eigmin(Hermitian(im*(H-H')))>0
        @test norm(s.h[:,:,j,k]-ref')>1
    end
    @test_throws ArgumentError LT.linked_causal_lines(n,p,0.)
    @test_throws ArgumentError LT.linked_causal_lines(-n,p,y)
    @test_throws DimensionMismatch LT.linked_causal_lines(n,p[:,:,:,1:1],y)
    @test_throws DimensionMismatch LT.linked_causal_lines(n[:,:,:,1],p,y)
    @test_throws ArgumentError LT.linked_causal_lines(n,p,true)
    n[1,2,1,1]+=1.
    @test_throws ArgumentError LT.linked_causal_lines(n,p,y)
end
end
