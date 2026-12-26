module LinkedFieldBandReferenceTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

const block = (;frame=reshape([.8,.6],2,1),x=[.21,.69],links=[-.19],hop=-.14,
    diagonal=reshape([.1,.45],2,1),periods=3,left=.03,right=-.07)
const potential = [-.02,.08]

@testset "Полюса центрального периода и две внешние полосы" begin
    c,U = block,potential
    for v in (-.08,0.,.08)
        p = LT._field_band_poles(c,1,U,v)
        # Все три блока собираются явно. При v>0 правый ниже.
        l,r = .08+.29v,.53-.19v
        h = SymTridiagonal([l+v+.03,r+v,l,r,l-v,r-v-.07],[-.19,-.14,-.19,-.14,-.19])
        missing = Matrix(h)
        missing[end,end] += .07
        a = [0.,0.,.8,.6,0.,0.]
        for z in (.17+.02im,-.02+.3im,.6+1.0im)
            g = dot(a,(z*I-Matrix(h))\a)
            @test LT._field_band_project(p,1 ./ (z.-p.levels))[1] ≈ g atol=2.e-13
            @test abs(g-dot(a,(z*I-missing)\a))>1.e-7
        end
        low,high,eta = -.25,.35,.035
        m = LT._field_band_integrals(p,low,high,eta)
        @test m.inner+m.left+m.right ≈ I atol=1.e-13
        @test all(x->0<x[1]<1,values(m))
        coarse = LT._field_band_midpoint(p,low,high,eta,8)
        fine = LT._field_band_midpoint(p,low,high,eta,256)
        @test norm(coarse-m.inner)>1.e-4
        @test norm(fine-m.inner)<1.e-5
        @test norm(m.inner-I)>1.e-3
        allp = LT._field_band_integrals(p,-2.,2.,0.)
        @test allp.inner ≈ I atol=1.e-13
        @test iszero(allp.left) && iszero(allp.right)
        cut = LT._field_band_integrals(p,first(p.levels),last(p.levels),0.)
        @test cut.left[1] ≈ p.amplitudes[1,1]^2/2
        @test cut.right[1] ≈ p.amplitudes[1,end]^2/2
        @test !isapprox(cut.inner,allp.inner;atol=1.e-10)
        @test_throws ArgumentError LT._field_band_integrals(p,high,low,eta)
        @test_throws ArgumentError LT._field_band_midpoint(p,low,high,0.,10)
    end
    @test_throws ArgumentError LT._field_band_poles((;c...,periods=4),1,U,.02)
    @test_throws DimensionMismatch LT._field_band_poles(c,1,U[1:1],.02)
    @test_throws ErrorException LT._field_band_poles((;c...,frame=2c.frame),1,U,.02)
end
end
