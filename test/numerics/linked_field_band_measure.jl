module LinkedFieldBandMeasureTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

const chain = (;frame=[1. 0.;0. .8;0. .6],x=[.21,.56,.69],links=[-.19,-.12],hop=-.14,
    diagonal=reshape([.1,.45,.32],3,1),periods=3,left=.03,right=-.07)
const potential = [-.02,.08,.01]

@testset "Причинная опора на кусочно-постоянной ширине" begin
    c,U = chain,potential
    W = [.24 .05im;-.05im .11].*reshape([1.,2.,.25,.1],1,1,4)
    for s in (-1,0,1)
        a = LT._field_band_model(c,1,U,.13,s,-.08,W)
        w = LT._field_band_workspace(a)
        u = [j-.5 for j in 1:4]
        S = LT._field_band_sigma(a,u;tile=1)
        @test S ≈ LT._field_band_sigma(a,complex.(u);tile=3) atol=1.e-14
        @test LT._field_band_sigma(a,u .+ 1.e-11im) ≈ S atol=1.e-10
        for i in 1:4
            @test im*(S[:,:,i]-S[:,:,i]') ≈ W[:,:,i] atol=2.e-15
        end
        axis = LT._field_band_axis(a,.5)
        @test axis.sigma ≈ S atol=1.e-14
        for i in 1:4
            Y = LT._field_band_sigma(a,u[i] .+ s.*(-1:1))
            G = LT._field_band_resolvent!(w,a,complex(a.lo+u[i]*a.step),Y)
            @test axis.G[:,:,i] ≈ G atol=1.e-11
        end
        @test eigmin(Hermitian(axis.inner))>0.
        @test_throws ArgumentError LT._field_band_axis(a,0.)
        f = c.frame
        H = LT._field_band_hamiltonian(c,1,U,.13s)
        for x in (-1.5+.1im,.75+.1im,2.4+.73im,4.0+.00012im)
            z = a.lo+x*a.step
            Y = LT._field_band_sigma(a,x .+ s.*(-1:1))
            B = z*I-Matrix(H)
            for i in 1:3
                p = (3i-2):3i
                @test eigmin(Hermitian(im*(Y[:,:,i]-Y[:,:,i]')))>=-1.e-13
                B[p,p] .-= f*Y[:,:,i]*f'
            end
            G = LT._field_band_resolvent!(w,a,z,Y)
            @test f'*inv(B)[4:6,4:6]*f ≈ G atol=1.e-11
            if !iszero(s)
                swapped = LT._field_band_resolvent!(w,a,z,reverse(Y;dims=3))
                @test norm(swapped-f'*inv(B)[4:6,4:6]*f)>1.e-9
            end
        end
        @test_throws ArgumentError LT._field_band_sigma(a,[1.])
        @test_throws ArgumentError LT._field_band_sigma(a,[1.0-.2im])
        @test_throws ArgumentError LT._field_band_integrate(a,1)
    end
    @test_throws ArgumentError LT._field_band_model(c,1,U,.13,1,-.08,-W)
    @test_throws ArgumentError LT._field_band_model(c,1,U,.13,1,-.08,im*W)
    @test_throws DimensionMismatch LT._field_band_model(c,1,U,.13,1,-.08,W[1:1,:,:])
end

function residue(level)
    # Действительный полюс справа. Слева отражаем энергию уровня.
    # σ(z)=2log((z+1)/(z−1))/log(3), вычет равен 1/(1−σ′).
    lo,hi = 1.,4.
    for _ in 1:56
        z = (lo+hi)/2
        if z-level<2log((z+1)/(z-1))/log(3.)
            lo = z
        else
            hi = z
        end
    end
    return 1/(1+4/((hi^2-1)*log(3.)))
end

@testset "Независимые дуга и лучи при известном внешнем весе" begin
    c = (;frame=reshape([1.,0.],2,1),x=[.25,.75],links=[0.],hop=0.,
        diagonal=reshape([0.,.25],2,1),periods=3,left=0.,right=0.)
    W = fill(complex(4π/log(3.)),1,1,4)
    @test residue(0.) ≈ 1/(1+4/(3log(3.))) atol=1.e-15
    for s in (-1,0,1)
        # Внутри центрального периода уровень смещается на v(1/2−x₁).
        level = .125s
        l,r = residue(-level),residue(level)
        model = LT._field_band_model(c,1,zeros(2),.5,s,-1.,W)
        a = LT._field_band_integrate(model,6;tile=1)
        b = LT._field_band_integrate(model,14)
        @test abs(real(b.left[1])-l)<abs(real(a.left[1])-l)
        @test b.left[1] ≈ l atol=1.e-9
        @test b.right[1] ≈ r atol=1.e-9
        @test b.inner[1] ≈ 1-l-r atol=1.e-9
        @test b.inner+b.left+b.right ≈ I atol=1.e-9
        @test iszero(s) || abs(real(b.left[1])-residue(0.))>.01
    end
end
end
