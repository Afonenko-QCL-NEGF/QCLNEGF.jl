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

@testset "Положительное уточнение энергии и фактические инжекции нуля" begin
    base = (;length=5,step=.1,first=-3,pad=1,phase=.5,y=.7,cut=-.15,tau=.2)
    ctx = (;p=(;r=2,nk=1,nz=2),el=(;grids=(;wˣ=[.7,.3],)))
    U = [.03,-.07]
    mu,kT = .035,.21
    lower = zeros(ComplexF64,2,2,5,1)
    A = ComplexF64[3 1+im;1-im 4]
    for j in 1:5
        lower[:,:,j,1] .= (-.5im*j)*A
    end
    seed = (;lower,h=copy(lower),U,mu)
    for m in (1,2,4)
        rule,X = LT._bdd_causal_input(ctx,kT,base,seed,m,1,nothing)
        w = LT._field_split_weights(rule,mu,kT,0)
        @test rule.step*rule.pad==base.step*base.pad
        @test rule.step*rule.y==base.step*base.y
        @test sum(w.step for _ in w.centre)≈base.length*base.step
        @test LT._field_energy_defect(X.n,X.p,w).kms<1e-14
        for (j,e) in enumerate(w.centre)
            x = real(w.lower[e])/base.step-base.first-base.phase+1
            hat(i) = i*max(0.,1-abs(x-i))
            width = sum(hat,1:5)*A
            upper = sum(i*LT._field_hat_cauchy(complex(x-i,base.y)) for i in 1:5)*A
            @test X.n[:,:,j,1]≈w.f[e]*width
            @test X.p[:,:,j,1]≈w.fb[e]*width
            @test X.h[:,:,j,1]≈upper
        end
        raw = (;X.n,X.p,X.U,mu)
        again,R = LT._bdd_causal_input(ctx,kT,base,seed,m,1,raw)
        same,S = LT._bdd_causal_input(ctx,kT,base,seed,m,1,raw;interpolation=:hermite5)
        @test same==rule && S.n===raw.n && S.p===raw.p && S.U===raw.U
        @test norm(S.h-R.h)>1e-6 && norm(S.r-R.r)>1e-6
        @test all(isfinite,S.h) && all(isfinite,S.r)
        @test_throws ArgumentError LT._bdd_causal_input(ctx,kT,base,seed,m,1,raw;interpolation=:unknown)
        @test again==rule && R.U===raw.U && R.n===raw.n && R.p===raw.p && R.mu==mu
        @test_throws ArgumentError LT._bdd_causal_input(ctx,kT,base,seed,m,1,(;raw...,U=U.+1))
        @test_throws ArgumentError LT._bdd_causal_input(ctx,kT,base,seed,m,1,(;raw...,mu=Inf))
        @test_throws ArgumentError LT._bdd_causal_input(ctx,kT,base,seed,m,1,(;raw...,p=-raw.p))
        @test_throws ArgumentError LT._bdd_causal_input(ctx,kT,base,seed,m,1,(;raw...,n=raw.n[:,:,2:end,:]))
    end
end
using Test, LinearAlgebra, Random
function verify_basis()
    gen=MersenneTwister(521)
    for (n,y) in ((7,.35),(16,5.75),(31,23.))
        W=zeros(ComplexF64,4,4,n,2)
        for k=1:2,j=1:n
            X=randn(gen,ComplexF64,4,k==1 ? 5 : 1)
            W[:,:,j,k] .= X*X'+I*(k==1 ? 1. : 1e-14)
            W[:,:,j,k] .= Matrix(Hermitian(W[:,:,j,k]))
        end
        lines=LT._smooth_causal(.5W,.5W,y,min(2,Threads.nthreads(:default)))
        K=LT._smooth_kernels(n,y;order=64)
        @test maximum(abs,K-LT._smooth_kernels(n,y;order=24))<1e-12
        for k=1:2
            D,F=ntuple(i->zeros(ComplexF64,4,4,n),2)
            A=view(W,:,:,:,k)
            λ=zeros(n)
            LT._smooth_width!(D,F,A,λ)
            @test lines.weight[:,k]==λ
            for j=1:n
                B=copy(A[:,:,j])
                for s in (-1,1)
                    @test eigmin(Hermitian(B+s*D[:,:,j]/5))>=-1e-12
                    @test eigmin(Hermitian(B+2s*D[:,:,j]/5+F[:,:,j]/20))>=-1e-12
                end
                for (u,Y) in enumerate((lines.r,lines.h))
                    S=zeros(ComplexF64,4,4)
                    for i=1:n,l=1:3
                        S .+= (A,D,F)[l][:,:,i]*K[mod1(j-i+1,2n),l,u]
                    end
                    @test norm(S-Y[:,:,j,k])<1e-11
                end
                h=lines.h[:,:,j,k]
                @test eigmin(Hermitian(im*(h-h')))>-1e-10
            end
        end
    end
end
@testset "Положительность, PV и верхняя линия" begin
    verify_basis()
end
@testset "Малый скачок на фоне конечной дисперсии" begin
    w=(;centre=1:1,f=[.3],fb=[.7])
    r=reshape(ComplexF64[.01 .01im;-.01im .01],2,2,1,1)
    G=reshape(ComplexF64[1 .6;.6 1].*1.e-34,2,2,1,1)
    sigma=r-.5im*G
    x=LT._field_initial(sigma,sigma,[0.,0.],w)
    @test norm(x.n+x.p-G)/norm(G)>.1
    n,p=similar(G),similar(G)
    LT._bdd_occupy!(n,p,G,w)
    @test norm(n+p-G)/norm(G)<1.e-14
    @test minimum(LT._field_positivity((n,p),1))>.2
end
end
