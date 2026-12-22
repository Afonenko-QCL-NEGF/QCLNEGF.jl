module LinkedAreaLinesTests
import QCLNEGF.LinkedTransport as LT
const workers=min(2,Threads.nthreads(:default))
using Test, LinearAlgebra, Random
# Прямая проверка всего сплайна отрезок за отрезком.
# Убираем константу в двух соседних интервалах до взятия PV.
function direct_lattice(X,g,H)
    (;q,phase,dt)=g
    (;D,F)=LT._area_derivatives(X,g)
    n=size(X,3)
    v=LT.gauss_rule(72)
    x,w=(v.nodes .+ 1)/2,v.weights/2
    R,Y=zero(X),zero(X)
    knot(i)=phase[mod1(i,q)]+fld(i-1,q)
    z=zero(X[:,:,1])
    val(M,i)=1<=i<=n ? M[:,:,i] : z
    for i=0:n
        l=knot(i+1)-knot(i)
        a,b=val(X,i),val(X,i+1)
        d,e=val(D,i),val(D,i+1)
        left=a+2l*d/5+l^2*val(F,i)/20
        right=b-2l*e/5+l^2*val(F,i+1)/20
        C=(a,a+l*d/5,left,right,b-l*e/5,b)
        for t in eachindex(x)
            u=x[t]
            P=sum(binomial(5,j)*u^j*(1-u)^(5-j)*C[j+1] for j=0:5)
            for j=1:n
                vj=knot(j)-knot(i)-l*u
                f=w[t]*l/(2π)
                @views R[:,:,j] .+= (f/vj).*(P.-(j==i ? a : j==i+1 ? b : z))
                @views Y[:,:,j] .+= (f/complex(vj,H)).*P
            end
        end
    end
    for j in 1:n
        c=log((knot(j)-knot(j-1))/(knot(j+1)-knot(j)))/(2π)
        @views R[:,:,j] .+= c.*X[:,:,j]
    end
    return R,Y
end

function verify_lattice(order,stencil=5;rule=:gauss)
    nodes=order==1 ? [(;phase=0.,weight=1.)] :
        rule===:midpoint ? LT.linked_bdd_causal_nodes(order;area_rule=rule) : LT._area_rule(order)
    g=LT._area_lattice(nodes,stencil)
    r,n=4,7
    H=11.5
    gen=MersenneTwister(927)
    W=zeros(ComplexF64,r,r,n*g.q)
    for i in axes(W,3)
        B=randn(gen,ComplexF64,r,r+1)
        W[:,:,i].=Matrix(Hermitian(B*B'+I))
    end
    fft=LT._area_lattice_fft(g,n;block=3)
    K=LT._area_lattice_kernel(g,n,H)
    res=LT._area_lattice_lines(W,g,K,fft,workers)
    R,U,factors=res.R,res.H,res.factors
    A,B=direct_lattice(W,g,H)
    @test norm(R-A,Inf)<1e-10
    @test norm(U-B,Inf)<1e-10
    if rule===:midpoint
        single=LT._area_lattice([(;phase=0.,weight=1.)],stencil)
        kernel=LT._area_lattice_kernel(single,n*g.q,H*g.q)
        plan=LT._area_lattice_fft(single,n*g.q;block=3)
        alt=LT._area_lattice_lines(W,single,kernel,plan,workers)
        @test norm(alt.R-A,Inf)<1e-10
        @test norm(alt.H-B,Inf)<1e-10
        @test alt.factors==factors
    end
    if order==1
        Y=reshape(W,r,r,n,1)
        X=LT._smooth_causal(.5Y,.5Y,H,workers)
        @test norm(reshape(X.r,r,r,n)-R,Inf)<1.e-11
        @test norm(reshape(X.h,r,r,n)-U,Inf)<1.e-11
        @test X.weight[:,1]==factors
        for δ in (-.25,.25)
            shift=LT._area_shift_kernel(n,H,δ)
            shifted=LT._area_lattice_lines(W,g,shift,fft,workers)
            a,b,_=LT._area_sigma((;n=.5Y,p=.5Y),H,δ,workers)
            @test norm(shifted.R-a[:,:,:,1],Inf)<1.e-10
            @test norm(shifted.H-b[:,:,:,1],Inf)<1.e-10
        end
    end
    (;D,F)=LT._area_derivatives(W,g)
    for k=1:size(W,3)
        @test ishermitian(R[:,:,k])
        @test eigmin(Hermitian(im*(U[:,:,k]-U[:,:,k]')))>-1e-11
        for d in (-g.dt[mod1(k-1,g.q)],g.dt[mod1(k,g.q)])
            @test eigmin(Hermitian(W[:,:,k]+d*D[:,:,k]/5))>=-1.e-10
            @test eigmin(Hermitian(W[:,:,k]+2d*D[:,:,k]/5+d*d*F[:,:,k]/20))>=-1.e-10
        end
    end
end
@testset "Общая мера и обе дисперсии на всех участках" begin
    for order in (1,3,6,8)
        verify_lattice(order)
    end
    verify_lattice(4,7)
    verify_lattice(6,5;rule=:midpoint)
    verify_lattice(12,7;rule=:midpoint)
end
end
