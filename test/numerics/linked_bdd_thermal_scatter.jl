using Test, LinearAlgebra, QCLNEGF

@testset "Тепловая ширина на вещественном треугольнике" begin
    L=QCLNEGF.LinkedTransport
    n,nk,r,nz=133,2,2,3
    kT,mu=.12,.15
    sub=(;length=n,pad=4,step=.03125,first=-52,phase=.5,y=.7,tau=.3,cut=-.2)
    op=(;wk=[.1,.4],frame=[1. 0.;0. .6;0. .8],shifts=[0.,.03125,.0625,.125],
         probes=[.3 .4;-.25 .6],interfaces=[.5 .6;.6 1.],alloy=[.12,.4,.7],
         covariance=[(1.0+(i==j))/(b*g) for i in 1:nz,j in 1:nz,g in 1:5,b in 1:3])
    ws=L._field_split_weights(sub,mu,kT,0)
    A=zeros(r,r,n+2sub.pad,nk)
    for k=1:nk,e in ws.centre
        x=[cos(.17*e+k) .3; .2 sin(.09*e-k)]
        A[:,:,e,k].=x*x'+.1I
    end
    Z=complex.(A)
    normal=L._field_scatter_plan(op,sub,ws.lower,mu,kT;tile=64)
    fast=L._bdd_real_plan(op,sub,ws.lower,mu,kT;tile=64)
    @test sizeof(fast.work)*4==sizeof(normal.work)+sizeof(normal.odd)
    @test isnothing(fast.odd)
    @test_throws ArgumentError L._bdd_real_plan((;op...,frame=op.frame.+.1im),sub,ws.lower,mu,kT)
    @test_throws ArgumentError L._bdd_real_plan(op,sub,ws.lower,mu,kT;tile=0)
    X=zeros(ComplexF64,r,r,n,nk)
    @test_throws ArgumentError L._bdd_thermal_scatter!(X,fast,op,A,(;ws...,stride=1),1)
    @test_throws ArgumentError L._bdd_thermal_scatter!(X,fast,op,Z,ws,1)
    @test_throws DimensionMismatch L._bdd_thermal_scatter!(X,fast,op,A[:,:,2:end,:],ws,1)
    for (phase,dmu,workers) in ((.5,0.,1),(.025,.01,2),(.875,-.17,2))
        w=L._field_split_weights((;sub...,phase),mu+dmu,kT,0)
        L._bdd_thermal_scatter!(X,fast,op,A,w,workers)
        lo=(;kinetics=map(f->(;green=Z.*reshape(f,1,1,:,1)),(w.f,w.fb)))
        fast_inj=L._bdd_thermal_inject(op,w,sub,mu+dmu,kT,lo,workers)
        both=L._field_energy_inject(op,w,sub,mu+dmu,kT,lo,workers)
        @test fast_inj.n≈both.n rtol=1.e-12
        @test fast_inj.p≈both.p rtol=1.e-12
        @test X≈both.n+both.p rtol=1.e-12
        x,y=map(c->copy(c.green),lo.kinetics)
        x[1,1,1,1]+=.001
        @test_throws ArgumentError L._bdd_thermal_spectrum(x,y,w)
        x,y=map(c->copy(c.green),lo.kinetics)
        j=first(w.centre)
        x[1,2,j,1]+=.01im*w.f[j]
        y[1,2,j,1]+=.01im*w.fb[j]
        @test_throws ArgumentError L._bdd_thermal_spectrum(x,y,w)
        @test minimum(L._field_positivity((X,),workers))>=-1e-10
        for (rate,f) in ((:n,w.f),(:p,w.fb))
            d=L._field_scatter(normal,op,Z.*reshape(f,1,1,:,1),nothing,rate,workers)
            @test X.*reshape(f[w.centre],1,1,:,1)≈d rtol=1e-12
        end
    end
end
