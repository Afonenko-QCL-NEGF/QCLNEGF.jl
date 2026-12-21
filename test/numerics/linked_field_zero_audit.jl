module LinkedFieldZeroAuditTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

function input(;n=8,product=false)
    pad,step=3,.031
    theta=.073
    frame = [1. 0.;0. .6;0. .8]
    op = (;frame,wk=[.07,.2],alloy=[.005,.027,.014],probes=[1. 0.;.08 .47],
        interfaces=[.4 .3;.3 .22],shifts=step.*[0,1,3],
        covariance=[(1+(i==j))*a*b/1000 for i in 1:3,j in 1:3,a in 1:4,b in 1:3])
    if product
        D = [1. .3 0.;0. .2 .5]
        op = (;op...,probes=zeros(0,2),ifr=D'*D)
    end
    grid = (;pad,step,length=n)
    z = ((1:n+2pad).-pad.-n/2).*step
    scatter = LT._field_scatter_plan(op,grid,z,.013,theta)
    f = LT._contour_fermi.((z.-.013)./theta)
    fb = LT._contour_fermi.((.013 .- z)./theta)
    centre=pad+1:pad+n
    w=(;stride=0,step,centre,f,fb)
    G=zeros(ComplexF64,2,2,n,2)
    L=zeros(ComplexF64,2,2,n+2pad,2)
    P=zero(L)
    for k=1:2,e=1:n
        width=[1.0+.01*e*k .12;.12 .7+.02k]
        G[:,:,e,k] .= .3 .- .5im .* width
        L[:,:,e+pad,k] .= f[e+pad].*width
        P[:,:,e+pad,k] .= fb[e+pad].*width
    end
    N=LT._field_scatter(scatter,op,L,nothing,:n,1)
    D=LT._field_scatter(scatter,op,P,nothing,:p,1)
    data=(;G,S=copy(G),L=L[:,:,centre,:],P=P[:,:,centre,:])
    return (;w,scatter,op,workers=1),(;data,fresh=(;n=N,p=D))
end

@testset "Нуль с локальным произведением и потеря четвёртого канала" begin
    ctx,state=input(;product=true)
    @test LT._field_zero_audit(ctx,state).passed
    wrong = (;ctx...,op=(;ctx.op...,ifr=nothing))
    @test LT._field_zero_audit(wrong,state).split_error>1e-6
end

@testset "Нуль при раздельной проверке пяти каналов" begin
    for n in (8,29)
        ctx,state=input(;n)
        check=LT._field_zero_audit(ctx,state)
        @test check.passed
        @test maximum(check.channel_kms)<1e-12
        @test minimum(check.channel_minimum_psd)>-1e-12
        @test check.split_error<1e-12
        state.fresh.n[1,1,1,1]+=.01
        @test !LT._field_zero_audit(ctx,state).passed
    end
    ctx,state=input()
    state.data.G[1,2,1,1]+=.1
    @test !LT._field_zero_audit(ctx,state).passed
    ctx,state=input()
    ctx.scatter.shifts[end]=2
    @test_throws ArgumentError LT._field_zero_audit(ctx,state)
    ctx,state=input()
    aliased=(;ctx...,scatter=(;ctx.scatter...,odd=ctx.scatter.work))
    @test_throws ArgumentError LT._field_zero_audit(aliased,state)
    @test_throws ArgumentError LT._field_zero_audit((;ctx...,w=(;ctx.w...,stride=1)),state)
    X,Y=[zeros(ComplexF64,4,2,6) for i in 1:2]
    short=(;ctx...,scatter=(;ctx.scatter...,work=X,odd=Y))
    @test_throws ArgumentError LT._field_zero_audit(short,state)
    # Две противоположные подмены сохраняют ширину и сумму.
    f,fb=.4,.6
    m=Matrix{ComplexF64}(I,2,2)
    drift=1e-6m
    wrong=[LT._zero_metrics(f*m+s*drift,fb*m-s*drift,m,f,fb) for s in (-1,1)]
    @test all(w->w[1]>1e-10 && w[5]>0,wrong)
    @test LT._zero_metrics(2*f*m,2*fb*m,2m,f,fb)[1]<1e-10
end
end
