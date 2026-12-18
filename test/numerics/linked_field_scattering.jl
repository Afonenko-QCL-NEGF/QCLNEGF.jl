module LinkedFieldScatteringTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Вручную подставляем три сдвига, примесь, сплав и две интерфейсные
# пробы. Матрицы на верхней линии не обладают симметрией по транспонированию.
const grid = (;pad=3,step=.031,length=8)
const z = collect(-5:8).*grid.step
const frame = [1. 0.;0. .6;0. .8]
const op = (;frame,wk=[.07,.2],alloy=[.005,.027,.014],probes=[1. 0.;.08 .47],
    interfaces=[.4 .3;.3 .22],shifts=grid.step.*[0,1,3],
    covariance=[(1+(i==j))*a*b/1000 for i in 1:3,j in 1:3,a in 1:4,b in 1:3])
const θ = .073
const X = [cis(.71i-.45j+.92*e+.16k)/(e+1.) for i in 1:2,j in 1:2,e in 1:14,k in 1:2]
const Z = reverse(X;dims=3) .- .34im
const G = X+conj.(permutedims(X,(2,1,3,4)))
const Y = Z+conj.(permutedims(Z,(2,1,3,4)))

function reference(X,V,rate)
    out = zeros(ComplexF64,2,2,8,2)
    for i in 1:2, k in 1:2, e in 1:8
        m = e+3
        pair = i==k ? 2i-1 : 2
        B = X[:,:,m,i]
        for (a,d) in enumerate((0,1,3)), s in (-1,1)
            t = tanh(op.shifts[a]/(2θ))
            b = X[:,:,m+s*d,i]
            u = rate==0 ? .5b+s*t*V[:,:,m+s*d,i] : (.5+s*rate*t/2)*b
            W = op.covariance[:,:,a,pair].*(frame*u*frame')
            out[:,:,e,k] .+= op.wk[i].*(frame'*W*frame)
        end
        W = (op.covariance[:,:,4,pair]+Diagonal(op.alloy)).*(frame*B*frame')
        out[:,:,e,k] .+= op.wk[i].*(frame'*W*frame)
        for t in eachrow(op.probes)
            out[:,:,e,k] .+= op.wk[i]*op.interfaces[i,k]*dot(t,B,t).*(t*t')
        end
    end
    return out
end

@testset "Обе кинетики, эрмитова дисперсия и верхний контур" begin
    plan = LT._field_scatter_plan(op,grid,z,.013,θ)
    for (a,b,kind,l) in ((G,nothing,:n,1),(G,nothing,:p,-1),(G,Y,:r,0),(X,Z,:upper,0))
        v = reference(a,b,l)
        fixed = LT._field_scatter(plan,op,a,b,kind,1)
        for workers in (1,2,3)
            fresh = LT._field_scatter(plan,op,a,b,kind,workers)
            @test fresh==fixed
            @test isapprox(fresh,v;rtol=3e-13)
        end
    end
    fill!(plan.work,NaN)
    LT._contour_lift!(plan,X,3)
    for k in axes(X,4), e in axes(X,3)
        B = frame*X[:,:,e,k]*transpose(frame)
        @test plan.work[e,k,:] ≈ [(B[i,j]+B[j,i])/2 for (i,j) in plan.pairs] rtol=3e-13
    end
    @test_throws ArgumentError LT._field_scatter(plan,op,X,nothing,:upper,1)
    @test_throws ArgumentError LT._field_scatter(plan,op,G,Y,:n,1)
    @test_throws ArgumentError LT._field_scatter(plan,op,X,Z,:bad,1)
    @test_throws DimensionMismatch LT._field_scatter(plan,op,X[:,:,1:end-1,:],nothing,:n,1)
end

@testset "Парность при инжекции из-за края" begin
    plan = LT._field_scatter_plan(op,grid,z,.013,θ)
    centre = 4:11
    weights = permutedims(plan.C,(3,1,2))
    for stride in (-4,-1,0,1,4)
        depth = min(grid.pad,2abs(stride))
        keep = centre[1]-depth:centre[end]+depth
        L,P = zero(G),zero(Y)
        L[:,:,keep,:] .= G[:,:,keep,:]
        P[:,:,keep,:] .= Y[:,:,keep,:]
        ctx = (;p=(;nk=2,r=2),chain=(;periods=5),w=(;centre,stride),scatter=plan,
            disp=LT._field_dispersion_plan(length(z),.75),workers=2)
        dn,dp = LT._field_outer_rates(ctx,L,P,weights)
        @test LT._field_outer_rates((;ctx...,workers=3),L,P,weights)==(dn,dp)
        full = (;n=reference(L,nothing,1),p=reference(P,nothing,-1),r=zero(dn),h=zero(dp))
        for i in setdiff(1:length(z),centre)
            L[:,:,i,:] .= P[:,:,i,:] .= 0
        end
        δ = LT._field_outer_dispersion(ctx,dn,dp)
        LT._field_pair!(full,ctx,dn,dp,δ)
        @test full.n ≈ reference(L,nothing,1) atol=1e-14
        @test full.p ≈ reference(P,nothing,-1) atol=1e-14
        for (height,value) in ((0.,full.r),(.75,full.h)), q in eachindex(centre)
            lag = q .- collect(eachindex(centre))
            c = [im*LT._field_band(height,-a,Float64(π)) for a in lag]
            iszero(height) && (c = real.(c))
            @test value[:,:,q,:] ≈ sum(c[j]*(dn[:,:,j,:]+dp[:,:,j,:]) for j in eachindex(c)) atol=1e-14
        end
        @test (iszero(dn) && iszero(dp))==iszero(stride)
    end
end
end
