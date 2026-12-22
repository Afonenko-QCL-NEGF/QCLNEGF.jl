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
        for tile in (1,3,7,8)
            small = LT._field_scatter_plan(op,grid,z,.013,θ;tile)
            @test size(small.work,1)==tile+2grid.pad
            @test isequal(LT._field_scatter(small,op,a,b,kind,2),fixed)
        end
        for block_size in (1,7,16,64,typemax(Int))
            trial = LT._field_scatter((;plan...,block_size),op,a,b,kind,2)
            @test isequal(trial,fixed)
            @test isapprox(trial,v;rtol=3e-13)
        end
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

@testset "Полная и неполная полоса сдвигов" begin
    for n in (32,64,65), rate in (-1,0,1)
        p = LT._field_scatter_plan(op,(;grid...,length=n),collect(-5:n).*grid.step,.013,θ)
        for j in eachindex(p.work)
            p.work[j],p.odd[j] = cis(.17j),cis(.31j)
        end
        @test_throws ArgumentError LT._field_shift_rows!(p,rate,1,Val(63))
        if n==65
            @test_throws ArgumentError LT._field_shift_rows!(p,rate,1,Val(64))
        end
        ref = (;p...,work=copy(p.work))
        LT._field_shift_rows!(ref,rate,1,Val(0))
        LT._field_shift!(p,rate,3)
        @test isequal(ref.work,p.work)
    end
end

@testset "Девять невязок с прежним порядком сумм" begin
    sample(t) = [cis(t+i-.7j+q+.1k)/(q+1) for i in 1:3,j in 1:3,q in 1:35,k in 1:2]
    fields(t) = (;r=sample(t),n=sample(t-.3),p=sample(t+.7),h=sample(t+.9))
    x,y = fields(.2),fields(-.1)
    wk = [.07,.2]
    w = (;centre=4:38,f=collect(range(.9,.1;length=41)),fb=collect(range(.1,.9;length=41)))
    g = (;G=sample(.5),L=sample(-.5),P=sample(-.6),Y=sample(-.7),S=LT._field_full_sigma(x))
    last = (;G=sample(.11),L=sample(-.52),P=sample(-.43),Y=sample(.12))
    function excess(X)
        d = similar(X.n)
        for k in 1:2, (q,e) in enumerate(w.centre)
            @views d[:,:,q,k] .= w.fb[e] .* X.n[:,:,q,k] .- w.f[e] .* X.p[:,:,q,k]
        end
        return d
    end
    rel = LT._matsubara_relative
    ratio(u,v) = LT._field_norm_ratio(u,v,wk)
    s = LT._field_full_sigma(y)
    expected = (;r_sigma=max(rel(s,g.S),ratio(g.S,s)),
        r_n=ratio(x.n,y.n),r_p=ratio(x.p,y.p),r_excess=rel(excess(x),excess(y)),
        r_width=ratio(x.n.+x.p,y.n.+y.p),r_upper=max(rel(x.h,y.h),ratio(x.h,y.h)),
        r_green=max(rel(g.G,last.G),rel(g.Y,last.Y)),
        r_l=ratio(g.L,last.L),r_u=ratio(g.P,last.P))
    for workers in (1,3)
        ctx = (;p=(;wk),w,workers)
        @test isequal(LT._field_stationary(ctx,x,y,g,last),expected)
        @test isequal(LT._field_stationary(ctx,x,y,g,nothing),
            (;expected...,r_green=1.,r_l=1.,r_u=1.))
        bad = (;x...,n=x.n[:,:,1:34,:])
        @test_throws DimensionMismatch LT._field_stationary(ctx,bad,y,g,last)
    end
end
end
