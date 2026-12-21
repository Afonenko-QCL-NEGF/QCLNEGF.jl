module LinkedAnnularGaussTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
@testset "Положительное усреднение на полюсах резольвенты" begin
    lo,hi = .03,.42
    p,q,f = .11+.0002im,.39+.006im,.5+.03im
    for poles in (ComplexF64[],[p],[p,q],[p,q,f],[q,q]),n in (8,16)
        rule = LT._annular_gauss(poles,lo,hi,n)
        t,w = rule.nodes,rule.weights
        @test length(t)==length(w)==n
        @test all(>(0),w) && all(>(0),diff(t)) && lo<t[1]<t[end]<hi
        y = (t .-lo)./(hi-lo)
        @test all(j->abs(sum(w.*y.^j)-1/(j+1))<2.e-10,0:rule.degree)
        for z in poles
            a = (log(z-lo)-log(z-hi))/(hi-lo)
            @test sum(w./(z .- t))≈a rtol=2.e-10
            @test sum(w./abs2.(z .- t))≈-imag(a)/imag(z) rtol=2.e-10
        end
        if poles==[q,q]
            F(u) = u/(1+u^2)+atan(u)
            value(b) = F((b-real(q))/imag(q))/(2imag(q)^3)
            @test sum(w./abs2.(q .- t).^2)≈(value(hi)-value(lo))/(hi-lo) rtol=2.e-10
        end
    end
    for poles in ([.3+0im],[p,conj(q)],fill(p,8),[NaN+im],[.22+eps()*im])
        @test_throws ArgumentError LT._annular_gauss(poles,lo,hi,8)
    end
end
@testset "Представимые узлы узких линий вдали от нуля" begin
    lo,hi = 32.49,36.
    p = [34.304880301120114+1.57296649e-9im,34.58465+.40397im,
        35.0972308707468+1.12004586e-9im,35.12532+.74995im]
    for n in (12,16,32)
        q = LT._annular_panel_rule(p,lo,hi,n)
        @test q.check<=1.e-9
        @test length(q.nodes)>n && all(>(0),q.weights)
        @test lo<first(q.nodes)<last(q.nodes)<hi && all(>(0),diff(q.nodes))
        y = (q.nodes .-lo)./(hi-lo)
        @test all(j->abs(sum(q.weights.*y.^j)-1/(j+1))<2.e-13,0:n-1)
        for z in p
            a = (log(z-lo)-log(z-hi))/(hi-lo)
            @test sum(q.weights./(z .- q.nodes))≈a rtol=2.e-10
            @test sum(q.weights./abs2.(z .- q.nodes))≈-imag(a)/imag(z) rtol=2.e-10
        end
    end
    for poles in (ComplexF64[],[lo+0im],[34+1.e-15im],[34-.1im],[hi+1+.1im])
        @test_throws ArgumentError LT._annular_panel_rule(poles,lo,hi,16)
    end
    @test_throws ArgumentError LT._annular_panel_rule([1.e15+.05+.002im],1.e15,1.e15+1,12)
end
@testset "Обратная цепь и ритцевы значения" begin
    d,h = [.12,.24,.31],-.01
    A = [.05+.03im .014im -.02;-.014im .16+.023im .016;-.02 .016 .07+.088im]
    blocks = [A-.01i*I for i in 1:4]
    M = zeros(ComplexF64,12,12)
    for (i,B) in enumerate(blocks)
        a = (i-1)*3
        M[a+1:a+3,a+1:a+3] = B
        if i>1
            M[a,a+1]=M[a+1,a]=-h
        end
    end
    S = Diagonal(inv.(sqrt.(repeat(d,4))))
    C = S*M*S
    z = .2-.005im
    op = LT._annular_inverse(blocks,d,h,z)
    x = ComplexF64[sin(i)+im*cos(2i) for i in 1:12]
    @test op(similar(x),x)≈(C-z*I)\x rtol=2.e-13
    ref = eigvals(C)
    ans = LT._annular_poles(blocks,d,h,0.,1.;depth=16,radius=5.)
    @test ans.used==12 && iszero(ans.unresolved)
    @test length(ans.poles)==length(ref)
    @test maximum(minimum(abs.(ref .- p)) for p in ans.poles)<1.e-12
    @test maximum(ans.error)<1.e-12
    @test_throws ArgumentError LT._annular_inverse(blocks,d,h,conj(z))
    @test_throws DimensionMismatch LT._annular_inverse(blocks,d[1:2],h,z)
    @test_throws ArgumentError LT._annular_poles(blocks,d,h,0.,1.;depth=1)
    @test_throws ArgumentError LT._annular_poles(blocks,d,h,0.,1.;tol=0.)
end
end
