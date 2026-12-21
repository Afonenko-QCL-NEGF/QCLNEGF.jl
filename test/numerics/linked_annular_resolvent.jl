module LinkedAnnularResolventTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Матричная резольвента целого кольца" begin
    lo,hi = .03,.42
    # Узкий полюс, затухающий внешний, повторные вещественные и близкая пара.
    λ = ComplexF64[.11+1.e-10im,1.0+.2im,-.001,-.001,-.001+1.e-12im,1.e6]
    g,B = LT._annular_factors(λ,lo,hi)
    @test B≈B'
    @test eigmin(Hermitian(B))>=-1.e-12*opnorm(B,Inf)
    @test isapprox(-imag(g[1])*(hi-lo),π;atol=2.e-9)
    @test B[1,1]≈-imag(g[1])/imag(λ[1])
    @test B[3,3]≈B[3,4]≈B[4,5]≈inv((λ[3]-lo)*(λ[3]-hi))
    @test B[end,end]≈inv((λ[end]-lo)*(λ[end]-hi))
    for z in (.1-1.e-8im,.12,lo,hi,Inf,NaN)
        @test_throws ArgumentError LT._annular_factors(ComplexF64[z],lo,hi)
    end
    for (a,b) in ((0.,0.),(1.,.1),(-1.,1.),(0.,Inf))
        @test_throws ArgumentError LT._annular_factors(λ,a,b)
    end
    # Неравные массы, некоммутирующие источники. Независимый контроль
    # на положительных узлах без спектрального разложения.
    E = [1. .1; .3 .7; .6 1.]
    N = [.11 .04im; -.04im .18]
    P = [.12 -.03;-.03 .14]
    M = [.04 -.12 .03;-.12 .21 -.09;.03 -.09 .79] + .5im*E*(N+P)*E'
    d = [.64,.83,1.29]
    rows = [3,1,2]
    avg = LT._annular_resolvent(M,d,E,(N,P),rows,lo,hi)
    @test avg.back<1.e-12 && avg.conditioning<100
    @test im*(avg.G-avg.G')≈sum(avg.kinetics)
    rule = LT.gauss_rule(128)
    A = zeros(ComplexF64,3,3)
    L,Q = copy(A),copy(A)
    for (x,w) in zip(rule.nodes,rule.weights)
        t = lo+(hi-lo)*(1+x)/2
        R = inv(M-t*Diagonal(d))[rows,:]
        A .+= (w/2).*R[:,rows]
        Y = R*E
        L .+= (w/2).*(Y*N*Y')
        Q .+= (w/2).*(Y*P*Y')
    end
    for (v,w) in zip((A,L,Q),(avg.G,avg.kinetics...))
        @test isapprox(v,w;rtol=1.e-11)
    end
    for v in avg.kinetics
        @test eigmin(Hermitian(v))>=-1.e-12
    end
    @test_throws DimensionMismatch LT._annular_resolvent(M,d,E,(N,P),[1,1],lo,hi)
    @test_throws DimensionMismatch LT._annular_resolvent(M,d,E,(N,zeros(1,1)),[1],lo,hi)
    @test_throws ArgumentError LT._annular_resolvent(M,-d,E,(N,P),rows,lo,hi)
end

@testset "Уточнение слабо связанной изолированной моды" begin
    C = ComplexF64[.26 1.e-6;1.e-6 .72+.02im]
    H = reshape([0.,1.],2,1)
    rates = (fill(.01,1,1),fill(.03,1,1))
    λ,V = eigen(C)
    W = inv(V)
    i = argmin(real.(λ))
    # Малая абсолютная ошибка левого вектора велика в канале потерь.
    W[i,2] += 1.e-13
    Z = W*H
    original = copy(λ)
    poles,q = LT._annular_rate_poles!(C,H,rates,λ,V,W,Z,.0,.5,opnorm(V,Inf)*opnorm(W,Inf))
    @test q.refined==1 && q.count==1 && q.gap<1.e-10
    @test λ==original
    @test W*V≈I atol=1.e-12
    @test Z≈W*H rtol=1.e-12
    @test real(poles[i])==real(λ[i])
    @test imag(poles[i])≈.02abs2(V[2,i])/sum(abs2,V[:,i]) rtol=1.e-11
    @test_throws ArgumentError LT._annular_inverse_pair(
        C,H,sum(rates),fill(λ[i],2),i,V[:,i],W[i,:],0.)
    @test_throws ArgumentError LT._annular_inverse_pair(
        C,H,sum(rates),λ,i,V[:,i],W[i,:],1.e-5)
end

@testset "Внутренняя линия с очень малой долей потерь" begin
    # Две ортогональные моды. Малая ширина первой сравнима с ошибкой
    # диагонализации исходной матрицы. Инжекции заданы в базисе мод.
    E = [1. 1.;1. -1.]/sqrt(2.)
    d = [1.,1.]
    pos = [.26,.73]
    widths = [2.e-15,.04]
    occupations = [.21,.6]
    N = Diagonal(widths.*occupations)
    P = Diagonal(widths.*(1 .- occupations))
    M = E*Diagonal(pos+.5im*widths)*E'
    function solve(A,n,p;kwargs...)
        LT._annular_resolvent(A,d,E,(n,p),1:2,0.,.5;kwargs...)
    end
    avg = solve(M,N,P)
    @test avg.loss.method===:rates && avg.loss.count==1
    @test avg.loss.gap<sqrt(eps(Float64))
    @test avg.loss.identity<1.e-14
    @test imag(first(avg.poles))≈widths[1]/2 rtol=1.e-12
    # В каждой моде площадь Лоренца определяется углами на границах.
    A = @. 4*(atan((.5-pos)/(.5*widths))+atan(pos/(.5*widths)))
    @test avg.kinetics[1]≈E*Diagonal(occupations.*A)*E' atol=1.e-11
    @test avg.kinetics[2]≈E*Diagonal((1 .- occupations).*A)*E' atol=1.e-11
    @test im*(avg.G-avg.G')≈sum(avg.kinetics) atol=1.e-11
    @test_throws ArgumentError solve(M,N,2P)
    @test_throws ArgumentError solve(conj.(M),-N,-P)
    @test_throws ArgumentError solve(real.(M),zero(N),zero(P))
    @test_throws ArgumentError solve(M,N,P;width=:other)
    # Искусственный нуль не исправляется даже при наличии второй широкой моды.
    p = Diagonal([0.,.04])
    @test_throws ArgumentError solve(E*Diagonal(pos+.5im*diag(p))*E',zero(p),p)
end
end
