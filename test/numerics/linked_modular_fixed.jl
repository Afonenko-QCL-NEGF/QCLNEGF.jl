module LinkedModularFixedTests
using LinearAlgebra, Test, QCLNEGF
import QCLNEGF.LinkedTransport as LT
const folder = normpath(joinpath(@__DIR__,"../../src/numerics/linked"))
for file in ("modular_fixed_rules.jl","modular_fixed_sigma.jl")
    Base.include(LT,joinpath(folder,file))
end

integral(rule,f) = dot(rule.weights,f.(rule.nodes))

@testset "Положительная мера, стык и потерянный полюс" begin
    whole = LT._fixed_gauss(4;cuts=[-.5,.5])
    split = LT._fixed_gauss(4)
    for (m,rule) in ((1,LT._fixed_gauss(1)),(2,LT._fixed_gauss(2)),(4,split),(4,whole))
        @test all(>(0),rule.weights)
        for k in 0:2m-1
            @test integral(rule,t->t^k) ≈ (iseven(k) ? .5^k/(k+1) : 0.) atol=32eps()
        end
    end
    @test_throws ArgumentError LT._fixed_gauss(0)
    @test_throws ArgumentError LT._fixed_gauss(2;cuts=[-.5,.1,.1,.5])
    @test_throws ArgumentError LT._fixed_adapt(t->[t];budget=11)
    @test integral(split,abs) ≈ .25 atol=8eps()
    @test abs(integral(whole,abs)-.25)>.01
    @show integral(whole,abs) integral(split,abs)
    # Площадь известна на конечном интервале. Не используем знание
    # центра при слепой пробе. Затем явно подсказываем узкой линии сетку.
    c,a = .125,2.0^-36
    f(t) = a/(π*((t-c)^2+a^2))
    exact = (atan((.5-c)/a)-atan((-.5-c)/a))/π
    bare = LT._fixed_adapt(t->[f(t)/1e-7])
    l,h = integral(LT._fixed_gauss(2),f),integral(split,f)
    @test abs(l-h)<1e-7 && abs(h-exact)>.99
    @test bare.reason===:agreement && !bare.coverage_verified
    @test abs(integral(bare.rule,f)-exact)>.99
    cuts = sort(unique([-.5,0.,.5,c,[c+s*a*2.0^i for i in 0:34 for s in (-1,1)]...]))
    marked = LT._fixed_adapt(t->[f(t)/1e-5];cuts,budget=1800)
    result = integral(marked.rule,f)
    @test marked.reason===:agreement && abs(result-exact)<1e-5
    @show l h exact bare.calls result marked.calls
    exhausted = LT._fixed_adapt(t->[1e12*t^4];budget=12)
    @test exhausted.reason===:budget && exhausted.calls==12
    @test integral(exhausted.rule,t->t^4) ≈ .5^4/5
end

function sample()
    q = (;op=(;nz=1,ne=9,nk=1),pad=2,line=(;shift=1),max_bytes=2^23,workers=1)
    x = (;nodes=[-.25,.25],weights=[.5,.5],degree=7,n=fill(.04,1,9,1,2),p=zeros(1,9,1,2))
    for j in 0:17
        x.p[1,1+j÷2,1,1+j%2] = .03+.0008j
    end
    return q,x
end

@testset "Причинная линейная Γ7, полушаги, полоса и обе доли" begin
    q,x = sample()
    saved = deepcopy(x)
    err = 0.
    log0(z) = iszero(z) ? 0. : log(abs(z))
    for δ in (0.,-.25,.25,-.4999,.4999,-.00001,.00001)
        z = LT._fixed_sources(q,x,δ)
        @test z.limited==0 && z.gap<=32eps()
        @test minimum(z.x.n)>=0 && minimum(z.x.p)>=0
        @test maximum(abs,z.x.n .- .04)<1e-15
        for e in 1:13, a in 1:2
            j = (e-3)*2+a-1
            t = j+δ
            g = .07+.0008t
            rho = .07*(log0(t+.5)-log0(t))+g*(log0(t)-log0(t-17))-
                .0008*17+(.07+.0008*17)*(log0(t-17)-log0(t-17.5))
            w = 0<=j<18 ? .07+.0008clamp(t,0.,17.) : 0.
            ref = complex(rho/(2π),-.5w)
            err = max(err,abs(z.sigma[1,e,1,a]-ref))
        end
    end
    @show err
    @test err<5e-13
    @test isequal(x,saved)
    @test_throws ArgumentError LT._fixed_sources(q,x,.5)
    @test_throws ArgumentError LT._fixed_sources(q,(;x...,degree=0),.1)
    fill!(x.n,0.)
    x.n[1,5,1,1] = .2
    x.p .= 1 .- x.n
    a,b = (LT._fixed_sources(q,x,.25;filling=u) for u in (0.,1.))
    @test a.limited==b.limited>0 && a.sigma==b.sigma
    @test maximum(b.x.n-a.x.n)>.5
    @test all(a.x.n .<= b.x.n) && all(a.x.p .>= b.x.p)
    @test a.x.n+a.x.p ≈ b.x.n+b.x.p
    @show a.limited maximum(b.x.n-a.x.n)
end

@testset "Представление Γ и мера при неизменном хранении" begin
    q,x = sample()
    β = .0002
    for j in 0:17
        x.p[1,1+j÷2,1,1+j%2] = .03+β*j^2
    end
    # Внутри интерполяция точна для квадратичной Γ, крайний отрезок
    # линейный. Оба Гаусса воспроизводят одну и ту же ошибку края.
    function widths(δ)
        p = LT._fixed_sources(q,x,δ)
        return -2imag(p.sigma[1,3,1,1]),-2imag(p.sigma[1,7,1,1])
    end
    for m in (2,4)
        g = LT._fixed_panel(0.,.5,m)
        edge,inner = map(collect,zip(widths.(g.nodes)...))
        exact(j) = .07/2 + β*((j+.5)^3-j^3)/3
        bias = dot(g.weights,edge)-exact(0)
        @test bias ≈ β/12 atol=1e-15
        @test dot(g.weights,inner) ≈ exact(8) atol=1e-15
        @show m bias
    end
    # Две Γ различаются внутри одного шага между соседними точками
    # хранения. Добавка компактна, в узлах Γ обеих задач идентичны.
    a,c = 1/16,8+1/8
    bump(t) = max(0.,1-((t-c)/a)^2)^2
    y = deepcopy(x)
    for j in 0:17
        y.p[1,1+j÷2,1,1+j%2] += bump(j)
    end
    @test y==x
    @test LT._fixed_sources(q,x,c-8)==LT._fixed_sources(q,y,c-8)
    area = integral(LT._fixed_panel(c-8-a,c-8+a,4),t->bump(8+t))
    @test area ≈ 16a/15 atol=2e-15
    @show area
end
end
