module LinkedModularRadialPolesTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Разные массы, неодинаковые торцы, две некоммутирующие инжекции.
# При |shift|=2 из пяти энергий получаются классы длины 3 и 2,
# каждый с дополнительным периодом с обеих сторон.
function fixture(shift;backend=:band,modes=0,margin=0)
    widths,centres = [.25,.375,.375],[.125,.4375,.8125]
    nodes,weights = [0.,1.],[.25,.75]./(4π)
    base,slope = [.44,.73,1.08],[.58,.91,1.23]
    radial = (;nodes,weights,base,slope,faces=[0.,.25,1.])
    diagonal = base .+ slope .* transpose(nodes.^2)
    chain = (;diagonal,links=[-.12,-.18],hop=-.13,left=.03125,right=.046875,periods=3,
        x=centres,radial,spatial=(;widths,centres))
    step = .125
    en = collect(.75:step:1.25)
    line = LT.linked_modular_line(chain,en,step,shift;modes,backend,margin,phases=9)
    pad = abs(shift)
    q = (;line,pad,radial,max_bytes=2^24)
    n = zeros(ComplexF64,3,3,length(en),length(nodes))
    p = zero(n)
    for k in eachindex(nodes),e in eachindex(en)
        a = [.09cis(.25i+.11*e) for i in 1:3]
        b = [.13cis(.43i-.23*e) for i in 1:3]
        n[:,:,e,k] .= a*a'+(.04+.012k+.006*e)*I
        p[:,:,e,k] .= b*b'+(.09+.014k-.003*e)*I
    end
    x = (;n,p,U=[.015,-.023,.041],mu=0.)
    return chain,q,x,LT.linked_modular_sigma(n,p;pad)
end

# Независимая сборка по первому физическому индексу каждой цепи,
# без _modular_class, _modular_class_sources и полосных операторов.
# В Ванье для опоры используем полную ортонормированную раму.
function reference(chain,q,x,sigma,k)
    (;line,pad) = q
    (;shift,voltage,h,M,margin) = line
    (;base,slope) = chain.radial
    n = length(base)
    d = iszero(shift) ? M : abs(shift)
    modes = first(line.spaces).plan.modes
    poles = ComplexF64[]
    trace = zero(ComplexF64)
    t = .375
    for r in 1:d
        indices = r:d:M
        start = shift<0 ? last(indices) : first(indices)
        periods = length(indices)+2h
        blocks = 1:periods
        diag = [line.z[start]-base[i]-x.U[i]+voltage*(j-1-h+chain.x[i]-.5)
            for j in blocks for i in 1:n]
        diag[1] -= chain.left
        diag[end] -= chain.right
        off = -repeat([chain.links;chain.hop],periods)[1:end-1]
        A = Matrix{ComplexF64}(SymTridiagonal(diag,off))
        D = Matrix{ComplexF64}(Diagonal(repeat(slope,periods)))
        for j in blocks
            row = start-margin+(j-h-1)*shift+pad
            row in axes(sigma,3) || continue
            rows = (j-1)*n+1:j*n
            A[rows,rows] .-= sigma[:,:,row,k]
        end
        if modes>0
            W = LT.linked_modular_space(chain;modes,periods,phases=9,tails=1).W
            A,D = W'*A*W,W'*D*W
        end
        # Обобщённая задача QZ и прямое обращение, без Холецкого.
        append!(poles,eigvals(A,D))
        trace += tr((A-t*D)\D)
    end
    return (;poles,t,trace)
end

# Учитываем кратности без привязки к порядку, выбранному LAPACK.
function same_roots(actual,expected)
    length(actual)==length(expected) || return false
    remaining = copy(actual)
    for z in expected
        i = argmin(abs.(remaining .- z))
        isapprox(remaining[i],z;atol=2.e-11,rtol=2.e-11) || return false
        deleteat!(remaining,i)
    end
    return true
end

@testset "Все классы, знаки поля, координаты и Ванье" begin
    for shift in (-2,0,2), modes in (0,2), backend in (:band,:direct)
        c,q,x,S = fixture(shift;modes,backend)
        width = iszero(modes) ? 3 : modes
        for k in 1:2
            result = LT._modular_radial_poles(q,x,S,k)
            expected = reference(c,q,x,S,k)
            @test result.complete && result.reason===:ok && result.residual<=1.e-11
            @test result.maximum_rank==width*(iszero(shift) ? 3 : 5)
            @test length(result.poles)==width*(iszero(shift) ? 15 : 9)
            @test same_roots(result.poles,expected.poles)
            @test sum(inv.(result.poles .- expected.t)) ≈ expected.trace rtol=2.e-10
        end
    end
    c,q,x,S = fixture(-2;margin=1)
    @test same_roots(LT._modular_radial_poles(q,x,S,2).poles,reference(c,q,x,S,2).poles)
end

@testset "Новые U и Σ, две инжекции и наружная дисперсия" begin
    c,q,x,S = fixture(2)
    base = LT._modular_radial_poles(q,x,S,2)
    swapped = LT._modular_radial_poles(q,(;x...,n=x.p,p=x.n),S,2)
    @test base.complete && swapped.complete && same_roots(base.poles,swapped.poles)
    moved = (;x...,U=x.U+[.09,.01,-.02])
    fresh = (;x...,p=copy(x.p))
    fresh.p[2,2,2,2] += .035
    stale = LT._modular_radial_poles(q,fresh,S,2)
    @test !stale.complete && isempty(stale.poles) && stale.reason===:sources
    # Изменённый второй класс не должен оставить частичный список.
    updated = LT.linked_modular_sigma(fresh.n,fresh.p;q.pad)
    cropped = S[:,:,q.pad+1:end-q.pad,:]
    for (problem,state,sigma) in ((q,moved,S),(q,fresh,updated),((;q...,pad=0),x,cropped))
        result = LT._modular_radial_poles(problem,state,sigma,2)
        @test result.complete && !same_roots(result.poles,base.poles)
        @test same_roots(result.poles,reference(c,problem,state,sigma,2).poles)
    end
    outer = copy(S)
    outer[1,1,1,2] -= .01im
    @test LT._modular_radial_poles(q,x,outer,2).reason===:sources
    @test_throws DimensionMismatch LT._modular_radial_poles(q,x,cropped,2)
    @test_throws ArgumentError LT._modular_radial_poles(q,x,S,3)
end

@testset "Память до сборки и отказ целого кольца" begin
    _,q,x,S = fixture(-2;modes=2)
    bytes = Int(LT._modular_radial_pole_bytes(3,2,5,18))
    @test LT._modular_radial_pole_bytes(typemax(Int),2,5,18)>typemax(Int)
    @test LT._modular_radial_poles(q,x,S,1;max_rank=10,max_bytes=bytes).complete
    a = LT._modular_radial_poles(q,x,S,1;max_rank=9)
    b = LT._modular_radial_poles(q,x,S,1;max_bytes=bytes-1)
    @test a.reason===:rank && b.reason===:memory
    @test all(v->!v.complete && isempty(v.poles) && v.maximum_rank==10,(a,b))
    bad = (;q...,radial=(;q.radial...,slope=[.58,0.,1.23]))
    @test LT._modular_radial_poles(bad,x,S,1).reason===:slope
    _,q,x,S = fixture(0)
    x.n[:,:,end,2] .= 0
    x.p[:,:,end,2] .= 0
    S[:,:,end,2] .= 0
    missing = LT._modular_radial_poles(q,x,S,2)
    @test !missing.complete && isempty(missing.poles) && missing.reason===:unresolved
end

@testset "Ширина, края, кратность и дефектный пучок" begin
    D = Diagonal([.5,2.,1.])
    spectrum(z) = LT._modular_radial_spectrum(
        Matrix(D*Diagonal(ComplexF64[z,-.1,-.1])),D,0.,.25)
    narrow = spectrum(.125+1.e-8im)
    @test narrow.complete && same_roots(narrow.poles,[.125+1.e-8im,-.1,-.1])
    @test spectrum(.125-1.e-8im).reason===:noncausal
    @test spectrum(NaN).reason===:nonfinite
    tiny = fill(1.e-15-1.e-16im,1,1)
    @test !LT._modular_radial_spectrum(tiny,Diagonal([1.]),0.,2.e-15).complete
    for z in (0.,.25,.125,.125+1.e-18im,.25+eps(.25))
        result = spectrum(z)
        @test !result.complete && isempty(result.poles) && result.reason===:unresolved
    end
    A = ComplexF64[.12+.4im .1; 0 .12+.4im]
    @test LT._modular_radial_spectrum(A,Diagonal(ones(2)),0.,.25).reason===:defective
    # (B − λI)² = 0, λ=1/8+3i/8. Вход не треугольный, мнимая
    # часть положительна, ширина велика по сравнению с округлением.
    B = ComplexF64[.125+.625im .25; .25 .125+.125im]
    @test LT._modular_radial_spectrum(B,Diagonal(ones(2)),0.,.25).reason===:defective
    @test LT._modular_radial_spectrum(A,[1. 1.;1. 1.],0.,.25).reason===:slope
end
end
