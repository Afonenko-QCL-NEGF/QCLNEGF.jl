module LinkedBDDWindowBoundTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Прямая диагонализация трёх периодов с ванной на центральном периоде.
# Для G центральной рамы вклад ванны в Σ равен B(z-D)⁻¹B†.
function reference(k,annular,V,B,lo,hi,P)
    W = zeros(ComplexF64,9,2)
    W[4:6,:] .= P
    proj = [W;zeros(ComplexF64,2,2)]
    m = [zeros(ComplexF64,2,2) for _ in 1:4]
    r = LT.gauss_rule(8)
    for (u,p) in zip(r.nodes,r.weights)
        t = annular ? (k==1 ? .125*(1+u) : .25+.375*(1+u)) : Float64(k-1)
        e = [.11+.1t,.42+.4t,.65+.7t]+[.015,.002,-.008]
        d = vcat((e + V*([.37,.02,-.26].-l) for l in -1:1)...)
        d[1] -= .03
        d[end] += .04
        H = Matrix(SymTridiagonal(d,repeat([-.04,-.08,-.27],3)[1:8]))
        T = W*B
        F = eigen(Hermitian([H T;T' Diagonal([.02,.98])]))
        Z = proj'*F.vectors
        selected = findall(x->lo<=x<=hi,F.values)
        for i in 1:3
            m[i] .+= .5p.*((Z.*transpose(F.values.^(i-1)))*Z')
        end
        m[4] .+= .5p.*(Z[:,selected]*Z[:,selected]')
    end
    return m
end

@testset "Масса вне полосы через два момента открытой цепи" begin
    κ = [0.,1.]
    wk = [.25,.75]./(4π)
    frame = [inv(sqrt(2.)) 0.;inv(sqrt(2.)) 0.;0. 1.]
    chain = (;frame,diagonal=[.11 .21;.42 .82;.65 1.35],links=[-.04,-.08],
        x=[.13,.48,.76],periods=3,hop=-.27,left=-.03,right=.04)
    potential = [.015,.002,-.008]
    voltage = -.12
    window = (.29,.51)
    bound(c=chain;kw...) = LT.linked_bdd_window_bound(c,κ,wk;potential,voltage,window,kw...)
    for measure in (:node,:annular), bath in (false,true)
        B = bath ? [.05im .07;.13 -.08im] : zeros(ComplexF64,2,2)
        C = bath ? repeat(B*B',1,1,2) : nothing
        s = bound(;measure,sigma_moment=C)
        @test s.measure==measure
        @test all(0 .< s.bounds .<= 1)
        @test s.bounds==[v.bound for v in s.rings]
        for (k,v) in pairs(s.rings)
            M,R,T,A = reference(k,measure===:annular,voltage,B,s.lo,s.hi,frame)
            @test M≈I atol=1e-13
            @test v.basis'*R*v.basis≈Diagonal(v.means) atol=1e-13
            d = real.(diag(v.basis'*T*v.basis))-v.means.^2
            @test v.variance≈d atol=2e-13
            @test v.variance≈v.seams+v.internal+v.radial+v.extra atol=1e-14
            @test norm(v.variance-v.seams-d)>.01
            @test all(v.outside.<=real.(diag(v.basis'*(I-A)*v.basis)).+1e-12)
            @test v.bound<=norm(I-A)/sqrt(2)+1e-12
            @test iszero(v.radial)==(measure===:node)
            @test iszero(v.extra) == !bath
        end
    end
    @test bound().bounds!=bound(;measure=:node).bounds
    @test bound(;window=(-10.,10.)).bounds==[0.,0.]
    shifted = bound(;window=window.+.4,potential=potential.+.4)
    @test shifted.bounds≈bound().bounds atol=1e-13
    @test LT._bdd_outside_mass(.4,0.,.4,.7)==0
    @test LT._bdd_outside_mass(.2,0.,.4,.7)==1
    @test LT._bdd_outside_mass(1.,.25,-1.,.5)≈.5
    @test_throws ArgumentError bound(;window=(1.,1.))
    @test_throws ArgumentError bound(;window=nothing)
    @test_throws ArgumentError bound(;window=(0.,Inf))
    @test_throws ArgumentError bound(;voltage=NaN)
    @test_throws ArgumentError bound(;measure=:midpoint)
    @test_throws ArgumentError bound((;chain...,frame=2frame))
    @test_throws ArgumentError bound((;chain...,periods=1))
    @test_throws DimensionMismatch bound(;potential=[0.])
    @test_throws DimensionMismatch bound(;sigma_moment=zeros(2,2,1))
    @test_throws ArgumentError bound(;sigma_moment=repeat([1. .1;0. 1.],1,1,2))
    @test_throws ArgumentError bound(;sigma_moment=repeat([1. 0.;0. -.01],1,1,2))
    @test_throws ArgumentError bound(;sigma_moment=fill(NaN,2,2,2))
end
end
