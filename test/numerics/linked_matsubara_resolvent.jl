module LinkedMatsubaraResolventTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Асимметричная синтетическая цепь, не слоистая структура. Первый столбец
# Q совпадает с краевой координатой и делает [Q,e₁,eₙ] вырожденной.
function example(periods)
    return (;diagonal=[.24 .33; .12 .26; .37 .41; .19 .38],
        links=[-.04,-.16,-.08],hop=-.11,left=.043,right=-.018,
        frame=[1. 0.;0. .60;0. .64;0. .48],periods)
end

function direct(chain,U,k)
    (;diagonal,links,hop,left,right,periods) = chain
    nz = length(U)
    H = kron(Matrix{Float64}(I,periods,periods),
        diagm(-1=>links,0=>diagonal[:,k]+U,1=>links))
    for j in nz:nz:size(H,1)-1
        H[j,j+1] = H[j+1,j] = hop
    end
    H[1,1] += left
    H[end,end] += right
    return H
end

const TOL = 2e-12
const μ = .17
const kT = .09
const ω = π*kT*[1.,3.,9.]
const U = [.05,-.02,.03,-.01]
function source()
    S = zeros(ComplexF64,2,2,length(ω),2)
    for k in 1:2, i in eachindex(ω)
        S[:,:,i,k] .= [.026-.041im .022-.008im; .022-.008im -.031-.023im]/(i+k)
    end
    S[:,:,end,2] .= 0
    return S
end

@testset "Одна Σ на кольцо. Та же мера в свободной и полной цепи" begin
    c = example(3)
    κ = [0.,1.]
    wk = [.21,.79]./(4π)
    F = c.frame
    S = source()
    ctx = LT._matsubara_radial_chain(c,U,κ,wk,16;workers=2)
    saved = deepcopy(ctx)
    r = LT._matsubara_dyson(ctx,μ,ω,S;workers=2)
    q = LT._matsubara_bare(ctx,μ,kT)
    @test ctx.check.eigen_residual<=1e-10
    @test ctx.check.centre_error<=1e-11
    @test r.check.solve_residual<=TOL
    @test r.check.min_G>0 && r.check.min_S>=-TOL
    @test r.check.min_G≈LT._matsubara_minimum(r.G) atol=TOL
    @test 0<r.check.min_node_G<r.check.min_G
    @test r.check.min_node_G≈minimum(p->LT._matsubara_dyson(p,μ,ω,S).check.min_G,
        ctx.parts) atol=TOL
    @test r.check.min_boundary>64eps() && r.check.min_system>64eps()
    @test r.check.reciprocity<=TOL
    @test !isapprox(q,LT._matsubara_bare(LT._matsubara_chain(c,U),μ,kT);rtol=1.e-3)
    # Полная матрица и независимое правило на каждом интервале.
    # На каждом повторении скалярный вес входит только один раз.
    rule = LT.gauss_rule(32)
    D = repeat(c.diagonal[:,2]-c.diagonal[:,1],3)
    h0 = direct(c,U,1)
    mid = 5:8
    for (k,(lo,hi)) in enumerate(((0.,.21),(.21,1.)))
        n = zeros(4)
        G = zeros(ComplexF64,4,4,length(ω))
        bare = similar(G)
        fill!(bare,0.)
        for (u,w) in zip(rule.nodes,rule.weights)
            H = h0 + Diagonal((lo+(hi-lo)*(1+u)/2)*D)
            n .+= (w/2).*diag(inv(I+exp((H-μ*I)/kT)))[mid]
            for (j,v) in enumerate(ω)
                M = complex(μ,v)*I-H
                source3 = kron(Matrix(I,3,3),F*S[:,:,j,k]*F')
                G[:,:,j] .+= (w/2).*inv(M-source3)[mid,mid]
                bare[:,:,j] .+= (w/2).*inv(M)[mid,mid]
            end
        end
        @test norm(q[:,k]-n,1)<TOL
        for j in eachindex(ω)
            @test norm(r.G[:,:,j,k]-F'*G[:,:,j]*F)<TOL
            @test norm(r.diagonal[:,j,k]-diag(G[:,:,j]))<TOL
            @test norm(r.free[:,j,k]-diag(bare[:,:,j]))<TOL
        end
    end
    weights = wk.*10
    m = LT._matsubara_mu(ctx,kT,weights)
    @test abs(sum(LT._matsubara_bare(ctx,m,kT)*weights)-1)<TOL
    @test LT._matsubara_dyson(saved,μ,ω,S;workers=1).G≈r.G atol=TOL
    @test_throws ArgumentError LT._matsubara_dyson(ctx,μ,ω,conj.(S))
    for order in (-1,129,true)
        @test_throws ArgumentError LT._matsubara_radial_chain(c,U,κ,wk,order)
    end
    @test_throws ArgumentError LT._matsubara_radial_chain(c,U,κ,wk./2,2)
    @test_throws ArgumentError LT._matsubara_radial_chain(
        (;c...,diagonal=reverse(c.diagonal;dims=2)),U,κ,wk,2)
    ordinary = LT._matsubara_radial_chain(c,U,κ,wk,0)
    @test LT._matsubara_bare(ordinary,μ,kT)==LT._matsubara_bare(LT._matsubara_chain(c,U),μ,kT)
    centre = LT._matsubara_radial_chain(c,U,κ,wk,1)
    @test norm(LT._matsubara_bare(centre,μ,kT)-q)>1.e-6
end

@testset "Мацубара. Все периоды в прямом обращении и матричная функция Ферми" begin
    for p in (1,3,7,21)
        chain = example(p)
        Q = chain.frame
        ctx = LT._matsubara_chain(chain,U)
        @test ctx.check.eigen_residual<=1e-10
        @test ctx.check.centre_error<=1e-11
        parts = LT._matsubara_bare(ctx,μ,kT)
        @test size(parts)==(4,2)
        @test all(0 .<= parts .<= 1)
        @test all(parts .< LT._matsubara_bare(ctx,μ+.05,kT))
        S = source()
        initial = copy(S)
        y = LT._matsubara_dyson(ctx,μ,ω,S)
        @test initial==S
        @test size(y.G)==size(S)
        @test size(y.diagonal)==size(y.free)==(4,3,2)
        @test y.diagonal[:,end,2]==y.free[:,end,2]
        @test y.check.min_boundary>64eps() && y.check.min_system>64eps()
        @test y.check.solve_residual<=TOL
        @test y.check.reciprocity<=TOL
        @test y.check.min_G>0 && y.check.min_S>=-TOL
        middle = (p÷2)*4 .+ (1:4)
        for k in 1:2
            H = direct(chain,U,k)
            # Эталон F = (I+exp[(H−μI)/kT])⁻¹ без собственных пар.
            F = inv(I+exp((H-μ*I)/kT))
            @test maximum(abs,parts[:,k]-diag(F)[middle])<=TOL
            for i in eachindex(ω)
                A = complex(μ,ω[i])*I-H
                B = kron(Matrix{Float64}(I,p,p),Q*S[:,:,i,k]*transpose(Q))
                G = inv(A-B)[middle,middle]
                @test maximum(abs,y.G[:,:,i,k]-transpose(Q)*G*Q)<=TOL
                @test maximum(abs,y.diagonal[:,i,k]-diag(G))<=TOL
                @test maximum(abs,y.free[:,i,k]-diag(inv(A))[middle])<=TOL
            end
        end
        zeroed = LT._matsubara_dyson(ctx,μ,ω,zero(S))
        @test zeroed.diagonal==zeroed.free==y.free
    end
end

@testset "Мацубара. Аналитическое исключение, совпадающие концы и точный нуль" begin
    chain = (;diagonal=fill(.3,1,1),links=Float64[],hop=-.21,left=.07,right=-.02,
        frame=ones(1,1),periods=3)
    σ = .03-.11im
    S = fill(σ,1,1,1,1)
    ctx = LT._matsubara_chain(chain,[.1])
    y = LT._matsubara_dyson(ctx,μ,[.2],S)
    t = μ+.2im-.4
    projected(z) = inv(z-chain.hop^2/(z-chain.left)-chain.hop^2/(z-chain.right))
    @test abs(only(y.G)-projected(t-σ))<=TOL
    @test abs(only(y.diagonal)-projected(t-σ))<=TOL
    @test abs(only(y.free)-projected(t))<=TOL
    one = LT._matsubara_chain(merge(chain,(;periods=1)),[.1])
    z = LT._matsubara_dyson(one,μ,[.2],S)
    @test abs(only(z.G)-inv(t-chain.left-chain.right-σ))<=TOL
    @test abs(only(LT._matsubara_bare(one,μ,kT))-inv(1+exp((.45-μ)/kT)))<=TOL
    @test only(LT._matsubara_bare(one,-100.,1e-6))==0
    @test only(LT._matsubara_bare(one,100.,1e-6))==1
end

@testset "Мацубара. Зависимость от обоих концов, калибровка и независимость кэша" begin
    c = example(3)
    s = source()
    u = copy(U)
    ctx = LT._matsubara_chain(c,u)
    y = LT._matsubara_dyson(ctx,μ,ω,s)
    f = LT._matsubara_bare(ctx,μ,kT)
    order = [3,1,2]
    reordered = LT._matsubara_dyson(ctx,μ,ω[order],s[:,:,order,:])
    @test reordered.G==y.G[:,:,order,:]
    @test reordered.diagonal==y.diagonal[:,order,:]
    @test reordered.free==y.free[:,order,:]
    shifted = LT._matsubara_chain(c,U .+ .36)
    y1 = LT._matsubara_dyson(shifted,μ+.36,ω,s)
    @test maximum(abs,y1.G-y.G)<=TOL
    @test maximum(abs,LT._matsubara_bare(shifted,μ+.36,kT)-f)<=TOL
    for bad in (merge(c,(;left=-c.left)),merge(c,(;left=c.right,right=c.left)))
        trial = LT._matsubara_dyson(LT._matsubara_chain(bad,U),μ,ω,s)
        @test maximum(abs,trial.diagonal-y.diagonal)>1e-10
    end
    fill!(c.frame,0.)
    fill!(c.diagonal,0.)
    fill!(c.links,0.)
    fill!(u,1.)
    @test ctx.frame==example(3).frame
    @test LT._matsubara_bare(ctx,μ,kT)==f
    @test LT._matsubara_dyson(ctx,μ,ω,s)==y
end

@testset "Мацубара. Отказы до физического вывода" begin
    c = example(3)
    build(x) = LT._matsubara_chain(x,U)
    for invalid in (0,-1,2)
        @test_throws ArgumentError build(merge(c,(;periods=invalid)))
    end
    @test_throws OverflowError build(merge(c,(;periods=typemax(Int))))
    @test_throws DimensionMismatch build(merge(c,(;links=[.1])))
    @test_throws DimensionMismatch LT._matsubara_chain(c,[1.])
    @test_throws ArgumentError build(merge(c,(;frame=2c.frame)))
    @test_throws ArgumentError build(merge(c,(;frame=complex.(c.frame))))
    @test_throws ArgumentError build(merge(c,(;hop=Inf)))
    @test_throws ArgumentError build(merge(c,(;right=NaN)))
    @test_throws ArgumentError LT._matsubara_chain(c,fill(NaN,4))
    @test_throws ArgumentError LT._matsubara_chain(c,U;workers=0)
    ctx = build(c)
    @test_throws ArgumentError LT._matsubara_bare(ctx,Inf,kT)
    @test_throws ArgumentError LT._matsubara_bare(ctx,μ,0.)
    @test_throws ArgumentError LT._matsubara_bare(ctx,μ,NaN)
    S = source()
    @test_throws ArgumentError LT._matsubara_dyson(ctx,μ,ω,S;workers=-1)
    @test_throws ArgumentError LT._matsubara_dyson(ctx,NaN,ω,S)
    @test_throws DimensionMismatch LT._matsubara_dyson(ctx,μ,ω,S[:,:,:,1:1])
    for w in ([0.,1.,2.],[-1.,1.,2.],[1.,1.,2.],[1.,2.,Inf],[1.,2.,NaN],Float64[])
        @test_throws ArgumentError LT._matsubara_dyson(ctx,μ,w,S)
    end
    for (i,j,val) in ((1,1,Inf),(1,2,.4im),(1,1,.1im))
        bad = copy(S)
        bad[i,j,1,1] = val
        @test_throws ArgumentError LT._matsubara_dyson(ctx,μ,ω,bad)
    end
    # При z≈1 множитель 1−gain·G или I−CΣ теряет значащие цифры.
    c1 = (;diagonal=zeros(1,1),links=Float64[],hop=-.1,left=1.,right=0.,
        frame=ones(1,1),periods=3)
    singular = LT._matsubara_chain(c1,zeros(1))
    regular = LT._matsubara_chain(merge(c1,(;left=0.)),zeros(1))
    a = ones(ComplexF64,1,1,1,1)
    @test_throws ArgumentError LT._matsubara_dyson(singular,1.,[1e-18],zero(a))
    @test_throws ArgumentError LT._matsubara_dyson(regular,1.,[1e-18],a)
end
end
