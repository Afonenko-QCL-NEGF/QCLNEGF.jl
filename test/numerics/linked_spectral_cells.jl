module LinkedSpectralCellTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Положительные локальные массы не подгоняются к дозе" begin
    n = 384
    y = 5.75
    mu,kT = 195.25,7.5
    x = collect(1.:n)
    f(t) = LT._contour_fermi((t-mu)/kT)
    probes = (f,t->f(t-kT),t->f(t+kT))
    for (σ,order,phase) in ((2.5,8,0.),(3.,9,.5)),offset in (0.,.333)
        plan = LT._cell_plan(y,σ,order,phase)
        for (r,w) in (([194.75],[1.]),([125.3,192.05,192.76,208.3],[.08,.23,.47,.22]))
            e = r .+ offset
            G = [sum(w ./ (j+im*y .- e)) for j in x]
            # Неравномерная амплитуда кинетик. Нормировки задаются разными
            # положительными функциями скоростей и не определяют массы.
            A = @. .05 + cos(.13*x)^2
            L = f.(x).*A
            P = LT._contour_fermi.((mu.-x)./kT).*A
            q = LT._cell_diagonal(plan,G,L,P,probes)
            wanted = [dot(w,F.(e)) for F in probes]
            @test abs(q.acc[1]-wanted[1])<=1.e-10
            @test abs(q.acc[3]-q.acc[1])<=1.e-10
            @test maximum(abs,q.acc[4:6]-wanted)<=1.e-10
            @test q.weight_error<=1.e-10 && q.missing_mass<=1.e-10
            @test q.negative<=1.e-10 && abs(sum(q.amounts)-1)<=1.e-10
            @test sum(q.counts)==n-2plan.pad
            # Сдвиг обеих кинетических компонент меняет только заполнение.
            z = LT._cell_diagonal(plan,G,.5 .* L,P,probes)
            @test z.counts==q.counts && z.amounts==q.amounts
            @test z.acc[1]<q.acc[1] && z.acc[4:6]==q.acc[4:6]
            @test abs(z.acc[1]-dot(w,f.(e .+ log(2.)*kT)))<1.e-10
            # Матрица противоположного знака не является мерой.
            bad = LT._cell_diagonal(plan,-G,L,P,probes)
            @test bad.negative>.99 && bad.least<-.01 && bad.missing_mass>.99
        end
    end
    @test_throws ArgumentError LT._cell_plan(y,0.,8,.5)
    @test_throws ArgumentError LT._cell_plan(y,2.5,0,.5)
    @test_throws ArgumentError LT._cell_plan(y,3.,8,1.)
    plan = LT._cell_plan(y,2.5,8,.5)
    @test_throws ArgumentError LT._cell_moments(plan,ones(ComplexF64,2plan.pad))
    @test_throws ArgumentError LT._cell_moments(plan,fill(ComplexF64(NaN),n))
    @test_throws ArgumentError LT._cell_rule(plan,[NaN])
    @test_throws ArgumentError LT._cell_diagonal(plan,ones(ComplexF64,n),zeros(n),ones(n),())
    @test_throws ArgumentError LT._cell_fill(ones(n),ones(n),.9)
end

@testset "Мера в физических осях и размерности" begin
    m = LT.linked_cell_charge
    rule = (;first=-192,length=384,step=.007,y=5.75,phase=.5)
    grid = ((0:rule.length-1) .+ rule.first .+ rule.phase) .* rule.step
    pole = [-.042 .013; .059 .072; .074 -.019]
    weights = [.33,.61]
    g = [inv(complex(e-pole[i,k],rule.step*rule.y))
         for i in 1:3, e in grid, k in 1:2]
    f(x) = LT._contour_fermi((x-.006)/.045)
    rate = [1.01+cos(4*e+i-k) for i in 1:3, e in grid, k in 1:2]
    l = rate .* reshape(f.(grid),1,:,1)
    p = rate .* reshape(LT._contour_fermi.((.006 .- grid) ./ .045),1,:,1)
    before = deepcopy((g,l,p,weights))
    out = m(g,l,p,rule,weights;tests=(f,x->x,x->1.))
    want = f.(pole) .* weights'
    @test out.status===:conditional && out.reason===:ok
    @test out.physical_validation===:pending
    @test out.method===:gaussian_cells
    @test out.number ≈ sum(want) atol=1e-10
    @test out.profile ≈ vec(sum(want;dims=2)) atol=1e-10
    @test out.by_ring ≈ want atol=1e-10
    @test out.cubic_L1 < 1e-10 < out.linear_L1
    @test out.control[1] ≈ want atol=1e-10
    @test out.control[2] ≈ pole.*weights' atol=1e-10
    @test out.control[3] ≈ ones(3,2).*weights' atol=1e-10
    @test sum(out.counts)==6*(rule.length-2out.guard)
    twice = m(g,l,p,rule,2weights;sigma=3.,order=9,phase=.5)
    @test twice.by_ring ≈ 2want atol=1e-10
    @test isempty(twice.control)
    @test (g,l,p,weights)==before
    bad = m(-g,l,p,rule,weights)
    @test bad.status===:unresolved && bad.reason===:moments && bad.negative>2.
    @test_throws ArgumentError m(g,l,p,rule,[.2,0.])
    @test_throws ArgumentError m(g,l,p,rule,[.2,Inf])
    @test_throws ArgumentError m(g,l,p,(;rule...,step=0.),weights)
    @test_throws ArgumentError m(g,l,p,(;rule...,phase=1.),weights)
    @test_throws ArgumentError m(g,l,p,rule,weights;tests=(x->NaN,))
    @test_throws ArgumentError m(g,l,p,rule,weights;tests=[f])
    @test_throws DimensionMismatch m(g,l,p,rule,[.33])
    @test_throws DimensionMismatch m(g,l,p[:,2:end,:],rule,weights)
    @test_throws DimensionMismatch m(g,l,p,(;rule...,length=383),weights)
    @test_throws ArgumentError m(g,-l,p,rule,weights)
    @test_throws ArgumentError m(g,l,zero(p),rule,weights)
    @test_throws ArgumentError m(g.*NaN,l,p,rule,weights)
end

end
