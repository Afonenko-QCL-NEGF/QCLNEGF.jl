module LinkedModularRadialSubdividedTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Деление кольца пополам по площади с удвоением порядка" begin
    for (a,b) in ((0.,1.),(3.0625,3.73625),(9.,25.)), order in (2,7,32)
        (;nodes,weights) = LT._modular_radial_subdivided(a,b,order)
        @test length(nodes)==length(weights)==4order
        @test all(>(0),diff(nodes)) && all(>(0),weights)
        @test abs(sum(weights)-1)<=2.e-13
        x = (nodes .- a)./(b-a)
        @test all(j->abs(sum(weights.*x.^j)-1/(j+1))<=2.e-13,0:4order-1)
        # Отдельные моменты исключают одно правило GL(4order) на всём кольце.
        for side in 0:1
            ii = (1:2order) .+ side*2order
            y = 2 .* x[ii] .- side
            @test 0<first(y)<last(y)<1
            @test all(j->abs(sum(weights[ii].*y.^j)-.5/(j+1))<=2.e-13,0:4order-1)
        end
    end
    for (lo,hi,n) in ((-1.,1.,2),(1.,1.,2),(1.,nextfloat(1.),4),
            (0.,Inf,8),(NaN,1.,8),(0.,1.,1),(0.,1.,33))
        @test_throws ArgumentError LT._modular_radial_subdivided(lo,hi,n)
    end
end

@testset "Обычная и составная опоры могут пропустить узкую линию" begin
    whole = LT._modular_radial_rule(0,1,ComplexF64[];order=8,method=:gauss,complete=false)
    split = LT._modular_radial_subdivided(0,1,4)
    width = 1.e-8
    area(c) = atan((1-c)/width)+atan(c/width)
    sample(g,c) = sum(g.weights.*width./((g.nodes .- c).^2 .+ width^2))
    for (hit,miss) in ((whole,split),(split,whole))
        c = hit.nodes[3]
        @test sample(hit,c)>10*area(c)
        @test sample(miss,c)<1.e-3*area(c)
    end
    # На самом стыке нет узлов ни у одной из двух опор.
    @test all(g->sample(g,.5)<1.e-3*area(.5),(whole,split))
end
end
