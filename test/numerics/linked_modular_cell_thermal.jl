module LinkedModularCellThermalTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Тепловая проекция на симметричной мере" begin
    # Вклады двух фаз с равными весами. Оба корня воспроизводят число
    # при μ=0. В первом примере одинаковый след скрывает разный профиль.
    for A in ([.9 .1;.1 .9],fill(.5,2,2))
        centre = LT._modular_cell_thermal_fill([0.],sum(A;dims=2),1.,1.)
        nodes = LT._modular_cell_thermal_fill([-1.,1.],A,1.,1.)
        @test centre.mu≈nodes.mu atol=1e-14
        @test centre.number≈nodes.number atol=1e-14
        @test centre.profile≈[.5,.5]
        @test nodes.profile≈A*[1/(1+exp(-1)),1/(1+exp(1))]
        @test norm(nodes.profile-centre.profile,Inf)≈(A[1,1]>.8 ? .18484686290400393 : 0.) atol=1e-14
    end
end
end
