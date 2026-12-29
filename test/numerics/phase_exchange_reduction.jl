module TestPhaseExchangeReduction
using LinearAlgebra, Test
include("../support/phase_exchange_probe.jl")
using .PhaseExchangeProbe: reduce_exchange

@testset "Профили и притоки в малой задаче заполнения" begin
    # В каждой фазе единственная полоса ёмкости S. Все скорости
    # одинаковы. При J=0 заполнение пропорционально S, независимо от старта.
    L = [.1,.4,.15]
    P = [.6,.5,.75]
    S = L+P
    R = zeros(3,3,2,2)
    for (i,u) in enumerate((L,P)), (j,v) in enumerate((L,P))
        R[:,:,i,j] .= u*v'
    end
    r = reduce_exchange(L,P,R)
    @test r.status=="verified"
    @test r.z ≈ S/sum(S)
    @test r.z ≈ L.*r.occupied + P.*r.added
    @test r.final_flow < 1.e-12
    @test 0 <= r.factor < 1
    @test r.m > 0 && minimum(r.sv)>0
    @test any(r.added .> 0) && any(r.occupied .< 1)
    @test reduce_exchange(.1L,.1P,R).status=="capacity"
    @test reduce_exchange(L,P,zero(R)).status=="zero_lower_bound"
    @test reduce_exchange(L,P,R;steps=0).status=="budget"
    # Независимый контроль ориентации матриц на двух фазах.
    a,b = [.2,.7],[.8,.3]
    R2 = zeros(2,2,2,2)
    for (i,u) in enumerate((a,b)), (j,v) in enumerate((a,b))
        R2[:,:,i,j] .= (u*v') .* [0. 4.; 1. 0.]
    end
    r2 = reduce_exchange(a,b,R2)
    @test r2.status=="verified"
    @test r2.z ≈ [1/3,2/3]
    @test norm(r2.z-[1/3,2/3],1) <= r2.error+2.e-15
end
end
