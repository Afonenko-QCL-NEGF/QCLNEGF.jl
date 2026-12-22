module LinkedAreaRuleTests
import QCLNEGF.LinkedTransport as LT
using Test
@testset "Позиции общей квадратуры для планирования" begin
    @test_throws ArgumentError LT.linked_bdd_causal_nodes(1)
    @test_throws ArgumentError LT.linked_bdd_causal_nodes(3.0)
    @test_throws ArgumentError LT.linked_bdd_causal_nodes(12)
    @test_throws ArgumentError LT.linked_bdd_causal_nodes(2;area_rule=:trapezoid)
    @test_throws ArgumentError LT.linked_bdd_causal_nodes(3;area_rule=:midpoint)
    for order in (2,4,6,8,12,16,24)
        u=LT.linked_bdd_causal_nodes(order;area_rule=:midpoint)
        @test length(u)==2order
        @test all(v->v.weight==1/(2order),u)
        @test [v.phase for v in u]≈collect(1-2order:2:2order-1)/(4order)
        @test abs(sum(v->v.weight*v.phase,u))<=1e-14
    end
    for order in (2,4,6,8)
        u=LT.linked_bdd_causal_nodes(order)
        @test length(u)==2order
        @test issorted([v.phase for v in u])
        @test all(v->abs(v.phase)<.5 && v.weight>0,u)
        @test sum(v->v.weight,u)≈1.
        @test sum(v->v.phase^2*v.weight,u)≈1/12
    end
end
end
