module LinkedAreaRuleTests
import QCLNEGF.LinkedTransport as LT
using Test
@testset "Позиции общей квадратуры для планирования" begin
    @test_throws ArgumentError LT.linked_bdd_causal_nodes(1)
    @test_throws ArgumentError LT.linked_bdd_causal_nodes(3.0)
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
