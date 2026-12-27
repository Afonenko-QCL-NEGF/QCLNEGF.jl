module LinkedBDDFieldProbeTests
using Test
import QCLNEGF.LinkedTransport as LT

@testset "Независимые подстановки пары и потенциала при том же знаке поля" begin
    z = (;order=2,area_rule=:midpoint,area_stencil=7,limiter=:continuous,
         get=(name,j,k)->(name,j,k,0),U=[1.,-1.],mu=0.25)
    for shift in (-3,3)
        a = (;z...,drive_shift=shift,drive_boundary=:shared_paired,
             get=(name,j,k)->(name,j,k,1),U=[2.,-2.])
        for (role,s,u) in ((:pair,a,z),(:potential,z,a))
            b = LT.linked_bdd_field_probe(z,a,role)
            @test b.drive_shift===shift && b.drive_boundary===:shared_paired && b.mu===z.mu
            @test b.U==u.U && b.U!==u.U
            for key in (:fresh_n,:fresh_p)
                @test b.get(key,3,7)==s.get(key,3,7)
            end
        end
        for wrong in ((;drive_shift=0),(;drive_boundary=:window),(;mu=nextfloat(a.mu)),
                      (;order=4),(;area_stencil=5),(;area_rule=:gauss),(;limiter=:dyadic),
                      (;U=[1.]),(;U=[NaN,0.]),(;contour_charge=true),(;get=nothing))
            @test_throws ArgumentError LT.linked_bdd_field_probe(z,merge(a,wrong),:pair)
        end
        @test_throws ArgumentError LT.linked_bdd_field_probe(a,a,:pair)
        @test_throws ArgumentError LT.linked_bdd_field_probe(z,a,:both)
    end
end
end
