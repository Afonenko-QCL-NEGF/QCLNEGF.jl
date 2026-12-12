module LinkedSheetProfilesTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Donor sheet carries the specified dose and first moment" begin
    p,n,s = reference_parameters(),baseline_numerics(),ScaleSystem()
    g = build_grids(p,n,s)
    z = 22.7u"nm"
    profiles = LT.linked_sheet_profiles(p,n,s,g,z)
    q = profiles.Nᴰ.*g.wˣ
    @test count(>(0),q) == 2
    @test sum(q) ≈ scaled_value(QCLNEGF.ionized_sheet_density(p),s,:sheet_density) rtol=1e-14
    @test dot(g.x,q)/sum(q) ≈ scaled_value(z,s,:length) rtol=1e-14
    environment = (;profiles,grids=g,scales=s)
    electrons = fill(sum(q)/sum(g.wˣ),n.N_z)
    trial,_,_,_ = solve_periodic_poisson(profiles,g,s,electrons)
    @test LT._thermal_gauss_passed(LT._thermal_gauss(environment,trial,electrons.*g.wˣ))
    @test !LT._thermal_gauss_passed(LT._thermal_gauss(environment,0.99999trial,electrons.*g.wˣ))
    @test_throws ArgumentError LT.linked_sheet_profiles(p,n,s,g,-z)
    @test_throws ArgumentError LT.linked_sheet_profiles(p,n,s,g,1.0u"nm")
    bad = deepcopy(g)
    bad.x[1] += 1e-7
    @test_throws ArgumentError LT.linked_sheet_profiles(p,n,s,bad,z)
end
end
