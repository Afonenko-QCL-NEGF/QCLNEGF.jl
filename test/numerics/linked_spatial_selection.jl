module LinkedSpatialSelectionTests

using LinearAlgebra, Test
import QCLNEGF.LinkedTransport as LT

@testset "Linked spatial indicator preserves material faces and distinguishes both signals" begin
    faces = [0.,1.,3.,4.,5.]
    interfaces = [0.,3.,5.]
    density_cm3 = [10. 200.; 30. 200.; 200. 1.; 200. 1.]
    current_A_cm2 = zeros(5,2)
    current_A_cm2[end,2] = 0.03
    probe = (;density_cm3,current_A_cm2)
    candidates = [[0.,0.5,1.,3.,4.,5.],
        [0.,0.5,1.,2.,3.,4.,4.5,5.],
        [0.,0.5,1.,2.,3.,3.5,4.,4.5,5.],
        [0.,0.5,1.,2.,3.,4.5,5.]]
    options = (;density_rtol=0.1,density_atol=1.,current_rtol=0.1,current_atol=0.005)
    chosen = LT.select_linked_spatial_target(faces,interfaces,probe,candidates;options...,max_cells=7)
    @test chosen.status === :candidate_covers_probes
    @test chosen.candidate_index == 2
    @test chosen.flagged_cells == chosen.selected_cells == [1,2,4]
    @test isempty(chosen.uncovered_cells)
    rounded = copy(candidates[2])
    rounded[3] = nextfloat(rounded[3])
    same_geometry = LT.select_linked_spatial_target(faces,interfaces,probe,[rounded];
        options...,max_cells=7)
    @test same_geometry.status === :candidate_covers_probes
    @test same_geometry.selected_cells == [1,2,4]
    @test chosen.density_tested == fill(true,4)
    # Analytic slopes from two known cell averages inside the first layer.
    # A discontinuity across its right interface must not mark cell 3.
    @test chosen.probe_ratios.density[:,1] ≈ [5/3,10/3,0,0]
    @test chosen.probe_ratios.density[:,2] == zeros(4)
    @test chosen.probe_ratios.current[:,2] ≈ [0,0,0,0.03/(0.005+0.1*0.03)]
    @test collect(sort(keys(chosen.candidate_rejections))) == [3,4]
    partial = LT.select_linked_spatial_target(faces,interfaces,probe,candidates;options...,max_cells=5)
    @test partial.status === :partial_candidate
    @test partial.candidate_index == 1
    @test partial.uncovered_cells == [2,4]
    failure = LT.select_linked_spatial_target(faces,interfaces,probe,candidates;options...,max_cells=4)
    @test failure.status === :no_compatible_candidate
    @test isnothing(failure.candidate_index)
    @test failure.uncovered_cells == [1,2,4]
    singleton_probe = (;density_cm3,current_A_cm2=zeros(5,2))
    unmeasured = LT.select_linked_spatial_target(faces,faces,singleton_probe,candidates;
        options...,max_cells=7)
    @test unmeasured.status === :no_refinement_requested
    @test unmeasured.density_tested == fill(false,4)
    @test_throws ArgumentError LT.select_linked_spatial_target(faces,[0.,2.9,5.],probe,candidates;
        options...,max_cells=7)
end

@testset "Linked spatial probe reads raw matrix density in physical units" begin
    energy = [-1.,0.,1.]
    weights_e = [0.5,1.,0.5]
    weights_k = [2π]
    q = ComplexF64[1 im; im 1]/sqrt(2)
    modes = zeros(ComplexF64,6,3)
    modes[1,1] = modes[3,2] = modes[5,3] = 1
    lo = Matrix{Float64}(I,3,3)
    kernels = LT.LocalCollisionKernels(q,weights_k,zeros(2),zeros(2),zeros(1,2),
        zeros(1,1),zeros(ComplexF64,2,2,1,1),zeros(2,2,1,1),lo,lo,0.0)
    p = LT.LinkedProblem(energy,weights_e,weights_k,modes,1,[-1,0,1],0.2,1,
        zeros(ComplexF64,3,3,1),zeros(3,1),zeros(ComplexF64,2,2,1,5),kernels;
        spin_degeneracy=1,current_scale=1,density_scale=4,target_dimless=0.1)
    G_l = ComplexF64[2 im; -im 3]
    G_g = ComplexF64[0.5 0; 0 2]
    occupation = zeros(4,2,3,1)
    for e in 1:3
        LT.pack_hermitian!(view(occupation,:,1,e,1),e*G_l)
        LT.pack_hermitian!(view(occupation,:,2,e,1),e*G_g)
    end
    current = [1. 2.; 3. 4.; 5. 6.]
    result = (;projected=(;occupation),summary=Dict("projected_fresh"=>Dict(
        "raw_profile_A_cm2"=>current[:,1],"raw_greater_profile_A_cm2"=>current[:,2])))
    probe = LT.linked_spatial_probe(p,result,[0.,1.,3.])
    # Direct multiplication gives diagonal (3.5,1.5) and (1.25,1.25).
    # Integral of the energy factors is 4. Density scale is 4 cm⁻².
    @test probe.density_cm3 ≈ 1.6e8*[3.5 1.25; 0.75 0.625] rtol=1e-14
    @test sum([1e-7,2e-7].*probe.density_cm3;dims=1) ≈ [80. 40.]
    @test probe.current_A_cm2 == current
    seed = zeros(4,2,3,1,5)
    seed[1:2,1,:,1,1] .= 0.025
    seed[1:2,2,:,1,1] .= 0.05
    @test_throws DimensionMismatch LT.linked_spatial_probe(p,seed,[0.,1.];workers=1)
    incoming = LT.linked_spatial_probe(p,seed,[0.,1.,3.];workers=1,order=4)
    @test all(>(0),incoming.density_cm3[1,:])
    @test all(isapprox(0.;atol=1e-7),incoming.density_cm3[2,:])
    @test iszero(incoming.current_A_cm2)
    fixed = LT.linked_spatial_probe(p,seed,[0.,1.,3.];projector=LT.project_linked_uniform,workers=1)
    @test all(>(0),fixed.density_cm3[1,:])
    @test iszero(fixed.density_cm3[2,:])
    @test iszero(fixed.current_A_cm2)
    measured = LT.LinkedEnergyQuadrature(relative_tolerance=1e-4,kinetic_atol=1e-10,
        seam_atol=1e-10,max_depth=4)
    @test_throws ArgumentError LT.linked_spatial_probe(p,seed,[0.,1.,3.];
        projector=LT.project_linked_uniform,workers=1,quadrature=measured)
end

end
