module LinkedEquilibriumTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function thermal_chain(; temperature=0.1, phonon=0.2, voltage=0., bose=inv(expm1(phonon/temperature)))
    energy = collect(range(-1.,1.;length=81))
    pair = LT._thermal_transfers(energy,phonon)
    q = ones(ComplexF64,1,1)
    wk = [0.1]
    kernel = LT.LocalCollisionKernels(q,wk,[0.02],[0.005],ones(1,1),fill(0.005,1,1),
        fill(0.01+0im,1,1,1,1),fill(0.005,1,1,1,1),pair.plus,pair.minus,bose)
    modes = Matrix{ComplexF64}(I,3,3)
    h = reshape(ComplexF64[0.1 -0.07 0.;-0.07 0.1 -0.07;0. -0.07 0.1],3,3,1)
    return LT.LinkedProblem(energy,pair.weights,wk,modes,1,[-1,0,1],voltage,1,
        h,fill(-0.07,2,1),zeros(ComplexF64,1,1,1,5),kernel; spin_degeneracy=2,
        current_scale=1.,density_scale=1.,target_dimless=0.05)
end

@testset "One-measure FDT and genuinely free map" begin
    p = thermal_chain()
    @test LT._thermal_pair(50.,0.,1.)[1] > 0
    @test LT._thermal_pair(-50.,0.,1.)[2] > 0
    @test_throws ArgumentError LT._thermal_transfers(p.en,0.201)
    @test_throws ArgumentError LT._thermal_transfers([0.,0.1,0.2,0.4],0.2)
    @test_throws ArgumentError LT._thermal_number(p.en,ones(p.ne),0.1,1000.)
    args = (;thermal_energy=0.1,phonon_energy=0.2)
    controls = (;seed_broadening=0.05,tolerance=1e-8,max_dress=1,free_steps=2)
    @test_throws ArgumentError LT.linked_equilibrium(thermal_chain(;voltage=0.1);args...,controls...)
    @test_throws ArgumentError LT.linked_equilibrium(thermal_chain(;bose=0.);args...,controls...)
    recorded = zeros(p.ne,p.nk)
    mode_sink = (e,k,R,L,U,A) -> (recorded[e,k] = real(L[2,2]))
    out = LT.linked_equilibrium(p;args...,controls...,mode_sink)
    @test sum(recorded.*p.weights) ≈ out.free[end].raw_sheet_cm2 rtol=1e-13
    @test !out.dressed_converged
    @test out.last_dressed.number ≈ p.target_dimless rtol=1e-13
    @test maximum(out.construction.kms_relative) < 1e-12
    @test length(out.free)==2
    for report in out.free
        @test report.r_identity < 1e-12
        @test report.jump_backward < 1e-12
        @test report.r_lesser < 1e-12
        @test maximum(abs,report.current_A_cm2) < 1e-12
        @test maximum(abs,report.fresh.power_to_electrons_W_cm2) < 1e-12
        @test minimum(report.min_psd_relative_L_U_A) ≥ -1e-12
        @test report.closure_A_cm2 < 1e-12
    end
    @test out.free[1].r_number > 1e-8 # charge was not manually restored
    fixed = LT.linked_equilibrium(p;args...,controls...,max_dress=100,eta=0.05)
    @test fixed.dressed_converged
    @test maximum(fixed.free[end].r_sigma_R_L_U) < 1e-8
    @test fixed.free[end].r_K < 1e-8
    @test fixed.free[end].r_number < 1e-8
    @test fixed.free[end].r_lesser < 1e-12
    src = copy(fixed.source)
    # Transfer a fraction of holes to electrons, leaving Γ and R unchanged.
    @views src[:,1,:,:,1] .+= 0.01.*src[:,2,:,:,1]
    @views src[:,2,:,:,1] .*= 0.99
    bad = LT.linked_free_step(p,src;args...,chemical_potential=fixed.last_dressed.μ,eta=0.05)
    @test bad.report.r_lesser > 1e-4
    @test bad.report.used.kms_relative[1] > 1e-4
    @test maximum(bad.report.used.kms_relative[2:end]) < 1e-10
    @test bad.report.r_identity < 1e-12
    @test bad.report.closure_A_cm2 < 1e-12
end
end
