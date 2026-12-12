module TestUnconstrainedEquilibrium
include("../support/common.jl")
const N = QCLNEGF.QCLNumerics

@testset "Uncorrected number, equilibrium current and raw production Keldysh map" begin
    A = 500.0 # 0.05 A/cm², 5% of the 1 A/cm² diagnostic scale
    t = SolverTolerances(equilibrium_current_A_m2 = A)
    @test_throws ArgumentError SolverOptions(
        tolerances = SolverTolerances(equilibrium_current_A_m2 = -1),
    )
    @test_throws ArgumentError algorithm_impact(
        AlgorithmOptions(solver_backend = :educational, occupation_normalization = :unconstrained),
    )
    physical = reference_parameters(V_period = 0u"mV")
    numerical, scales = tutorial_numerics(), ScaleSystem()
    grid = build_grids(physical, numerical, scales)
    edges = [0.; cumsum(ustrip.(u"m", getproperty.(physical.layers, :d)) ./ scales.L₀_m)]
    interfaces = ustrip.(u"m", physical.interfaces) ./ scales.L₀_m
    tol = 16eps(Float64)*last(edges)
    faces = [grid.x .- grid.wˣ/2; last(grid.x)+last(grid.wˣ)/2]
    all(diff(faces) .> 0) && maximum(abs, interfaces - edges[1:4]) <= tol &&
        all(abs.(faces[2:end] - (grid.x + grid.wˣ/2)) .<= tol) &&
        all(z -> count(abs.(faces .- z) .<= tol) == 1, [edges; interfaces]) ||
        error("layer/grid face check failed")
    scattering = ScatteringOptions(
        LO = false, acoustic = true, impurity = false, IFR = false, alloy = false,
    )
    problem = build_problem(; physical, numerical, scales, scattering)
    @test N._current_change(problem, 1e-8, -1e-8, t) < t.r_obs
    @test N._current_change(problem, 0., nothing, t) == Inf
    @test N._current_change(problem, 2A, 2A, t) > t.r_obs
    @test N._current_change(problem, 0.9A, -0.9A, t) > t.r_obs
    @test N._current_change(problem, 1e-8, -1e-8, SolverTolerances()) == 2.
    biased = retarget_problem(problem; V_period = 1u"mV")
    @test N._current_change(biased, 1e-8, -1e-8, t) == 2.
    @test N._current_change(biased, 2A, 2A, t) == 0.
    J0 = ustrip(u"A/m^2", problem.scales.J₀)
    @test N._current_continuity(problem, 2A/J0, -2A/J0, t) > t.r_J
    @test N._current_continuity(problem, A/(8J0), A/(8J0), t) < t.r_J

    algorithms = AlgorithmOptions(embedding = :periodic_surface, occupation_normalization = :unconstrained)
    options = SolverOptions(max_scba = 1, max_poisson = 1, tolerances = t)
    production_options = ProductionOptions(; algorithms, worker_count = 2)
    solution = solve_production(problem; options, production_options)
    row = only(solution.scba.history)
    @test !solution.converged
    @test row.normalized_charge ≈ row.raw_charge rtol=2e-13
    @test row.r_λ ≈ abs(row.raw_charge/row.target_charge - 1) rtol=2e-13
    @test row.r_λ > t.r_λ
    @test solution.report.metrics[:r_λ] ≈ row.r_λ rtol=2e-13
    marker = row.physical_markers
    @test (marker.occupied_fraction_a, marker.empty_fraction_c) == (1., 0.)
    @test max(marker.relative_correction_Gn, marker.relative_correction_Gp) < 1e-13
    @test marker.fdt_raw_seed_mu < 1e-10
    @test marker.fdt_normalized_seed_mu ≈ marker.fdt_raw_seed_mu atol=1e-13
    metrics = solution_scientific_assessment(solution)["metrics"]
    @test metrics["r_λ"]["status"] == "fail"
    @test metrics["equilibrium_max_current_A_m2"]["units"] == "A/m^2"
    @test metrics["equilibrium_max_current_A_m2"]["threshold"] == A
    @test metrics["r_Jchange"]["denominator_floor"]["value"] == A/t.r_obs
    @test metrics["r_J"]["denominator_floor"]["value"] ≈ A/J0/t.r_J
    @test solution.report.metrics[:equilibrium_max_current_A_m2] < A
    @info "Diagnostic raw step" row.J row.r_λ marker.fdt_raw_seed_mu solution.report.metrics[:equilibrium_max_current_A_m2]
end
end
