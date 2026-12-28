module ProductionRouteContracts
include("../support/common.jl")
const N = QCLNEGF.QCLNumerics

@testset "Tiny-energy FFT still requires equal steps" begin
    h = 2.0^-50
    Γ = reshape([0.0, 0.0, 1.0], 3, 1, 1, 1)
    ε, weights = [0.0, h, 2h], [h/2, h, h/2]
    @test fft_hilbert_transform(Γ, ε, weights) ≈ direct_hilbert_transform(Γ, ε, weights)
    @test_throws ArgumentError fft_hilbert_transform(
        Γ, [0.0, h, 3h], [h/2, 1.5h, h]; return_roundoff = true,
    )
    @test_throws ArgumentError N._uniform_energy_spacing([0.0, h, h])
    @test_throws ArgumentError N._uniform_energy_spacing([0.0, Inf])
    @test N._uniform_energy_spacing(range(-4.0, 20.0; length = 3073)) > 0
    @test_throws MethodError N._negative_part(ones(1, 1); floor = 1.0)
    @test algorithm_impact(
        AlgorithmOptions(kernel_build = :direct, occupation_normalization = :scalar_lesser),
    ) === :controlled_numerical
end

function small_grid()
    n = tutorial_numerics()
    changes = (; N_z = 36, N_b = 1, N_k = 3, N_φ = 8, N_E = 17, N_qz = 9)
    return NumericalParameters(; (
        k=>get(changes, k, getfield(n, k)) for k in fieldnames(NumericalParameters)
    )...)
end

@testset "Public construction and configured reconstruction use the same basis and IFR tensor" begin
    physical = reference_parameters(V_period = 25.0u"mV")
    scattering = ScatteringOptions(LO=false, IFR=true, acoustic=false, impurity=false, alloy=false)
    common = (; physical, numerical = small_grid(), scales = ScaleSystem(), scattering,
        kernel_options = ProductionKernelOptions(), validate_static = false)
    recipe(mode) = AlgorithmOptions(kernel_build = mode, localization = :none, hilbert = :direct)
    production(mode) = ProductionOptions(algorithms = recipe(mode), worker_count = 1)
    reference = build_configured_scattering_problem(; common..., algorithms = recipe(:adaptive_all_angles))
    adaptive = build_problem_production(; common..., production_options = production(:adaptive_all_angles))
    direct = build_problem_production(; common..., production_options = production(:direct))
    problem = adaptive.problem
    @test problem.basis.localization === :none
    @test problem.kernels.kernel_build === :adaptive_all_angles
    @test adaptive.kernel_diagnostics.mechanisms[:IFR].angular_quadrature_checked
    @test !direct.kernel_diagnostics.mechanisms[:IFR].angular_quadrature_checked
    effective(k) = k.K[:IFR] .* k.qᴷ[:IFR]
    @test effective(problem.kernels) == effective(reference.problem.kernels)
    @test effective(problem.kernels) != effective(direct.problem.kernels)
    @test build_problem_production(; common..., localization = :none).problem.basis.localization === :none
    @test_throws ArgumentError build_problem_production(;
        common..., localization = :pzp, production_options = production(:direct),
    )
    educational = ProductionOptions(algorithms = AlgorithmOptions(solver_backend = :educational))
    @test_throws ArgumentError build_problem_production(; common..., production_options = educational)
    @test_throws ArgumentError solve_production(problem; production_options = educational)
    @test_throws ArgumentError solve_production(problem; production_options = production(:direct))
    @test_throws ArgumentError solve_production(problem; production_options = ProductionOptions(
        algorithms = AlgorithmOptions(localization = :pzp, kernel_build = :adaptive_all_angles)))
    defaults = N._default_production_options(problem)
    @test defaults.algorithms.localization === :none
    @test defaults.algorithms.kernel_build === :adaptive_all_angles
    @test N._adaptive_kernel_options(problem, defaults, nothing) == common.kernel_options
    @test_throws ArgumentError N._adaptive_kernel_options(
        problem, defaults, ProductionKernelOptions(impurity_angular_tolerance = 1e-3),
    )

    @testset "The declared edge windows select the occupied node" begin
        n = problem.numerical
        U = zeros(n.N_z)
        shape = (n.N_E, n.N_k, 1, 1)
        gr = fill(-0.5im, shape)
        gl = zeros(ComplexF64, shape)
        gl[2, 2, 1, 1] = im
        green = GreenState(gr, gl, greater_green(gr, gl), spectral_function(gr),
            ones(n.N_E, n.N_k), ones(n.N_E, n.N_k))
        family = SelfEnergyFamily(zeros(ComplexF64, shape), zeros(ComplexF64, shape),
            zeros(ComplexF64, shape))
        options = SolverOptions(max_scba = 4,
            energy_tail_window_fraction = 0.2, momentum_tail_window_fraction = 0.5)
        contract = QCLNEGF._solver_restart_contract(options, defaults.algorithms)
        # A synthetic passing history tests replay before another Dyson step.
        history = SCBAIteration[
            SCBAIteration(i, 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1.,
                NaN, NaN, NaN, NaN, nothing, nothing) for i in 1:4
        ]
        state = SCBAResult(green, Dict(:IFR=>family), family, family, family, history,
            false, :restart, :unresolved, contract; restart_hartree = U, working_options = options)
        old = measured_representation_coverage(problem, state, U)
        @test old.tails.tail_low == old.tails.tail_k == 0
        measurement = measured_representation_coverage(problem, state, U; options)
        @test measurement.tails.tail_low == measurement.tails.tail_k == 1
        observables = Dict{Symbol,Any}()
        N._publish_model_diagnostics!(observables, problem, state, U, options)
        @test observables[:representation_coverage]["tails"]["tail_low"] == 1
        @test observables[:representation_coverage]["tails"]["tail_k"] == 1
        @test observables[:assembly]["kernel_build"] == "adaptive_all_angles"
        @test state.restart_hartree !== U
        terminal = solve_scba_production(
            problem, U; options, production_options = defaults, initial = state, resume_iterations = true,
        )
        @test terminal.converged
        @test terminal.green === state.green
        @test terminal.working_options == options
        U[1] = eps()
        @test_throws ArgumentError solve_scba_production(
            problem, U; options, production_options = defaults, initial = terminal, resume_iterations = true,
        )
    end

    @testset "Nearly equal shifts can select different boundary masks" begin
        ε = collect(0.0:0.25:1.0)
        δ = 0.25 + 2.0^-48
        @test build_shift_plan(ε, 0.25).valid[4]
        @test !build_shift_plan(ε, δ).valid[4]
        cache = build_production_cache(problem; options = production(:adaptive_all_angles))
        moved = retarget_problem(problem; V_period = (25.0 + 2.0^-42)*u"mV", validate_static = false)
        @test moved.kernels.kernel_build === problem.kernels.kernel_build
        fresh = retarget_production_cache(cache, moved)
        @test isapprox(cache.W̃₊ᴱᵖ.δ, fresh.W̃₊ᴱᵖ.δ; rtol = 256eps(Float64), atol = 0.0)
        @test_throws ArgumentError N._cache_shift_contract(cache, moved)
        @test isnothing(N._cache_shift_contract(fresh, moved))
    end
end
end
