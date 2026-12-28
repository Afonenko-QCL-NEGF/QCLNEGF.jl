module ProductionReferenceParity
include("../support/common.jl")

function warm_fixture()
    base = tutorial_numerics()
    changes = (; N_z = 24, N_b = 1, N_E = 9, N_k = 2, N_φ = 4, N_qz = 9)
    numerical = NumericalParameters(; (
        k=>get(changes, k, getfield(base, k)) for k in fieldnames(NumericalParameters)
    )...)
    problem = build_problem(;
        numerical, localization = :none, validate_static = false,
        scattering = ScatteringOptions(LO=true, IFR=false, acoustic=false, impurity=false, alloy=false),
        physical_models = PhysicalModelOptions(lo_population = :rate_balance,
            lo_decay_ps = 1e-3, lo_mode_density_per_m3 = 1e30),
    )
    U = zeros(numerical.N_z)
    h = project_hamiltonians(problem, U)
    n = numerical
    shape = (n.N_E, n.N_k, 1, 1)
    # A finite, synthetic half-occupied bath with total capacity 4 times
    # the declared sheet number. No claim of a physical fixed point.
    target = QCLNEGF._scaled_physics(problem.physical, problem.scales).Nᴰ²ᴰ
    γ = number_functional(fill(1.0im, shape), problem.grids, problem.physical.g_s) / target
    σ = fill(-0.5im*γ, shape)
    for e in 1:n.N_E, m in 1:n.N_k
        σ[e, m, 1, 1] += problem.grids.ε[e] - h[m, 1, 1]
    end
    coupling = SelfEnergyFamily(σ, fill(0.5im*γ, shape), fill(-0.5im*γ, shape))
    empty = SelfEnergyFamily((zeros(ComplexF64, shape) for _ in 1:3)...)
    gr = fill(-2im/γ, shape)
    gl = fill(2im/γ, shape)
    green = GreenState(gr, gl, -gl, spectral_function(gr), ones(n.N_E, n.N_k), ones(n.N_E, n.N_k))
    state = SCBAResult(green, Dict(:LO=>empty), coupling, coupling, empty, SCBAIteration[],
        false, :fixture, :unresolved)
    return problem, state, U .+ 1e-4
end

@testset "Reference and production share the warm boundary and failed candidate observation" begin
    problem, initial, U = warm_fixture()
    options = SolverOptions(max_scba = 1)
    production_options = ProductionOptions(worker_count = 1, progress_every_scba = 0, algorithms = AlgorithmOptions(
        localization = :none, kernel_build = :direct, hilbert = :direct, energy_shift = :dense,
        contraction = :literal,
    ))
    reference = solve_scba(problem, U; options, initial)
    actual = solve_scba_production(problem, U; options, initial, production_options)
    usage = model_capabilities(problem, production_options.algorithms)["parameter_applicability"]
    @test usage["lo_decay_ps"] && usage["lo_mode_density_per_m3"] && !usage["lo_fixed_occupation"]
    @test reference.status === actual.status === :max_iterations
    for result in (reference, actual)
        @test only(result.history).r_population == only(result.history).r_Jchange == Inf
    end
    for field in (:Gᴿ, :Gˡ, :Gᵍ, :A)
        @test getfield(actual.green, field) ≈ getfield(reference.green, field) rtol=2e-12
    end
    for field in (:Σᴿ, :Σˡ, :Σᵍ)
        @test getfield(actual.scattering[:LO], field) == getfield(reference.scattering[:LO], field)
        @test getfield(actual.embedding, field) == getfield(reference.embedding, field)
    end
    for field in (:r_K, :r_Σ, :r_λ, :raw_charge, :normalized_charge)
        @test getfield(only(actual.history), field) ≈ getfield(only(reference.history), field) rtol=2e-12
    end
    direct = AlgorithmOptions(elastic_retarded = :direct_green, kernel_build = :direct,
        localization = :none)
    changed = SCBAResult(initial.green, initial.scattering, initial.embedding, initial.embedding_plus,
        initial.embedding_minus, SCBAIteration[], false, :fixture, :unresolved,
        QCLNEGF._solver_restart_contract(options, direct))
    @test_throws ArgumentError solve_scba(problem, U; options, initial = changed)
    @test_throws ArgumentError solve_scba_production(problem, U; options, initial = changed, production_options)

    research = SCBAResult(initial.green, initial.scattering, initial.embedding, initial.embedding_plus,
        initial.embedding_minus, SCBAIteration[], false, :research_continue, :unresolved)
    decision = (; converged = false, approximate = false, report = (; passed = false))
    @test QCLNEGF.QCLNumerics._outer_termination_status(
        research, false, decision, :max_poisson_iterations,
    ) === :outer_limit_with_warning
    for (available, requested) in ((true, true), (true, false), (false, true))
        metrics = Dict(:r_roundoff=>0.0)
        available && (metrics[:r_D_candidate] = 0.0)
        context = Dict{String,Any}()
        QCLNEGF.QCLNumerics._publish_roundoff_coverage!(
            Dict(:acceptance_measurement_context=>context), problem,
            ConvergenceReport(false, metrics, String[]), production_options.algorithms; requested,
        )
        @test context["hilbert_roundoff_requested"] === requested
        @test context["hilbert_roundoff_measured"] === (available && requested)
        @test context["hilbert_roundoff_channels"] == (available && requested ? ["LO"] : String[])
    end
    for (hilbert, pi_fft, measured, label) in (
        (:direct, false, true, "reverse_accumulation"),
        (:direct, false, false, "not_measured"),
        (:fft, false, true, "double_zero_padding"),
        (:product_integration, true, true, "double_zero_padding"),
        (:product_integration, false, true, "reverse_column_order"),
    )
        algorithms = AlgorithmOptions(; hilbert, localization = :none, kernel_build = :direct)
        metadata = Dict{Symbol,Any}(
            :restart_contract=>QCLNEGF._solver_restart_contract(options, algorithms),
            :acceptance_measurement_context=>Dict(
                "hilbert_roundoff_measured"=>measured, "product_integration_fft"=>pi_fft,
            ),
        )
        mock = NEGFSolution(problem, options, U, zeros(length(U)), actual, OuterIteration[], metadata,
            ConvergenceReport(false, Dict(:r_roundoff=>0.0), String[]), false, :fixture)
        record = solution_scientific_assessment(mock)["metrics"]["r_roundoff"]
        @test record["roundoff_comparison"] == label
        @test record["status"] == (measured ? "pass" : "not_measured")
        @test record["value"] === (measured ? 0.0 : nothing)
    end

    # Invalidate only the next LO candidate. The accepted bath still has
    # positive occupied and empty parts, so the failure follows Dyson.
    problem.kernels.K[:LO] .*= -1
    for run in (f -> solve_scba(problem, U; options, initial, history_observer = f),
                f -> solve_scba_production(problem, U; options, initial, production_options, history_observer = f))
        observed = SCBAIteration[]
        failed = @test_logs (:warn, r"SCBA") run(row -> push!(observed, row))
        @test failed.status === :invalid_candidate
        @test only(observed).ν == only(failed.history).ν == 1
        @test only(observed).r_K == only(observed).r_Σ == Inf
        @test only(observed).raw_charge == only(failed.history).raw_charge
    end
end
end
