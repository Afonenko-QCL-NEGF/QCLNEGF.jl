module KernelValidationCoverage
include("../support/common.jl")
const N = QCLNEGF.QCLNumerics

@testset "Actual angular sample, omitted checks and rejected lookup tables" begin
    p = reference_parameters()
    t = tutorial_numerics()
    changes = (; N_z = 24, N_b = 1, N_E = 9, N_k = 4, N_qz = 9, N_φ = 4)
    n = NumericalParameters(; (
        k=>get(changes, k, getfield(t, k)) for k in fieldnames(NumericalParameters)
    )...)
    s = ScaleSystem()
    g = build_grids(p, n, s)
    options(pairs, strict = false) = ProductionKernelOptions(
        initial_lookup_nodes = 3, maximum_lookup_nodes = 3, relative_tolerance = 1e-14,
        angular_validation_pairs = pairs, strict = strict,
    )
    @test N._selected_momentum_pairs(4, 3) == [(1, 4), (2, 2), (4, 4)]
    @test length(N._selected_momentum_pairs(1, 9)) == 1
    calls = Ref(0)
    evaluate(q) = (calls[] += 1; fill(ComplexF64(1 + q^2), 1, 1, 1, 1))
    for (requested, checked, status) in
        ((0, 0, :not_requested), (12, 12, :measured), (40, 16, :limited_by_grid))
        calls[] = 0
        K, d = N._tabulated_angular_kernel(:impurity, evaluate, g, 1, options(requested))
        @test size(K) == (4, 4, 1, 1, 1, 1)
        @test !d.accepted && d.used_rejected_table
        @test d.direct_q_evaluations == calls[]
        @test d.lookup_nodes_scaled == [0.0, maximum(g.κ)/2, 2maximum(g.κ)]
        @test d.angular_validation_status === status
        @test d.angular_validation_pairs_requested == requested
        @test d.angular_validation_pairs_checked == checked == length(d.angular_validation_indices)
        @test allunique(d.angular_validation_indices)
        @test !d.angular_quadrature_checked
        if checked > 0
            # The exact angular mean of 1 + q² on the full uniform angle mesh.
            exact = [1 + g.κ[m]^2 + g.κ[mp]^2 for (m, mp) in d.angular_validation_indices]
            actual = [K[m, mp, 1, 1, 1, 1] for (m, mp) in d.angular_validation_indices]
            @test d.sampled_angular_relative_residual ≈ maximum(abs, actual - exact) / maximum(exact)
        end
    end
    @test_throws ErrorException N._tabulated_angular_kernel(:impurity, evaluate, g, 1, options(12, true))
    algorithms = AlgorithmOptions(localization = :none, kernel_build = :tabulated)
    built = build_problem_production(;
        physical = p, numerical = n, scales = s, validate_static = false,
        scattering = ScatteringOptions(LO=false, acoustic=false, impurity=true, IFR=false, alloy=false),
        production_options = ProductionOptions(; algorithms, worker_count = 1),
        kernel_options = options(0),
    )
    evidence = model_capabilities(built.problem, algorithms)["kernel_checks"]
    record = evidence["channels"]["impurity"]
    @test record["used_rejected_table"] && !evidence["all_accepted"]
    @test record["angular_validation_pairs_checked"] == 0
    @test record["angular_validation_status"] == "not_requested"
    @test isnothing(record["sampled_angular_relative_residual"])
    @test !record["lookup_strict"]
    @test record["lookup_relative_tolerance"] == options(0).relative_tolerance
    @test record["lookup_angles_rad"] == built.problem.grids.φ
    @test length(record["residual_history"]) == length(record["node_history"]) == 1
    @test record["lookup_nodes_scaled"] == built.kernel_diagnostics.mechanisms[:impurity].lookup_nodes_scaled
    moved = retarget_problem(built.problem; V_period = 1u"mV", validate_static = false)
    @test model_capabilities(moved, algorithms)["kernel_checks"] == evidence
    usage = model_capabilities(moved, algorithms)["parameter_applicability"]
    @test usage["elastic_retarded"] && usage["hilbert"]
    @test !usage["screening_temperature_K"] && !usage["screening_mass_ratio"]
    @test !usage["lo_decay_ps"] && !usage["lo_fixed_occupation"]
    @test !usage["embedding_periods"]

    rank_options = AlgorithmOptions(;
        localization = :none, kernel_build = :tabulated, contraction = :low_rank,
        hilbert = :direct, embedding = :finite_chain, transverse_momentum = :averaged,
    )
    rank_cache = build_production_cache(built.problem; options = ProductionOptions(
        algorithms = rank_options, worker_count = 1))
    rank_record = N._contraction_context(rank_cache)["impurity"]
    @test rank_record["method"] == "low_rank"
    @test rank_record["low_rank_parameters_applied"]
    @test rank_record["rank"] == n.N_k
    @test rank_record["relative_frobenius_residual"] == 0
    capabilities = model_capabilities(built.problem, rank_options)
    @test capabilities["parameter_applicability"]["embedding_periods"]
    @test capabilities["scattering_self_energy_averaged_over_k"]

    ee = ElectronElectronOptions(;
        mode = :sppa_single_q, screening_dimension = 2,
        transfer_wavenumber = 0.1u"nm^-1", electron_temperature = 70u"K",
        effective_mass_ratio = 0.067, carrier_density = 4.5e14u"m^-2",
        include_exchange = true,
    )
    models = PhysicalModelOptions(;
        screening = :density_temperature, screening_temperature_K = 70,
        screening_mass_ratio = 0.067, lo_population = :fixed_occupation,
        lo_fixed_occupation = 0.5, lo_decay_ps = 10, lo_mode_density_per_m3 = 1e30,
        electron_electron = ee,
    )
    mixed = build_problem(;
        physical = reference_parameters(Tᴸ = 70u"K"), numerical = n,
        localization = :none, validate_static = false, physical_models = models,
        scattering = ScatteringOptions(LO=true, acoustic=true, impurity=false, IFR=false, alloy=false),
    )
    approx = AlgorithmOptions(;
        localization = :none, kernel_build = :direct, hilbert = :direct,
        contraction = :low_rank, retarded_real_part = :drop,
    )
    capabilities = model_capabilities(mixed, approx)
    usage = capabilities["parameter_applicability"]
    @test !usage["hilbert"] && !usage["elastic_retarded"]
    @test usage["screening_temperature_K"] && usage["screening_mass_ratio"]
    @test usage["lo_fixed_occupation"] && !usage["lo_decay_ps"] && !usage["lo_mode_density_per_m3"]
    @test capabilities["sppa_exchange_retained"]
    mixed_options = ProductionOptions(algorithms = approx, worker_count = 1)
    context = N._contraction_context(build_production_cache(mixed; options = mixed_options))
    @test context["electron_electron"]["method"] == "sppa_local"
    @test context["acoustic"]["method"] == "momentum_independent"
    for channel in ("acoustic", "electron_electron")
        @test !context[channel]["low_rank_parameters_applied"]
        @test isnothing(context[channel]["rank"])
        @test isnothing(context[channel]["relative_frobenius_residual"])
    end
end
end
