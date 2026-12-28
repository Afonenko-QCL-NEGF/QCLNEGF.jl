module DomainAdaptationContracts
include("../support/common.jl")

@testset "Declared energy expansion rebuilds operators with a bounded cold seed" begin
    @test_throws ArgumentError DomainAdaptationPolicy(mode = :shrink)
    @test_throws ArgumentError DomainAdaptationPolicy(maximum_energy_nodes = 2)
    base=tutorial_numerics()
    changes=(
        N_z = 25,
        N_b = 2,
        N_E = 17,
        N_k = 2,
        N_qz = 9,
        N_φ = 8,
        E_min = -0.1u"eV",
        E_max = 0.05u"eV",
    )
    n=NumericalParameters(;
        (
            field=>(
                hasproperty(changes, field) ? getproperty(changes, field) :
                getfield(base, field)
            ) for field in fieldnames(NumericalParameters)
        )...,
    )
    algorithms=AlgorithmOptions(
        energy_shift = :dense,
        hilbert = :direct,
        contraction = :dense_blas,
        kernel_build = :direct,
        localization = :none,
    )
    # Test domain rebuilding on an equilibrium problem with a physical bath.
    # Its LO linewidth gives the sampled Keldysh pair finite spectral capacity.
    p=reference_parameters(Tᴸ = 70u"K", V_period = 0u"mV")
    scattering=ScatteringOptions(
        LO = true,
        acoustic = false,
        impurity = false,
        IFR = false,
        alloy = false,
    )
    kernel_options=ProductionKernelOptions()
    built=build_configured_scattering_problem(
        physical = p,
        numerical = n,
        scales = ScaleSystem(),
        scattering = scattering,
        algorithms = algorithms,
        kernel_options = kernel_options,
    )
    source=built.problem
    original=representation_coverage(source)
    @test !original.covered
    events = SolverEvent[]
    requests = NamedTuple[]
    snapshots = NamedTuple[]
    production=ProductionOptions(
        algorithms = algorithms,
        parallel_backend = :blas,
        worker_count = 1,
        progress_every_scba = 0,
        progress_every_outer = 0,
        checkpoint_every_scba = 1,
        checkpoint_every_outer = 0,
        checkpoint_request = context -> begin
            push!(requests, context)
            context.stage === :scba && context.iteration == 1 ? :state_only : :none
        end,
        event_sink = event -> (push!(events, event); true),
        phase_timing = true,
    )
    policy=DomainAdaptationPolicy(
        mode = :expand_energy_window,
        maximum_expansions = 1,
        maximum_energy_nodes = 10_000,
        tail_threshold = 1e-6,
    )
    options = SolverOptions(max_scba = 2, max_poisson = 1,
        energy_tail_window_fraction = 0.2, momentum_tail_window_fraction = 0.25)
    result=solve_adaptive_production(
        source;
        domain_adaptation = policy,
        kernel_options,
        options,
        production_options = production,
        checkpoint_sink = (state, analysis) -> push!(snapshots, (;
            status = state.status, analysis,
            record = state.observables[:adaptation_checkpoint],
            checks = state.problem.kernels.assembly_checks,
        )),
    )
    @test result.problem.models == source.models
    @test result.problem.grids !== source.grids
    @test result.problem.kernels !== source.kernels
    @test representation_coverage(result.problem).discretization_id !=
          original.discretization_id
    @test result.problem.numerical.N_E > source.numerical.N_E
    @test maximum(diff(result.problem.grids.ε)) <= maximum(diff(source.grids.ε))*(1+1e-12)
    record=result.observables[:domain_adaptation]
    @test record["expansions"] == 1
    @test length(record["revisions"]) == 2
    @test record["revisions"][1]["source"] == "preflight_estimate"
    @test record["revisions"][2]["source"] == "measured_state"
    first_assembly, last_assembly = [r["kernel_assembly"] for r in record["revisions"]]
    @test first_assembly["kernel_checks"] == source.kernels.assembly_checks
    @test last_assembly["kernel_checks"] == result.problem.kernels.assembly_checks
    @test last_assembly["kernel_checks"] !== result.problem.kernels.assembly_checks
    @test first_assembly["kernel_checks"] !== last_assembly["kernel_checks"]
    @test first_assembly["kernel_checks"]["worst_measured_relative_residual"] ==
          built.kernel_diagnostics.worst_measured_relative_residual
    @test first_assembly["kernel_checks"]["channels"]["LO"]["lookup_nodes"] ==
          built.kernel_diagnostics.mechanisms[:LO].lookup_nodes
    @test last_assembly["scattering_plan_evidence_class"] == String(built.scattering_evidence_class)
    @test last_assembly["kernel_build"] == "direct"
    @test last_assembly["assembly_options"]["validation_fractions"] ==
          collect(kernel_options.validation_fractions)

    # Progress cadence only controls fallback logging. The event sink still
    # gets initialization, both steps and the width of every timed phase.
    progress = [e for e in events if e.action === :progress && e.stage === :scba]
    @test [e.iteration for e in progress] == [0, 1, 2]
    @test any(m -> m.name === :t_initialization, first(progress).metrics)
    phases = [e for e in events if e.action === :phase_begin]
    @test !isempty(phases)
    @test length(phases) == count(e -> e.action === :phase_end, events)
    @test all(e -> only(m.value for m in e.metrics if m.name === :task_width) == 1, phases)
    @test [r.iteration for r in requests if r.stage === :scba] == [1, 2]
    @test all(r -> r.outer_iteration == 1, requests)
    # The explicit veto on step 2 overrides cadence 1. The trial-domain
    # terminal callback remains independent of intermediate requests.
    @test [(s.status, s.analysis) for s in snapshots] ==
          [(:running_scba, false), (result.status, true)]
    for snapshot in snapshots
        @test snapshot.record["expansions"] == 1
        @test snapshot.record["revisions"] == record["revisions"][1:1]
        @test snapshot.record["kernel_assembly"] == last_assembly
        @test snapshot.record["kernel_assembly"]["kernel_checks"] !== snapshot.checks
    end
    coverage = result.observables[:representation_coverage]
    for (key, value) in (("energy_window_fraction", 0.2), ("momentum_window_fraction", 0.25))
        @test record["revisions"][2][key] == coverage[key] == value
    end
    for name in ("tail_low", "tail_high", "tail_k")
        @test coverage["tails"][name] == result.report.metrics[Symbol("r_", name)]
    end
    @test !result.converged
    @test_throws ArgumentError solve_adaptive_production(
        source;
        domain_adaptation = DomainAdaptationPolicy(
            mode = :expand_energy_window,
            maximum_energy_nodes = 3,
        ),
        kernel_options,
        options = SolverOptions(max_scba = 1, max_poisson = 1),
        production_options = production,
    )
end
end
