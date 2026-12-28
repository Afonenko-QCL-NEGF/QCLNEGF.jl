function _adaptive_kernel_options(problem, production_options, kernel_options)
    _check_production_problem(problem, production_options; rebuild = true)
    recipe = problem.kernels.assembly_options
    original = recipe === nothing ? ProductionKernelOptions() : ProductionKernelOptions(; recipe...)
    if kernel_options === nothing
        kernel_options = original
    elseif kernel_options != original
        throw(ArgumentError("energy adaptation requires the original kernel assembly options"))
    end
    return kernel_options
end

# Record the actual assembly of this domain. An uninstrumented input can have
# the same declared recipe as its rebuild and still lack recorded checks.
function _adaptive_kernel_record(problem, algorithms, kernel_options)
    kernels = problem.kernels
    recipe = kernels.assembly_options
    settings = recipe === nothing ? nothing : Dict{String,Any}(
        String(name) => (value isa Tuple ? collect(value) : value)
        for (name, value) in pairs(recipe)
    )
    return Dict{String,Any}(
        "kernel_build"=>String(kernels.kernel_build),
        "assembly_options"=>settings,
        "kernel_checks"=>deepcopy(kernels.assembly_checks),
        "scattering_plan_evidence_class"=>recipe === nothing ? nothing :
            String(scattering_evidence_class(scattering_numerical_plan(algorithms, kernel_options))),
    )
end

"""Выбрать более широкие границы энергетического окна без увеличения шага ΔE."""
function _adapted_energy_parameters(
    problem::NEGFProblem,
    coverage::RepresentationCoverage,
    policy::DomainAdaptationPolicy;
    measured_failure::Bool = false,
)
    n = expand_energy_window(problem, coverage; maximum_nodes = policy.maximum_energy_nodes)
    measured_failure || return n
    width = problem.numerical.E_max-problem.numerical.E_min
    lower = min(n.E_min, problem.numerical.E_min-policy.growth_fraction*width/2)
    upper = max(n.E_max, problem.numerical.E_max+policy.growth_fraction*width/2)
    step = (problem.numerical.E_max-problem.numerical.E_min)/(problem.numerical.N_E-1)
    nodes = ceil(Int, ustrip(Unitful.NoUnits, (upper-lower)/step))+1
    nodes <= policy.maximum_energy_nodes || throw(
        ArgumentError(
            "measured spectral tails require more energy nodes than the declared adaptation budget",
        ),
    )
    return NumericalParameters(;
        (
            name=>(
                name===:E_min ? lower :
                name===:E_max ? upper : name===:N_E ? nodes : getfield(n, name)
            ) for name in fieldnames(NumericalParameters)
        )...,
    )
end

"""
    solve_adaptive_production(problem; domain_adaptation, kernel_options, ...)

Выполнить ограниченное расширение энергетического окна без увеличения шага.
Для каждой новой области заново строятся проекции базиса, ядра и кэш.
Расчёт на расширенной области начинается с нового начального состояния.
Перед решением о расширении сохранённые состояния передаются в
`observation_sink`. Итог включает метрики, идентификаторы и фактические затраты
для каждой области. В строке `revisions` и в промежуточной контрольной
точке `kernel_assembly` описывает ядра именно данной области.
Политика меняет только энергию. О недостаточном
разрешении по импульсу или базису сообщается отдельно.
"""
function solve_adaptive_production(
    problem::NEGFProblem;
    domain_adaptation::DomainAdaptationPolicy = DomainAdaptationPolicy(),
    options::SolverOptions = reference_production_solver_options(),
    production_options::ProductionOptions = _default_production_options(problem),
    kernel_options::Union{Nothing,ProductionKernelOptions} = nothing,
    observation_sink::Union{Nothing,Function} = nothing,
    checkpoint_sink::Union{Nothing,Function} = nothing,
    history_observer::Union{Nothing,Function} = nothing,
    cache::Union{Nothing,ProductionCache} = nothing,
    initial_Uᴴ::Union{Nothing,AbstractVector{<:Real}} = nothing,
    initial_scba::Union{Nothing,SCBAResult} = nothing,
    consume_initial::Bool = false,
    initial_outer_history::Vector{OuterIteration} = OuterIteration[],
    initial_warnings::Vector{Dict{String,Any}} = Dict{String,Any}[],
    resume_scba::Bool = false,
    resume_outer::Bool = false,
    initial_poisson_streak::Union{Nothing,Int} = nothing,
    initial_adaptation = nothing,
)
    domain_adaptation.mode === :none && return _solve_production(
        problem;
        options,
        production_options,
        observation_sink,
        checkpoint_sink,
        cache,
        initial_Uᴴ,
        initial_scba = let state = initial_scba
            initial_scba = nothing
            state
        end,
        consume_initial,
        initial_outer_history,
        initial_warnings,
        resume_scba,
        resume_outer,
        initial_poisson_streak,
        history_observer,
    )
    kernel_options = _adaptive_kernel_options(problem, production_options, kernel_options)
    revisions =
        initial_adaptation===nothing ? Dict{String,Any}[] :
        Dict{String,Any}[Dict{String,Any}(r) for r in initial_adaptation["revisions"]]
    current = problem
    expansions = initial_adaptation===nothing ? 0 : Int(initial_adaptation["expansions"])
    first_resumed_domain = expansions
    function annotated_sink(sink, assembly)
        sink===nothing && return nothing
        return function (state, analysis)
            state.observables[:adaptation_checkpoint]=Dict(
                "expansions"=>expansions,
                "revisions"=>deepcopy(revisions),
                "kernel_assembly"=>deepcopy(assembly),
                "policy"=>_restart_contract_value(domain_adaptation),
            )
            return sink(state, analysis)
        end
    end
    latest = nothing
    while true
        assembly = _adaptive_kernel_record(current, production_options.algorithms, kernel_options)
        estimate = representation_coverage(
            current;
            hartree = expansions==0 && initial_Uᴴ !== nothing ? initial_Uᴴ :
                      zeros(current.numerical.N_z),
        )
        # Estimate-driven preflight expansion consumes the same explicit budget
        # as subsequent measured-tail expansion, without an unnecessary solve.
        if !estimate.covered &&
           expansions < domain_adaptation.maximum_expansions &&
           !(initial_scba!==nothing && expansions==first_resumed_domain)
            numerical = _adapted_energy_parameters(current, estimate, domain_adaptation)
            push!(
                revisions,
                Dict(
                    "revision"=>expansions,
                    "source"=>"preflight_estimate",
                    "kernel_assembly"=>assembly,
                    "discretization_id"=>estimate.discretization_id,
                    "basis_id"=>estimate.basis_id,
                    "E_min_eV"=>_electronvolts(current.numerical.E_min),
                    "E_max_eV"=>_electronvolts(current.numerical.E_max),
                    "NE"=>current.numerical.N_E,
                    "required_min_scaled"=>estimate.required_min,
                    "required_max_scaled"=>estimate.required_max,
                    "reason"=>"Hamiltonian spectrum and shift margin exceed current domain",
                    "seed_transfer"=>"none; no state solved",
                ),
            )
        else
            started = time_ns()
            latest = _solve_production(
                current;
                options,
                production_options,
                history_observer,
                observation_sink,
                checkpoint_sink = annotated_sink(checkpoint_sink, assembly),
                cache = expansions==first_resumed_domain ? cache : nothing,
                initial_Uᴴ = expansions==first_resumed_domain ? initial_Uᴴ : nothing,
                initial_scba = let state =
                        expansions==first_resumed_domain ? initial_scba : nothing
                    initial_scba = nothing
                    state
                end,
                consume_initial = expansions==first_resumed_domain && consume_initial,
                initial_outer_history = expansions==first_resumed_domain ?
                                        initial_outer_history : OuterIteration[],
                initial_warnings = expansions==first_resumed_domain ? initial_warnings :
                                   Dict{String,Any}[],
                resume_scba = expansions==first_resumed_domain && resume_scba,
                resume_outer = expansions==first_resumed_domain && resume_outer,
                initial_poisson_streak = expansions==first_resumed_domain ?
                                         initial_poisson_streak : nothing,
            )
            initial_scba = nothing
            measured = measured_representation_coverage(current, latest.scba, latest.Uᴴ; options)
            estimate = measured.estimate
            energy_bad =
                maximum((
                    measured.tails.tail_low,
                    measured.tails.tail_high,
                    measured.tails.edge_gamma,
                    measured.tails.edge_spectral,
                )) > domain_adaptation.tail_threshold
            momentum_bad = measured.tails.tail_k > domain_adaptation.tail_threshold
            push!(
                revisions,
                Dict(
                    "revision"=>expansions,
                    "source"=>"measured_state",
                    "kernel_assembly"=>assembly,
                    "energy_window_fraction"=>options.energy_tail_window_fraction,
                    "momentum_window_fraction"=>options.momentum_tail_window_fraction,
                    "discretization_id"=>estimate.discretization_id,
                    "basis_id"=>estimate.basis_id,
                    "hartree_id"=>estimate.hartree_id,
                    "E_min_eV"=>_electronvolts(current.numerical.E_min),
                    "E_max_eV"=>_electronvolts(current.numerical.E_max),
                    "NE"=>current.numerical.N_E,
                    "seconds"=>(time_ns()-started)/1e9,
                    "status"=>String(latest.status),
                    "strict_accepted"=>latest.converged,
                    "metrics"=>copy(latest.report.metrics),
                    "current_A_per_m2"=>ustrip(
                        u"A/m^2",
                        latest.observables[:electron_flow_current],
                    ),
                    "momentum_tail_unresolved"=>momentum_bad,
                    "seed_transfer"=>"cold rebuild",
                    "reason"=>energy_bad ?
                              "measured energy tails exceed declared threshold" :
                              "energy coverage measured",
                ),
            )
            if (!energy_bad && estimate.covered) ||
               expansions >= domain_adaptation.maximum_expansions ||
               latest.scba.quality===:invalid
                latest.observables[:domain_adaptation] = Dict(
                    "policy"=>_restart_contract_value(domain_adaptation),
                    "revisions"=>revisions,
                    "expansions"=>expansions,
                    "maximum_solver_executions"=>domain_adaptation.maximum_expansions+1,
                    "energy_coverage_met"=>(!energy_bad && estimate.covered),
                    "transfer"=>"cold_seed; no interpolation or exact restart",
                )
                if energy_bad || !estimate.covered
                    push!(
                        latest.observables[:warnings],
                        Dict{String,Any}(
                            "code"=>"DOMAIN_ADAPTATION_BOUNDED",
                            "scope"=>"point",
                            "message"=>"Declared domain expansion budget ended with unresolved energy coverage.",
                        ),
                    )
                end
                return latest
            end
            numerical = _adapted_energy_parameters(
                current,
                estimate,
                domain_adaptation;
                measured_failure = energy_bad,
            )
        end
        built = build_configured_scattering_problem(
            physical = current.physical,
            numerical = numerical,
            scales = current.scales,
            scattering = current.scattering,
            algorithms = production_options.algorithms,
            kernel_options = kernel_options,
            physical_models = current.models,
        )
        current = built.problem
        expansions += 1
    end
end
