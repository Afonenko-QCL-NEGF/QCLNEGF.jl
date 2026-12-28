function _algorithm_options_from_solution(solution::NEGFSolution)
    contract = get(solution.observables, :restart_contract, solution.scba.restart_contract)
    algorithms = _algorithm_options_from_contract(
        contract, solution.problem;
        elastic_retarded = Symbol(get(solution.observables, :elastic_retarded, "hilbert")),
    )
    context = get(solution.observables, :acceptance_measurement_context, nothing)
    if context !== nothing && haskey(context, "backend")
        context["backend"] == String(algorithms.solver_backend) ||
            throw(ArgumentError("saved solver backend differs from the measured execution"))
    end
    saved = solution.scba.restart_contract
    if saved !== nothing && saved != contract
        inner = _algorithm_options_from_contract(saved, solution.problem)
        if algorithms.solver_backend === :production
            inner == algorithms || throw(ArgumentError("saved production and SCBA algorithms differ"))
        elseif inner.solver_backend !== :educational || inner.elastic_retarded !== algorithms.elastic_retarded
            throw(ArgumentError("saved reference and SCBA closure differ"))
        end
    end
    return algorithms
end

function _algorithm_options_from_contract(contract, problem; elastic_retarded = :hilbert)
    contract === nothing && return _reference_algorithm_options(problem, elastic_retarded)
    raw = get(contract, "algorithms", nothing)
    raw isa AbstractDict ||
        throw(ArgumentError("saved solver algorithm identity is unavailable"))
    defaults = AlgorithmOptions()
    return AlgorithmOptions(;
        (
            name=>(
                name === :elastic_retarded ? Symbol(get(raw, String(name), "hilbert")) :
                getfield(defaults, name) isa Symbol ? Symbol(raw[String(name)]) :
                raw[String(name)]
            ) for name in fieldnames(AlgorithmOptions)
        )...,
    )
end

"""Построить выбранное сырое физическое отображение для независимого итогового аудита."""
function _audit_candidate_for_solution(solution::NEGFSolution)
    algorithms = _algorithm_options_from_solution(solution)
    algorithms.solver_backend === :educational &&
        return _reference_audit_candidate(
            solution.problem, solution.scba; elastic_retarded = algorithms.elastic_retarded,
        )
    return fresh_scba_map(
        solution.problem, solution.Uᴴ, solution.scba;
        production_options = ProductionOptions(; algorithms),
    )
end

"""
    certify_solution(solution; max_scba=2000, max_poisson=10, backend=nothing)

Запустить ограниченную проверку с сохранённого состояния. Дополнительный
лимит итераций выделяется отдельно. Приближённое завершение и ранняя
остановка по стагнации отключены. Пороги не слабее исходных. При неудаче
возвращаются данные с результатом научной проверки. Физическая модель
и дискретизация сохраняются. Используется тот же решатель, что и при
получении исходного состояния.
"""
function certify_solution(
    solution::NEGFSolution;
    max_scba::Integer = 2000,
    max_poisson::Integer = 10,
    backend::Union{Nothing,Symbol} = nothing,
    production_options::Union{Nothing,ProductionOptions} = nothing,
)
    max_scba > 0 && max_poisson > 0 ||
        throw(ArgumentError("certification budgets must be positive"))
    algorithms = _algorithm_options_from_solution(solution)
    backend = something(backend, algorithms.solver_backend)
    backend === algorithms.solver_backend ||
        throw(ArgumentError("certification backend differs from the published state"))
    base = SolverTolerances()
    previous = solution.options.tolerances
    tolerances = SolverTolerances(;
        (
            name=>(name === :equilibrium_current_A_m2 ? previous.equilibrium_current_A_m2 :
                   min(getfield(base, name), getfield(previous, name))) for
            name in fieldnames(SolverTolerances)
        )...,
    )
    old_policy = solution.options.convergence
    policy = ConvergencePolicy(;
        (
            name=>(
                name === :mode ? :strict_fail_fast :
                name === :diagnostic_quality ?
                DiagnosticQualityPolicy(enabled = false) :
                name === :stagnation_window ? 0 :
                name === :stagnation_relative_improvement ? 0.0 :
                getfield(old_policy, name)
            ) for name in fieldnames(ConvergencePolicy)
        )...,
    )
    old = solution.options
    options = SolverOptions(;
        (
            name=>(
                name === :max_scba ? Int(max_scba) :
                name === :max_poisson ? Int(max_poisson) :
                name === :tolerances ? tolerances :
                name === :convergence ? policy : getfield(old, name)
            ) for name in fieldnames(SolverOptions)
        )...,
    )
    if backend === :educational
        production_options === nothing ||
            throw(ArgumentError("educational certification cannot use production_options"))
        result = solve(
            solution.problem;
            options,
            initial_Uᴴ = solution.Uᴴ,
            initial_scba = solution.scba,
            elastic_retarded = algorithms.elastic_retarded,
        )
    else
        production =
            production_options === nothing ? ProductionOptions(algorithms = algorithms) :
            production_options
        _restart_contract_value(production.algorithms) ==
        _restart_contract_value(algorithms) || throw(
            ArgumentError(
                "certification algorithm identity differs from the published state",
            ),
        )
        result = _solve_production(
            solution.problem;
            options,
            production_options = production,
            initial_Uᴴ = solution.Uᴴ,
            initial_scba = solution.scba,
        )
    end
    result.observables[:certification] = Dict{String,Any}(
        "explicit"=>true,
        "backend"=>String(backend),
        "scope"=>"fixed_discretization",
        "grid_refined"=>false,
        "kernels_rebuilt"=>false,
        "max_scba"=>Int(max_scba),
        "max_poisson"=>Int(max_poisson),
        "source_status"=>String(solution.status),
        "passed"=>result.converged,
        "policy"=>"strict_fail_fast",
        "approximate_allowed"=>false,
    )
    return result
end
