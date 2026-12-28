"""
    ProductionKernelOptions

Настройки построения ядер рассеяния. Для LO-фононов и ионизованных примесей
ядра табулируются по радиальной величине передаваемого волнового вектора
и линейно интерполируются. Таблица уточняется до выполнения
`relative_tolerance` при прямой проверке вне узлов или до достижения
`maximum_lookup_nodes`.

`angular_validation_pairs` задаёт число различных упорядоченных пар колец
для сравнения интерполяции и прямой формулы на одних углах. Доступно
не более `N_k^2` пар. При нуле сравнений измерение пропускается.

`relative_tolerance` ограничивает три измеряемые величины: глобальную
масштабированную поэлементную ошибку, максимальную точечную ошибку нормы
блока и ошибку выбранных угловых средних. Режим `strict=true` отвергает
таблицу при нарушении любого из этих порогов. Для шероховатости, акустических
фононов и беспорядка сплава используются точные разделимые формулы,
которые не зависят от этого допуска.

См. [микроскопические ядра](@ref theory-kernels)
и [контролируемое построение ядер](@ref theory-production).
"""
Base.@kwdef struct ProductionKernelOptions
    initial_lookup_nodes::Int = 65
    maximum_lookup_nodes::Int = 513
    relative_tolerance::Float64 = 2e-4
    lookup_power::Float64 = 2.0
    validation_fractions::NTuple{3,Float64} = (0.25, 0.50, 0.75)
    angular_validation_pairs::Int = 3
    impurity_angular_tolerance::Float64 = 1e-5
    strict::Bool = true
    longitudinal_relative_tolerance::Union{Nothing,Float64} = nothing
end

"""
Результаты проверки сходимости для одного семейства микроскопических ядер.

Фактическое число пар содержит `angular_validation_pairs_checked`.
У таблиц `angular_validation_indices` хранит пары индексов с единицы,
`lookup_nodes_scaled` содержит финальные узлы в единицах обратной длины
масштабирования. При `angular_validation_status=:not_requested` числовой
ноль старой метрики не является измеренной ошибкой. Адаптивная угловая
квадратура проверяет все пары, отдельный список для неё не хранится.

См. [микроскопические ядра](@ref theory-kernels)
и [диагностику построения](@ref theory-production).
"""
struct KernelInterpolationDiagnostic
    mechanism::Symbol
    construction::Symbol
    lookup_nodes::Int
    direct_q_evaluations::Int
    sampled_global_relative_residual::Float64
    sampled_pointwise_relative_residual::Float64
    sampled_angular_relative_residual::Float64
    node_history::Vector{Int}
    residual_history::Vector{Float64}
    accepted::Bool
    angular_quadrature_checked::Bool
    angular_quadrature_relative_error::Union{Nothing,Float64}
    angular_validation_pairs_requested::Union{Nothing,Int}
    angular_validation_pairs_checked::Union{Nothing,Int}
    angular_validation_status::Symbol
    angular_validation_indices::Vector{Tuple{Int,Int}}
    lookup_nodes_scaled::Vector{Float64}
    used_rejected_table::Bool
end

# Preserve callers which supply the original twelve diagnostic fields.
function KernelInterpolationDiagnostic(
    mechanism, construction, nodes, evaluations, global_error, pointwise_error, angular_error,
    node_history, residual_history, accepted, quadrature_checked, quadrature_error;
    requested = nothing, checked = nothing, status = :not_recorded,
    indices = Tuple{Int,Int}[], grid = Float64[], used_rejected_table = false,
)
    return KernelInterpolationDiagnostic(
        mechanism, construction, nodes, evaluations, global_error, pointwise_error, angular_error,
        node_history, residual_history, accepted, quadrature_checked, quadrature_error,
        requested, checked, status, indices, grid, used_rejected_table,
    )
end

"""
Диагностика, возвращаемая вместе с оптимизированным [`KernelSet`](@ref).

См. [микроскопические ядра](@ref theory-kernels)
и [диагностику построения](@ref theory-production).
"""
struct ProductionKernelDiagnostics
    mechanisms::Dict{Symbol,KernelInterpolationDiagnostic}
    worst_measured_relative_residual::Float64
    all_accepted::Bool
    longitudinal::Union{Nothing,NamedTuple}
end

ProductionKernelDiagnostics(mechanisms,worst,accepted) =
    ProductionKernelDiagnostics(mechanisms,worst,accepted,nothing)

function _with_longitudinal_diagnostic(diagnostics, longitudinal)
    isnothing(longitudinal) && return diagnostics
    isnothing(diagnostics) && return ProductionKernelDiagnostics(
        Dict{Symbol,KernelInterpolationDiagnostic}(),0.,true,longitudinal)
    return ProductionKernelDiagnostics(diagnostics.mechanisms,
        diagnostics.worst_measured_relative_residual,diagnostics.all_accepted,longitudinal)
end

function _kernel_assembly_checks(
    diagnostics::ProductionKernelDiagnostics, grids::ModelGrids, options::ProductionKernelOptions,
)
    channels = Dict{String,Any}()
    for (name, d) in diagnostics.mechanisms
        lookup = d.construction === :piecewise_linear_q_lookup
        measured = d.angular_validation_status in (:measured, :limited_by_grid)
        channels[String(name)] = Dict{String,Any}(
            "construction"=>String(d.construction),
            "lookup_nodes"=>d.lookup_nodes,
            "lookup_nodes_scaled"=>copy(d.lookup_nodes_scaled),
            "lookup_units"=>"L0^-1",
            "node_history"=>copy(d.node_history),
            "residual_history"=>copy(d.residual_history),
            "lookup_strict"=>lookup ? options.strict : nothing,
            "lookup_validation_fractions"=>lookup ? collect(options.validation_fractions) : nothing,
            "lookup_relative_tolerance"=>lookup ? options.relative_tolerance : nothing,
            "lookup_angles_rad"=>lookup ? copy(grids.φ) : nothing,
            "angular_quadrature_tolerance"=>d.angular_quadrature_checked ?
                options.impurity_angular_tolerance : nothing,
            "direct_q_evaluations"=>d.direct_q_evaluations,
            "sampled_global_relative_residual"=>lookup ? d.sampled_global_relative_residual : nothing,
            "sampled_pointwise_relative_residual"=>lookup ? d.sampled_pointwise_relative_residual : nothing,
            "angular_validation_pairs_requested"=>d.angular_validation_pairs_requested,
            "angular_validation_pairs_checked"=>d.angular_validation_pairs_checked,
            "angular_validation_status"=>String(d.angular_validation_status),
            "angular_validation_indices_one_based"=>[collect(pair) for pair in d.angular_validation_indices],
            "angular_validation_method"=>lookup ? "same_angles_direct_vs_lookup" :
                d.angular_quadrature_checked ? "adaptive_quadrature_all_pairs" : nothing,
            "sampled_angular_relative_residual"=>lookup && measured ?
                d.sampled_angular_relative_residual : nothing,
            "angular_quadrature_checked"=>d.angular_quadrature_checked,
            "angular_quadrature_relative_error"=>d.angular_quadrature_relative_error,
            "accepted"=>d.accepted,
            "used_rejected_table"=>d.used_rejected_table,
        )
    end
    z = diagnostics.longitudinal
    longitudinal = z === nothing ? nothing : Dict{String,Any}(
        "construction"=>String(z.construction), "nodes"=>z.nodes, "cutoff_scaled"=>z.cutoff,
        "axis_scaled"=>copy(grids.qᶻ), "weights_scaled"=>copy(grids.wᑫᶻ), "units"=>"L0^-1",
        "qbar_probes"=>collect(z.qbar_probes), "relative_indicators"=>collect(z.relative_indicators),
        "tolerance"=>z.tolerance, "seed_panels"=>z.seed_panels,
        "form_factor_evaluations"=>z.form_factor_evaluations,
    )
    return Dict{String,Any}("channels"=>channels, "longitudinal"=>longitudinal,
        "worst_measured_relative_residual"=>diagnostics.worst_measured_relative_residual,
        "all_accepted"=>diagnostics.all_accepted)
end
_kernel_assembly_checks(::Nothing, grids, options) = nothing

function Base.show(io::IO, diagnostic::KernelInterpolationDiagnostic)
    print(
        io,
        "KernelInterpolationDiagnostic(",
        diagnostic.mechanism,
        ", construction=",
        diagnostic.construction,
        ", nodes=",
        diagnostic.lookup_nodes,
        ", measured_residual=",
        round(
            max(
                diagnostic.sampled_global_relative_residual,
                diagnostic.sampled_pointwise_relative_residual,
                diagnostic.sampled_angular_relative_residual,
            );
            sigdigits = 4,
        ),
        ", accepted=",
        diagnostic.accepted,
        ", angular_pairs=",
        diagnostic.angular_validation_pairs_checked,
        ", angular_status=",
        diagnostic.angular_validation_status,
        ", used_rejected_table=",
        diagnostic.used_rejected_table,
        ")",
    )
end

function _check_production_kernel_options(options::ProductionKernelOptions)
    options.initial_lookup_nodes >= 3 ||
        throw(ArgumentError("initial_lookup_nodes must be at least three"))
    options.maximum_lookup_nodes >= options.initial_lookup_nodes || throw(
        ArgumentError("maximum_lookup_nodes must not be smaller than the initial table"),
    )
    0 < options.relative_tolerance < 1 ||
        throw(ArgumentError("relative_tolerance must lie in (0,1)"))
    options.lookup_power >= 1 || throw(ArgumentError("lookup_power must be at least one"))
    all(f -> 0 < f < 1, options.validation_fractions) ||
        throw(ArgumentError("validation fractions must lie strictly inside (0,1)"))
    options.angular_validation_pairs >= 0 ||
        throw(ArgumentError("angular_validation_pairs cannot be negative"))
    isfinite(options.impurity_angular_tolerance) &&
    0 < options.impurity_angular_tolerance < 1 ||
        throw(ArgumentError("impurity_angular_tolerance must lie in (0,1)"))
    return options
end

_kernel_pair_index(a::Int, c::Int, Nb::Int) = a + Nb * (c - 1)

function _pair_covariance_to_block(pair::AbstractMatrix{<:Number}, Nb::Int)
    size(pair) == (Nb^2, Nb^2) ||
        throw(DimensionMismatch("pair covariance has the wrong size"))
    # `pair[(a,c),(b,d)]` -> stored four-index order `(a,c,d,b)`.
    return ComplexF64.(permutedims(reshape(pair, Nb, Nb, Nb, Nb), (1, 2, 4, 3)))
end

"""
Создать оптимизированный прямой вычислитель `K(qbar)` для ковариации доноров.
Используются только сеточные ячейки с ненулевым донорным весом. Остальные
свёртки выполняются плотными матричными произведениями по продольной
квадратуре и координатам доноров.
"""
function _production_impurity_evaluator(
    p::PhysicalParameters,
    s::ScaleSystem,
    grids::ModelGrids,
    profiles::MaterialProfiles,
    basis::BasisData,
)
    Nb = size(basis.χ, 2)
    Nx = length(grids.x)
    Npair = Nb^2
    donor_weights_all = grids.wˣ .* profiles.Nᴰ ./ s.L₀_m^2
    donors = findall(!iszero, donor_weights_all)
    isempty(donors) && throw(ArgumentError("impurity kernel has no ionized donors"))
    donor_weights = donor_weights_all[donors]

    pair_density = Matrix{ComplexF64}(undef, Nx, Npair)
    for c = 1:Nb, a = 1:Nb, g = 1:Nx
        pair_density[g, _kernel_pair_index(a, c, Nb)] =
            grids.wˣ[g] * conj(basis.χ[g, a]) * basis.χ[g, c]
    end
    distances = [abs(grids.x[g] - grids.x[gD]) for g = 1:Nx, gD in donors]
    eC = _electron_charge()
    ε0 = _epsilon_zero()
    qs = _inverse_metres(p.q_s)
    L0 = s.L₀_m

    function evaluate(qbar::Real)
        qbar >= 0 || throw(DomainError(qbar, "transferred wave number is negative"))
        q = Float64(qbar) / L0
        prefactor = eC^2 / (2ε0 * p.ε_s * (q + qs))
        decay = exp.(-Float64(qbar) .* distances)
        # V[(a,c),D] has exactly the same cell-centred quadrature as the
        # educational four-loop implementation.
        V = prefactor .* (transpose(pair_density) * decay)
        weighted_V = V .* reshape(donor_weights, 1, :)
        covariance = weighted_V * adjoint(V)
        return _pair_covariance_to_block(covariance, Nb) ./ _K₀(s)
    end
    return evaluate
end

"""
Создать оптимизированный прямой вычислитель экранированного объёмного
тензора Фрёлиха. Квадратура трапеций по `q_z` сохраняется. Перед
произведением BLAS четыре базисных индекса разворачиваются в матрицу
ковариации.
"""
function _production_lo_evaluator(
    p::PhysicalParameters,
    s::ScaleSystem,
    grids::ModelGrids,
    basis::BasisData,
)
    Nb = size(basis.χ, 2)
    Nq = length(grids.qᶻ)
    Fᴸᴼ = zeros(ComplexF64, Nq, Nb, Nb)
    for h = 1:Nq, a = 1:Nb, c = 1:Nb, g in eachindex(grids.x)
        Fᴸᴼ[h, a, c] +=
            grids.wˣ[g] *
            conj(basis.χ[g, a]) *
            exp(im * grids.qᶻ[h] * grids.x[g]) *
            basis.χ[g, c]
    end
    Fpair = reshape(Fᴸᴼ, Nq, Nb^2)
    eC = _electron_charge()
    ε0 = _epsilon_zero()
    ħω = Float64(ustrip(u"J", uconvert(u"J", p.ħωᴸᴼ)))
    prefactor = eC^2 * ħω / (2ε0) * (1 / p.ε_∞ - 1 / p.ε_s)
    qscreen = scaled_value(p.qᴸᴼ_s, s, :wavenumber)

    function evaluate(qbar::Real)
        qbar >= 0 || throw(DomainError(qbar, "transferred wave number is negative"))
        factors = [
            grids.wᑫᶻ[h] * s.L₀_m / (2π * (Float64(qbar)^2 + grids.qᶻ[h]^2 + qscreen^2)) for h = 1:Nq
        ]
        # No conjugation on the first vertex: the literal tensor contains
        # F[a,c] * conj(F[b,d]).
        covariance = transpose(Fpair) * (factors .* conj.(Fpair))
        return prefactor .* _pair_covariance_to_block(covariance, Nb) ./ _K₀(s)
    end
    return evaluate, Fᴸᴼ
end

function _lookup_block(nodes::AbstractVector{<:Real}, values::AbstractVector, q::Real)
    qlo, qhi = first(nodes), last(nodes)
    tolerance = 64eps(Float64) * max(abs(qlo), abs(qhi), 1.0)
    qlo - tolerance <= q <= qhi + tolerance ||
        throw(DomainError(q, "lookup query lies outside the tabulated interval"))
    qclamped = clamp(Float64(q), Float64(qlo), Float64(qhi))
    if qclamped == qhi
        return values[end]
    end
    j = clamp(searchsortedlast(nodes, qclamped), 1, length(nodes) - 1)
    θ = (qclamped - nodes[j]) / (nodes[j+1] - nodes[j])
    return (1 - θ) .* values[j] .+ θ .* values[j+1]
end

function _cached_kernel_value!(cache::Dict{Float64,Array{ComplexF64,4}}, evaluate, q::Real)
    qkey = Float64(q)
    return get!(cache, qkey) do
        ComplexF64.(evaluate(qkey))
    end
end

function _validation_metrics(nodes, values, evaluate, cache, fractions::Tuple)
    exact_values = Array{ComplexF64,4}[]
    approximate_values = Array{ComplexF64,4}[]
    for j = 1:(length(nodes)-1), fraction in fractions
        q = nodes[j] + fraction * (nodes[j+1] - nodes[j])
        push!(exact_values, _cached_kernel_value!(cache, evaluate, q))
        push!(approximate_values, _lookup_block(nodes, values, q))
    end
    global_scale = maximum(maximum(abs, value) for value in (values..., exact_values...))
    global_scale > 0 || return 0.0, 0.0
    global_residual =
        maximum(
            maximum(abs, exact - approximate) for
            (exact, approximate) in zip(exact_values, approximate_values)
        ) / global_scale
    pointwise_residual = maximum(
        norm(exact - approximate) /
        max(norm(exact), sqrt(length(exact)) * global_scale * 1e-12) for
        (exact, approximate) in zip(exact_values, approximate_values)
    )
    return global_residual, pointwise_residual
end

function _selected_momentum_pairs(Nk::Int, requested::Int)
    Nk > 0 && requested >= 0 || throw(ArgumentError("invalid angular validation size"))
    requested == 0 && return Tuple{Int,Int}[]
    middle = cld(Nk, 2)
    candidates = [
        (1, Nk),
        (middle, middle),
        (Nk, Nk),
        (1, 1),
        (1, middle),
        (middle, Nk),
        (Nk, 1),
        (middle, 1),
        (Nk, middle),
    ]
    unique!(candidates)
    requested <= length(candidates) && return resize!(candidates, requested)
    # Keep the original sentinel pairs first. Extend that fixed prefix without
    # materializing the whole Cartesian product for a small requested sample.
    prefix = Set(candidates)
    for offset in 0:(Nk-1), m in 1:Nk
        pair = (m, mod1(m + offset, Nk))
        pair in prefix && continue
        push!(candidates, pair)
        length(candidates) == requested && break
    end
    return candidates
end

function _angular_validation_metrics(
    nodes,
    values,
    evaluate,
    cache,
    grids::ModelGrids,
    pairs::Vector{Tuple{Int,Int}};
    uncached = Ref(0),
)
    isempty(pairs) && return 0.0
    scale = worst = 0.0
    exact = zeros(ComplexF64, size(values[1]))
    approximate = similar(exact)
    for (i, (m, mp)) in enumerate(pairs)
        fill!(exact, 0)
        fill!(approximate, 0)
        for φ in grids.φ
            q = sqrt(
                max(grids.κ[m]^2 + grids.κ[mp]^2 - 2grids.κ[m] * grids.κ[mp] * cos(φ), 0.0),
            )
            # Retain at most the original nine sentinel pairs in the q cache.
            # Additional requested pairs are streamed rather than retaining
            # a four-index tensor per angle of every momentum pair.
            if i <= 9 || haskey(cache, q)
                exact .+= _cached_kernel_value!(cache, evaluate, q)
            else
                exact .+= evaluate(q)
                uncached[] += 1
            end
            approximate .+= _lookup_block(nodes, values, q)
        end
        exact ./= length(grids.φ)
        approximate ./= length(grids.φ)
        scale = max(scale, maximum(abs, exact))
        worst = max(worst, maximum(abs, exact - approximate))
    end
    return iszero(scale) ? (iszero(worst) ? 0.0 : Inf) : worst / scale
end

_angular_validation_metrics(nodes, values, evaluate, cache, grids::ModelGrids, requested::Int) =
    _angular_validation_metrics(nodes, values, evaluate, cache, grids,
        _selected_momentum_pairs(length(grids.κ), requested))

function _assemble_lookup_kernel(nodes, values, grids::ModelGrids, Nb::Int)
    Nk = length(grids.κ)
    K = zeros(ComplexF64, Nk, Nk, Nb, Nb, Nb, Nb)
    Base.Threads.@threads :static for linear = 1:(Nk*Nk)
        local m = (linear - 1) % Nk + 1
        local mp = (linear - 1) ÷ Nk + 1
        local destination = view(K, m, mp, :, :, :, :)
        for φ in grids.φ
            local q = sqrt(
                max(grids.κ[m]^2 + grids.κ[mp]^2 - 2grids.κ[m] * grids.κ[mp] * cos(φ), 0.0),
            )
            destination .+= _lookup_block(nodes, values, q)
        end
        destination ./= length(grids.φ)
    end
    return K
end

"""
Собрать тензор на конечной угловой сетке без интерполяции. Квадратуры те же,
что и в прямой формуле. Для потоков меняется порядок обработки независимых
блоков `(k,k')` и базисных свёрток.
"""
function _assemble_exact_parallel_kernel(evaluate, grids::ModelGrids, Nb::Int)
    Nk = length(grids.κ)
    K = zeros(ComplexF64, Nk, Nk, Nb, Nb, Nb, Nb)
    Base.Threads.@threads :static for linear = 1:(Nk*Nk)
        local m = (linear - 1) % Nk + 1
        local mp = (linear - 1) ÷ Nk + 1
        local destination = view(K, m, mp, :, :, :, :)
        for φ in grids.φ
            local q = sqrt(
                max(grids.κ[m]^2 + grids.κ[mp]^2 - 2grids.κ[m] * grids.κ[mp] * cos(φ), 0.0),
            )
            destination .+= evaluate(q)
        end
        destination ./= length(grids.φ)
    end
    return K
end

function _adaptive_pair_angles!(store,evaluate,grids,mechanism,tolerance;initial_panels=8)
    Nk = length(grids.κ)
    errors, evaluations = zeros(Nk*Nk), zeros(Int,Nk*Nk)
    accepted = fill(false,Nk*Nk)
    Base.Threads.@threads :static for linear in 1:(Nk*Nk)
        m, mp = (linear-1)%Nk+1, (linear-1)÷Nk+1
        result = adaptive_angular_average(evaluate,grids.κ[m],grids.κ[mp];
            relative_tolerance=tolerance,initial_panels)
        store(m,mp,result.value)
        errors[linear], evaluations[linear], accepted[linear] =
            result.estimated_relative_error, result.evaluations, result.accepted
    end
    if !all(accepted)
        worst = argmax(errors)
        worst_m, worst_mp = (worst-1)%Nk+1, (worst-1)÷Nk+1
        error("adaptive $mechanism angular integration unresolved; worst ring pair ($worst_m,$worst_mp), estimated relative error $(errors[worst])")
    end
    error_max = maximum(errors)
    return KernelInterpolationDiagnostic(mechanism,:adaptive_transformed_simpson,0,
        sum(evaluations),0.0,0.0,error_max,Int[],[error_max],true,true,error_max;
        checked = Nk*Nk, status = :measured)
end

function _assemble_adaptive_angular_kernel(evaluate,grids,Nb,mechanism,tolerance;initial_panels=8)
    Nk = length(grids.κ)
    tensor = zeros(ComplexF64,Nk,Nk,Nb,Nb,Nb,Nb)
    diagnostic = _adaptive_pair_angles!(evaluate,grids,mechanism,tolerance;initial_panels) do m,mp,value
        view(tensor,m,mp,:,:,:,:) .= value
    end
    return tensor, diagnostic
end

function _tabulated_angular_kernel(
    mechanism::Symbol,
    evaluate,
    grids::ModelGrids,
    Nb::Int,
    options::ProductionKernelOptions,
)
    qmaximum = 2maximum(grids.κ)
    qmaximum > 0 || throw(ArgumentError("radial grid has zero extent"))
    cache = Dict{Float64,Array{ComplexF64,4}}()
    node_history = Int[]
    residual_history = Float64[]
    nodes_count = options.initial_lookup_nodes
    final_nodes = Float64[]
    final_values = Array{ComplexF64,4}[]
    final_global = Inf
    final_pointwise = Inf
    final_angular = Inf
    accepted = false
    pairs = _selected_momentum_pairs(length(grids.κ), options.angular_validation_pairs)
    uncached = Ref(0)

    while true
        # Screened Coulomb and Fröhlich kernels have their largest curvature
        # close to q=0.  Uniform auxiliary nodes followed by q=qmax*t^p keep
        # the table nested under refinement and place resolution where it is
        # needed, while interpolation itself remains linear in physical q.
        nodes = [
            qmaximum * ((j - 1) / (nodes_count - 1))^options.lookup_power for
            j = 1:nodes_count
        ]
        values = [_cached_kernel_value!(cache, evaluate, q) for q in nodes]
        global_residual, pointwise_residual = _validation_metrics(
            nodes,
            values,
            evaluate,
            cache,
            options.validation_fractions,
        )
        angular_residual = _angular_validation_metrics(
            nodes,
            values,
            evaluate,
            cache,
            grids,
            pairs;
            uncached,
        )
        measured = maximum((global_residual, pointwise_residual, angular_residual))
        push!(node_history, nodes_count)
        push!(residual_history, measured)
        final_nodes, final_values = nodes, values
        final_global, final_pointwise = global_residual, pointwise_residual
        final_angular = angular_residual
        accepted = isfinite(measured) && measured <= options.relative_tolerance
        (accepted || nodes_count == options.maximum_lookup_nodes) && break
        nodes_count = min(2 * (nodes_count - 1) + 1, options.maximum_lookup_nodes)
    end

    diagnostic = KernelInterpolationDiagnostic(
        mechanism,
        :piecewise_linear_q_lookup,
        length(final_nodes),
        length(cache) + uncached[],
        final_global,
        final_pointwise,
        final_angular,
        node_history,
        residual_history,
        accepted,
        false,
        nothing;
        requested = options.angular_validation_pairs,
        checked = length(pairs),
        status = isempty(pairs) ? :not_requested :
                 length(pairs) < options.angular_validation_pairs ? :limited_by_grid : :measured,
        indices = pairs,
        grid = final_nodes,
        used_rejected_table = !accepted && !options.strict,
    )
    if !accepted && options.strict
        throw(
            ErrorException(
                "$mechanism q-lookup failed the measured " *
                "relative tolerance $(options.relative_tolerance); " *
                "nodes=$(length(final_nodes)), residual=$(maximum((final_global, final_pointwise, final_angular)))",
            ),
        )
    end
    K = _assemble_lookup_kernel(final_nodes, final_values, grids, Nb)
    return K, diagnostic
end

"""
Точное построение ядра шероховатости на заданной угловой сетке.
Ковариация базиса формируется один раз, а гауссов спектр усредняется
как скаляр для каждой пары `(k,k')`. Результат алгебраически равен
`interface_roughness_kernel` на той же `grids.φ`. Угловая сетка сохраняется.
"""
function _interface_roughness_kernel_data(
    p::PhysicalParameters,
    s::ScaleSystem,
    grids::ModelGrids,
    basis::BasisData;
    angular_tolerance=nothing,
)
    Nb = size(basis.χ, 2)
    Δ = _metres(p.Δᴵᶠᴿ)
    Λ = _metres(p.Λᴵᶠᴿ)
    L0 = s.L₀_m
    covariance = zeros(ComplexF64, Nb^2, Nb^2)
    interface_vectors = Matrix{ComplexF64}(undef, Nb, length(p.interfaces))
    band_coefficients = Vector{Float64}(undef, length(p.interfaces))
    for (j, zint) in pairs(p.interfaces)
        xint = _metres(zint) / L0
        χint = [_interface_value(view(basis.χ, :, a), grids.x, xint) for a = 1:Nb]
        ΔEc = Float64(ustrip(u"J", _band_jump(p, zint)))
        interface_vectors[:, j] .= conj.(χint)
        band_coefficients[j] = ΔEc/L0
        D = [ΔEc * conj(χint[a]) * χint[c] / L0 for a = 1:Nb, c = 1:Nb]
        vector = reshape(D, Nb^2)
        covariance .+= vector * adjoint(vector)
    end
    block = _pair_covariance_to_block(covariance, Nb) ./ _K₀(s)
    Nk = length(grids.κ)
    radial = zeros(Float64, Nk, Nk)
    ratio2 = (Λ / L0)^2
    amplitude = π * Δ^2 * Λ^2
    if !isnothing(angular_tolerance)
        evaluate(q) = [exp(-ratio2*q^2/4)]
        initial_panels = cld(length(grids.φ),2)
        diagnostic = _adaptive_pair_angles!(evaluate,grids,:IFR,angular_tolerance;initial_panels) do m,mp,value
            radial[m,mp] = amplitude*only(value)
        end
        return (;block,radial,interface_vectors,band_coefficients,amplitude,diagnostic)
    end
    Base.Threads.@threads :static for linear = 1:(Nk*Nk)
        local m = (linear - 1) % Nk + 1
        local mp = (linear - 1) ÷ Nk + 1
        local angular_factor = 0.0
        for φ in grids.φ
            local qbar2 =
                max(grids.κ[m]^2 + grids.κ[mp]^2 - 2grids.κ[m] * grids.κ[mp] * cos(φ), 0.0)
            angular_factor += exp(-ratio2 * qbar2 / 4)
        end
        angular_factor *= amplitude / length(grids.φ)
        radial[m, mp] = angular_factor
    end
    return (; block, radial, interface_vectors, band_coefficients, amplitude)
end

function _assemble_ifr_kernel(data)
    Nk, Nb = size(data.radial,1), size(data.interface_vectors,1)
    K = zeros(ComplexF64, Nk, Nk, Nb, Nb, Nb, Nb)
    Base.Threads.@threads :static for linear = 1:(Nk*Nk)
        m, mp = (linear-1)%Nk+1, (linear-1)÷Nk+1
        view(K, m, mp, :, :, :, :) .= data.radial[m, mp] .* data.block
    end
    return K
end

_interface_roughness_kernel_separable(p,s,grids,basis) =
    _assemble_ifr_kernel(_interface_roughness_kernel_data(p,s,grids,basis))

function _exact_kernel_diagnostic(mechanism::Symbol, construction::Symbol)
    return KernelInterpolationDiagnostic(
        mechanism,
        construction,
        0,
        0,
        0.0,
        0.0,
        0.0,
        Int[],
        Float64[],
        true,
        false,
        nothing;
        checked = 0,
        status = :not_applicable,
    )
end

function _normalize_production_kernels(
    raw::Dict{Symbol,Array{ComplexF64,6}},
    Fᴸᴼ::Array{ComplexF64,3},
    kernel_build::Symbol = :external,
)
    requested = [name for name in _SCATTERING_MECHANISM_ORDER if haskey(raw, name)]
    enabled = Symbol[]
    qᴷ = Dict{Symbol,Float64}()
    normalized = Dict{Symbol,Array{ComplexF64,6}}()
    for name in requested
        q = maximum(abs, raw[name])
        isfinite(q) || throw(DomainError(q, "kernel $name is non-finite"))
        if iszero(q)
            @info "zero microscopic kernel is declared disabled" mechanism=name
            continue
        end
        q > 0 || throw(DomainError(q, "kernel scale must be positive"))
        push!(enabled, name)
        qᴷ[name] = q
        # `raw` is private construction storage and is not returned or shared.
        # Normalize it in place so the static production stage never retains a
        # second complete set of six-axis tensors merely to rescale them.
        raw[name] ./= q
        normalized[name] = raw[name]
    end
    return KernelSet(normalized, qᴷ, Fᴸᴼ, enabled, kernel_build, nothing)
end

"""
    build_kernels_production(physical, numerical, scattering, scales,
                             grids, profiles, basis; options)

Собрать полный шестимерный `KernelSet`, как в [`build_kernels`](@ref),
с меньшим числом продольных интегрирований:

* для LO и примесей используются адаптивно уточняемые таблицы по `q`
  с линейной интерполяцией;
* для шероховатости применяется точное разделимое построение на угловой сетке;
* для акустических фононов и сплава используются точные формулы без зависимости
  от импульса.

Возвращает `(kernel_set, diagnostics)`. Невязки измеряются напрямую вне узлов
таблицы на конкретном базисе и сетке. Сходимость наблюдаемых проверяется
отдельным расчётом с более строгим допуском таблицы.

См. [микроскопические ядра](@ref theory-kernels)
и [оптимизированное построение](@ref theory-production).
"""
function build_kernels_production(
    p::PhysicalParameters,
    n::NumericalParameters,
    scattering::ScatteringOptions,
    s::ScaleSystem,
    grids::ModelGrids,
    profiles::MaterialProfiles,
    basis::BasisData;
    options::ProductionKernelOptions = ProductionKernelOptions(),
)
    _check_production_kernel_options(options)
    Nb = size(basis.χ, 2)
    raw = Dict{Symbol,Array{ComplexF64,6}}()
    diagnostics = Dict{Symbol,KernelInterpolationDiagnostic}()
    Fᴸᴼ = zeros(ComplexF64, length(grids.qᶻ), Nb, Nb)

    if scattering.impurity
        evaluator = _production_impurity_evaluator(p, s, grids, profiles, basis)
        raw[:impurity], diagnostics[:impurity] =
            _tabulated_angular_kernel(:impurity, evaluator, grids, Nb, options)
    end
    if scattering.IFR
        raw[:IFR] = _interface_roughness_kernel_separable(p, s, grids, basis)
        diagnostics[:IFR] = _exact_kernel_diagnostic(:IFR, :exact_separable_angle)
    end
    if scattering.acoustic
        raw[:acoustic] = acoustic_kernel(p, s, grids, basis)
        diagnostics[:acoustic] =
            _exact_kernel_diagnostic(:acoustic, :exact_momentum_independent)
    end
    if scattering.alloy
        p.ΔV_alloy === nothing &&
            throw(ArgumentError("alloy enabled but ΔV_alloy is missing"))
        p.Ω₀ === nothing && throw(ArgumentError("alloy enabled but Ω₀ is missing"))
        raw[:alloy] = alloy_kernel(p, s, grids, profiles, basis)
        diagnostics[:alloy] = _exact_kernel_diagnostic(:alloy, :exact_momentum_independent)
    end
    if scattering.LO
        evaluator, Fᴸᴼ = _production_lo_evaluator(p, s, grids, basis)
        raw[:LO], diagnostics[:LO] =
            _tabulated_angular_kernel(:LO, evaluator, grids, Nb, options)
    end

    kernel_set = _normalize_production_kernels(raw, Fᴸᴼ, :tabulated)
    worst =
        isempty(diagnostics) ? 0.0 :
        maximum(
            maximum((
                d.sampled_global_relative_residual,
                d.sampled_pointwise_relative_residual,
                d.sampled_angular_relative_residual,
            )) for d in values(diagnostics)
        )
    result_diagnostics = ProductionKernelDiagnostics(
        diagnostics,
        worst,
        all(d.accepted for d in values(diagnostics)),
    )
    return kernel_set, result_diagnostics
end

"""
Построить точные тензоры рассеяния оптимизированными прямыми формулами,
без таблиц, интерполяции или редукции модели. Класс E1 соответствует
прямому эталонному построителю.
"""
function build_kernels_exact_parallel(
    p::PhysicalParameters,
    n::NumericalParameters,
    scattering::ScatteringOptions,
    s::ScaleSystem,
    grids::ModelGrids,
    profiles::MaterialProfiles,
    basis::BasisData;
    impurity_angular::Symbol = :legacy_uniform,
    angular_tolerance::Real = 1e-5,
    adaptive_other_angles::Bool = false,
)
    impurity_angular in (:legacy_uniform, :adaptive) ||
        throw(ArgumentError("unsupported impurity angular quadrature"))
    Nb = size(basis.χ, 2)
    initial_panels = adaptive_other_angles ? cld(length(grids.φ),2) : 8
    raw = Dict{Symbol,Array{ComplexF64,6}}()
    diagnostics = Dict{Symbol,KernelInterpolationDiagnostic}()
    Fᴸᴼ = zeros(ComplexF64, length(grids.qᶻ), Nb, Nb)

    if scattering.impurity
        evaluator = _production_impurity_evaluator(p, s, grids, profiles, basis)
        if impurity_angular === :legacy_uniform
            raw[:impurity] = _assemble_exact_parallel_kernel(evaluator, grids, Nb)
            diagnostics[:impurity] =
                _exact_kernel_diagnostic(:impurity, :exact_parallel_finite_angle)
        else
            raw[:impurity], diagnostics[:impurity] =
                _assemble_adaptive_angular_kernel(evaluator,grids,Nb,:impurity,angular_tolerance;initial_panels)
        end
    end
    if scattering.IFR
        if adaptive_other_angles
            data = _interface_roughness_kernel_data(p,s,grids,basis;angular_tolerance)
            raw[:IFR], diagnostics[:IFR] = _assemble_ifr_kernel(data), data.diagnostic
        else
            raw[:IFR] = _interface_roughness_kernel_separable(p, s, grids, basis)
            diagnostics[:IFR] = _exact_kernel_diagnostic(:IFR, :exact_parallel_separable_angle)
        end
    end
    if scattering.acoustic
        raw[:acoustic] = acoustic_kernel(p, s, grids, basis)
        diagnostics[:acoustic] =
            _exact_kernel_diagnostic(:acoustic, :exact_momentum_independent)
    end
    if scattering.alloy
        p.ΔV_alloy === nothing &&
            throw(ArgumentError("alloy enabled but ΔV_alloy is missing"))
        p.Ω₀ === nothing && throw(ArgumentError("alloy enabled but Ω₀ is missing"))
        raw[:alloy] = alloy_kernel(p, s, grids, profiles, basis)
        diagnostics[:alloy] = _exact_kernel_diagnostic(:alloy, :exact_momentum_independent)
    end
    if scattering.LO
        evaluator, Fᴸᴼ = _production_lo_evaluator(p, s, grids, basis)
        if adaptive_other_angles
            p.qᴸᴼ_s > zero(p.qᴸᴼ_s) ||
                throw(ArgumentError("adaptive LO angles require positive LO screening at coincident rings"))
            raw[:LO], diagnostics[:LO] =
                _assemble_adaptive_angular_kernel(evaluator,grids,Nb,:LO,angular_tolerance;initial_panels)
        else
            raw[:LO] = _assemble_exact_parallel_kernel(evaluator, grids, Nb)
            diagnostics[:LO] = _exact_kernel_diagnostic(:LO, :exact_parallel_finite_angle)
        end
    end

    mode = adaptive_other_angles && scattering.impurity && impurity_angular !== :adaptive ?
           :external : adaptive_other_angles ? :adaptive_all_angles :
           impurity_angular === :adaptive ? :adaptive_direct : :direct
    kernels = _normalize_production_kernels(raw, Fᴸᴼ, mode)
    worst =
        isempty(diagnostics) ? 0.0 :
        maximum(d.sampled_angular_relative_residual for d in values(diagnostics))
    return kernels, ProductionKernelDiagnostics(diagnostics, worst, true)
end

function _preflight_production_memory(
    numerical::NumericalParameters,
    scattering::ScatteringOptions,
    production_options::ProductionOptions;
    energy_nodes::Union{Nothing,AbstractVector{<:Real}} = nothing,
)
    requested = count(
        identity,
        (
            scattering.LO,
            scattering.acoustic,
            scattering.impurity,
            scattering.IFR,
            scattering.alloy,
        ),
    )
    dense = count(identity, (scattering.LO, scattering.impurity, scattering.IFR))
    lo_kernel = scattering.LO ? :dense : :absent
    estimate = estimate_production_memory(
        numerical,
        requested;
        dense_mechanism_count = dense,
        lo_kernel,
        options = production_options,
        energy_nodes,
    )
    estimate.peak_bytes <= production_options.memory_budget_bytes || throw(
        ArgumentError(
            "estimated production peak $(estimate.peak_bytes) bytes exceeds " *
            "the resolved execution budget " *
            "$(production_options.memory_budget_bytes) bytes",
        ),
    )
    return estimate
end

"""
    build_problem_production(; physical=reference_parameters(),
        numerical=reference_production_numerics(), scattering=default_scattering(),
        scales=ScaleSystem(), production_options=ProductionOptions(),
        kernel_options=ProductionKernelOptions())

Оптимизированное построение статических данных задачи
[`build_problem`](@ref). Перед выделением базиса и ядер выполняется
консервативная проверка ОЗУ. Сохраняются координатная дискретизация,
базис, шестимерная форма ядер и смысл энергетических сдвигов.
Базис и способ сборки ядер задаются `production_options.algorithms`.
Используется тот же построитель, что и при расширении области в
[`solve_adaptive_production`](@ref). Аргумент `localization` сохранён
для отдельного вызова без `production_options`. Если переданы оба
аргумента, их значения локализации должны совпадать.

Именованный кортеж содержит `problem`, `kernel_diagnostics` и
`memory_estimate`. При `energy_shift=:sparse_plan` в `NEGFProblem` хранятся
точные операторы интерполяции размера `O(N_E)`. Для эталонного и явно
выбранного плотного режима используются полные матрицы.

См. [оптимизированный решатель](@ref theory-production),
[численную стоимость и память](@ref theory-cost)
и [план реализации](@ref implementation-plan).
"""
function build_problem_production(;
    physical::PhysicalParameters = reference_parameters(),
    numerical::NumericalParameters = reference_production_numerics(),
    scattering::ScatteringOptions = default_scattering(),
    scales::ScaleSystem = ScaleSystem(),
    production_options::Union{Nothing,ProductionOptions} = nothing,
    kernel_options::ProductionKernelOptions = ProductionKernelOptions(),
    localization::Union{Nothing,Symbol} = nothing,
    validate_static::Bool = true,
    physical_models::PhysicalModelOptions = PhysicalModelOptions(),
)
    if production_options === nothing
        production_options = ProductionOptions(algorithms = AlgorithmOptions(
            localization = something(localization, AlgorithmOptions().localization),
        ))
    end
    algorithms = production_options.algorithms
    algorithms.solver_backend === :production ||
        throw(ArgumentError("build_problem_production requires solver_backend=:production"))
    localization === nothing || localization === algorithms.localization ||
        throw(ArgumentError("localization conflicts with production_options.algorithms.localization"))
    physical = resolve_physical_models(physical, physical_models)
    grids = build_grids(physical, numerical, scales)
    estimate = _preflight_production_memory(numerical, scattering, production_options;
        energy_nodes = grids.ε)
    built = _assemble_configured_problem(
        physical, numerical, scales, scattering, algorithms, kernel_options, grids;
        solver_backend = :production, validate_static, physical_models,
    )
    return (
        problem = built.problem,
        kernel_diagnostics = built.kernel_diagnostics,
        memory_estimate = estimate,
    )
end
