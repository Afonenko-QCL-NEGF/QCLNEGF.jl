# A mode ψ_j = λ^j ψ of the right half chain satisfies
#   D λψ - T' ψ = λ T λψ,    D = E I - h - Σ^R.
# The generalized Schur pencil also handles singular T (e.g. the BDD seam).
# Its stable graph maps ψ₀ to ψ₁; swapping the rows of the unstable graph
# gives the map ψ₀ → ψ₋₁. Only deflating subspaces, never individual
# eigenvectors, are needed, including for a multiple zero eigenvalue.
function _surface_graphs(D, T)
    n = size(D, 1)
    scale = max(norm(D), norm(T))
    isfinite(scale) && scale > 0 || throw(ArgumentError("singular periodic chain"))
    identity = Matrix{ComplexF64}(I, n, n)
    empty = zeros(ComplexF64, n, n)
    pencil = schur!([D/scale -T'/scale; identity empty], [T/scale empty; empty identity])
    a, b = abs.(pencil.α), abs.(pencil.β)
    # Comparing homogeneous coordinates avoids division by a zero β.
    # An unresolved propagating pole needs an explicit physical prescription
    # for its occupation. No hidden η or Fermi filling is introduced here.
    all(abs.(a .- b) .> (256n*eps(Float64)) .* max.(a, b)) &&
        count(a .< b) == n || throw(ArgumentError(
            "periodic_surface requires resolved decaying modes on both sides; " *
            "check damping in the local retarded self-energy",
        ))
    top, bottom = 1:n, (n+1):(2n)
    ordschur!(pencil, a .< b)
    right = pencil.Z[top, top] / pencil.Z[bottom, top]
    ordschur!(pencil, abs.(pencil.α) .> abs.(pencil.β))
    left = pencil.Z[bottom, top] / pencil.Z[top, top]
    return right, left
end

# For a single BDD bond P = u v†, i.e. rank one even after projection.
# P X P† = |tr P|² X on its image. Near a propagating mode, compute the
# small escape factor from the retarded resolvent identity to avoid
# subtracting two nearly equal numbers. No occupation enters that factor.
function _surface_injections(P, L, G, local_R, retarded)
    λ² = abs2(tr(P))
    pivot, index = findmax(abs, P)
    if !iszero(pivot)
        i, j = Tuple(index)
        rank_one = norm(P - (P[:, j]/P[i, j]) * transpose(P[i, :])) <=
                   64 * size(P, 1)*eps(Float64)*norm(P)
        if rank_one
            escape = if ishermitian(local_R)
                # A clean evanescent mode in a gap has zero local width.
                # At an unresolved band edge the double root can split by √ε.
                1 - λ² > 128sqrt(eps(Float64)) ||
                    throw(ArgumentError("periodic_surface cannot resolve a clean band edge"))
                1 - λ²
            elseif λ² <= 0.5
                1 - λ²
            else
                local_width = im*(local_R - local_R')
                surface_width = im*(retarded - retarded')
                real(tr(P * local_width * P')) / real(tr(surface_width))
            end
            isfinite(escape) && escape > 0 ||
                throw(ArgumentError("periodic_surface has unresolved escape probability"))
            return L/escape, G/escape
        end
    end
    # General multichannel case. Each doubling adds the next group of cells.
    power = P
    for _ = 1:64
        norm(power) <= 64eps(Float64) && return L, G
        L += power * L * power'
        G += power * G * power'
        power *= power
    end
    throw(ArgumentError("periodic_surface propagation did not decay after 64 doublings"))
end

# For either direction X = P (σ + X) P†, P = T (D - Σ_surface^R)⁻¹.
# The two Keldysh components share the propagator but not the source.
function _surface_side(D, T, transfer, local_R, lesser, greater)
    retarded = T * transfer
    P = T / (D - retarded)
    tol = 4096 * size(D, 1)*eps(Float64)
    norm(retarded - P*T') <= tol * max(norm(retarded), norm(T), norm(P)*norm(T)) ||
        throw(ArgumentError("periodic_surface failed the retarded cavity equation"))
    L, G = _surface_injections(P, P*lesser*P', P*greater*P', local_R, retarded)
    for (X, source) in ((L, lesser), (G, greater))
        all(isfinite, X) && norm(X - P*(source + X)*P') <= tol * max(norm(X), norm(source)) ||
            throw(ArgumentError("periodic_surface failed the injection equation"))
    end
    return (; retarded, lesser = L, greater = G)
end

"""
    periodic_surface_embedding(energy, onsite, coupling;
        sigma_retarded, sigma_lesser, sigma_greater=nothing)

Исключить две полубесконечные половины периодической цепи при нулевом
поле. Входы имеют общую единицу энергии. Блок `coupling` равен `H[0,1]`,
`onsite` эрмитов, а собственные энергии локальны по периоду. Возвращает
вложения `plus` и `minus` в единицах энергии с компонентами `retarded`,
`lesser`, `greater`. При отсутствии большей компоненты источника применяется
тождество Келдыша. Вычисление с обеими заданными инжекциями не предполагает
теплового заполнения. Незатухающая распространяющаяся мода требует отдельного
предписания для полюса и вызывает ошибку. Регулятор автоматически не добавляется.

См. [периодичность](@ref eq-embedding).
"""
function periodic_surface_embedding(
    energy::Real,
    onsite::AbstractMatrix,
    coupling::AbstractMatrix;
    sigma_retarded::AbstractMatrix,
    sigma_lesser::AbstractMatrix,
    sigma_greater = nothing,
)
    n = size(onsite, 1)
    n > 0 && isfinite(energy) || throw(ArgumentError("invalid periodic chain"))
    for block in (onsite, coupling, sigma_retarded, sigma_lesser, sigma_greater)
        block === nothing && continue
        size(block) == (n, n) || throw(DimensionMismatch("periodic chain blocks differ"))
        all(isfinite, block) || throw(ArgumentError("nonfinite periodic chain block"))
    end
    norm(onsite - onsite') <= 128eps(Float64)*norm(onsite) ||
        throw(ArgumentError("periodic chain onsite must be Hermitian"))
    T = Matrix{ComplexF64}(coupling)
    R = Matrix{ComplexF64}(sigma_retarded)
    L = Matrix{ComplexF64}(sigma_lesser)
    G = sigma_greater === nothing ? R - R' + L : Matrix{ComplexF64}(sigma_greater)
    D = Float64(energy)*I - Matrix{ComplexF64}(onsite) - R
    eigmin(Hermitian(im*(R - R'))) >= -512n*eps(Float64)*norm(R) ||
        throw(ArgumentError("periodic_surface requires a causal retarded source"))
    right, left = _surface_graphs(D, T)
    plus = _surface_side(D, T, right, R, L, G)
    minus = _surface_side(D, T', left, R, L, G)
    return (; plus, minus)
end

# Per worker: complex 2n×2n pencil, Schur/graph solves, Keldysh doublings,
# linear LAPACK work and array headers. GC headroom is a separate budget.
_surface_workspace_bytes(n) = (96n^2 + 512n + 1024) * sizeof(ComplexF64)

function _check_surface_field(problem, algorithms)
    if algorithms.embedding === :periodic_surface &&
       !iszero(_scaled_physics(problem.physical, problem.scales).Eᵖ)
        throw(ArgumentError("periodic_surface requires zero voltage per period"))
    end
    return nothing
end

function _periodic_surface_production(problem, family, h, options)
    _check_surface_field(problem, options.algorithms)
    n = problem.numerical
    NE, Nk, Nb = n.N_E, n.N_k, n.N_b
    size(h) == (Nk, Nb, Nb) && length(problem.grids.ε) == NE &&
        size(family.Σᴿ) == size(family.Σˡ) == size(family.Σᵍ) == (NE, Nk, Nb, Nb) ||
        throw(DimensionMismatch("periodic surface dimensions differ from problem"))
    plus, minus = _empty_selfenergy(NE, Nk, Nb), _empty_selfenergy(NE, Nk, Nb)
    workers = _production_worker_count(options, NE*Nk)
    _production_worker_ranges!(NE*Nk, workers; nested = true) do _, lo, hi
        for index = lo:hi
            e, m = mod1(index, NE), cld(index, NE)
            result = try
                periodic_surface_embedding(
                    problem.grids.ε[e], view(h, m, :, :), problem.basis.T₊;
                    sigma_retarded = view(family.Σᴿ, e, m, :, :),
                    sigma_lesser = view(family.Σˡ, e, m, :, :),
                    sigma_greater = view(family.Σᵍ, e, m, :, :),
                )
            catch err
                err isa ArgumentError || rethrow()
                throw(ArgumentError("at energy index $e, momentum index $m: $(err.msg)"))
            end
            for (destination, source) in ((plus, result.plus), (minus, result.minus))
                destination.Σᴿ[e, m, :, :] .= source.retarded
                destination.Σˡ[e, m, :, :] .= source.lesser
                destination.Σᵍ[e, m, :, :] .= source.greater
            end
        end
    end
    total = SelfEnergyFamily(plus.Σᴿ+minus.Σᴿ, plus.Σˡ+minus.Σˡ, plus.Σᵍ+minus.Σᵍ)
    return total, plus, minus
end
