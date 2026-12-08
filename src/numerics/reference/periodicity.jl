"""
    build_shift_matrix(ε, δ)

Плотный непериодический кусочно-линейный оператор `X(ε+δ)`
размера `(N_E,N_E)`. Строки со сдвинутым аргументом за пределами
энергетического окна равны нулю.

Реализует [EQ-SHIFT-001](@ref eq-energy-shift). Соглашение о знаке сдвига
описано в [главе о периодичности в поле](@ref theory-periodicity).
"""
function build_shift_matrix(ε::AbstractVector{<:Real}, δ::Real)
    length(ε) >= 2 || throw(ArgumentError("at least two energy nodes are required"))
    all(isfinite, ε) && all(>(0), diff(ε)) ||
        throw(ArgumentError("energy nodes must be finite and strictly increasing"))
    isfinite(δ) || throw(ArgumentError("energy displacement must be finite"))
    N = length(ε)
    W = zeros(Float64, N, N)
    for e = 1:N
        target = ε[e] + δ
        if target < ε[1] || target > ε[end]
            continue
        elseif target == ε[end]
            W[e, end] = 1.0
            continue
        end
        j = searchsortedlast(ε, target)
        j = clamp(j, 1, N - 1)
        θ = (target - ε[j]) / (ε[j+1] - ε[j])
        W[e, j] = 1 - θ
        W[e, j+1] = θ
    end
    return W
end

"""
    build_conservative_shift_pair(ε, weights, δ)

Сдвиг на энергетической сетке методом конечных объёмов. Границы ячеек
проходят через середины отрезков между узлами. Крайние ячейки
ограничены первым и последним узлами. В `weights` передаются
соответствующие веса трапеций. Сдвинутая ячейка получает точное
перекрытие с исходными ячейками. Получается положительный
кусочно-постоянный консервативный перенос. При любом сдвиге и
неравномерной сетке `Diagonal(weights)*plus == minus'*Diagonal(weights)`
с точностью округления. За пределами окна значения равны нулю.
`loss_plus/minus` дают долю потерь на краях. Сдвиг применяется
без округления энергии, циклического замыкания и перенормировки строк.
"""
function build_conservative_shift_pair(
    ε::AbstractVector{<:Real},
    weights::AbstractVector{<:Real},
    δ::Real,
)
    N = length(ε)
    N >= 2 || throw(ArgumentError("at least two energy nodes are required"))
    length(weights) == N || throw(DimensionMismatch("energy weights differ"))
    all(isfinite, ε) && all(>(0), diff(ε)) && isfinite(δ) ||
        throw(ArgumentError("invalid energy grid or displacement"))
    edges = vcat(Float64(ε[1]), (ε[1:(end-1)] .+ ε[2:end]) ./ 2, Float64(ε[end]))
    widths = diff(edges)
    all(isfinite, weights) && all(>(0), weights) ||
        throw(ArgumentError("energy weights must be finite and positive"))
    # Uniform quadrature weights and midpoint differences differ by a few
    # ulps of the *node* scale on long grids. Comparing only relative to one
    # tiny cell width incorrectly rejects legitimate fine energy meshes.
    coordinate_roundoff = 32eps(Float64) * max(maximum(abs, ε), ε[end]-ε[1])
    all(abs.(weights .- widths) .<= coordinate_roundoff .+ 32eps(Float64) .* widths) ||
        throw(ArgumentError("weights must equal trapezoidal control-volume widths"))
    if iszero(δ)
        # A floating-point midpoint can coincide with a node on a one-ULP span.
        # The zero translation is exact even in cells with rounded boundaries.
        identity = Matrix{Float64}(I, N, N)
        return (
            plus = identity,
            minus = copy(identity),
            loss_plus = zeros(N),
            loss_minus = zeros(N),
            weighted_adjoint_residual = 0.0,
            discretization = :finite_volume_piecewise_constant,
        )
    end
    plus = zeros(Float64, N, N)
    for i = 1:N, j = 1:N
        overlap = max(0.0, min(edges[i+1] + δ, edges[j+1]) - max(edges[i] + δ, edges[j]))
        plus[i, j] = overlap / weights[i]
    end
    minus = Matrix(Diagonal(1 ./ weights) * plus' * Diagonal(weights))
    return (
        plus = plus,
        minus = minus,
        loss_plus = max.(0.0, 1 .- vec(sum(plus; dims = 2))),
        loss_minus = max.(0.0, 1 .- vec(sum(minus; dims = 2))),
        weighted_adjoint_residual = norm(
            Diagonal(weights) * plus - minus' * Diagonal(weights),
        ),
        discretization = :finite_volume_piecewise_constant,
    )
end

"""
Применить плотную матрицу энергетического сдвига к полю размера
`(N_E,N_k,N_b,N_b)`.
См. [периодичность в поле](@ref theory-periodicity)
и [уравнение энергетического сдвига](@ref eq-energy-shift).
"""
function apply_energy_shift(W::AbstractMatrix{<:Real}, X::AbstractArray{<:Number,4})
    NE, Nk, Nb, Nb2 = size(X)
    Nb == Nb2 || throw(DimensionMismatch("last two axes must be square"))
    size(W) == (NE, NE) || throw(DimensionMismatch("shift matrix has wrong shape"))
    Y = zeros(promote_type(eltype(W), eltype(X)), size(X))
    for m = 1:Nk, a = 1:Nb, b = 1:Nb
        Y[:, m, a, b] .= W * view(X, :, m, a, b)
    end
    return Y
end

function _empty_selfenergy(NE::Int, Nk::Int, Nb::Int)
    shape = (NE, Nk, Nb, Nb)
    return SelfEnergyFamily(
        zeros(ComplexF64, shape),
        zeros(ComplexF64, shape),
        zeros(ComplexF64, shape),
    )
end

function _embedding_component(T::AbstractMatrix, shifted::AbstractArray{<:Number,4})
    NE, Nk, Nb, _ = size(shifted)
    Σ = zeros(ComplexF64, NE, Nk, Nb, Nb)
    for e = 1:NE, m = 1:Nk
        Σ[e, m, :, :] .= T * Matrix(view(shifted, e, m, :, :)) * T'
    end
    return Σ
end

"""
    embedding_self_energy(problem, green)

Вычислить приближение обратной связи через объёмную функцию Грина
во всех трёх компонентах Келдыша. Возвращает `(total, plus, minus)`.
Каждое семейство имеет размер `(N_E,N_k,N_b,N_b)`.

Объёмная функция Грина соседней ячейки отличается от функции открытого
края цепочки. Приближение доступно для сравнительных расчётов.
Независимый эталон открытой цепочки даёт `finite_chain_green`.

Реализует [EQ-EMBED-001](@ref eq-embedding). См. расположение соседних
периодов в [главе о периодичности в поле](@ref theory-periodicity).
"""
function embedding_self_energy(problem::NEGFProblem, green::GreenState)
    bp = problem.basis
    arrays = ((green.Gᴿ, :Σᴿ), (green.Gˡ, :Σˡ), (green.Gᵍ, :Σᵍ))
    plus_values = Dict{Symbol,Array{ComplexF64,4}}()
    minus_values = Dict{Symbol,Array{ComplexF64,4}}()
    for (G, name) in arrays
        plus_values[name] = _embedding_component(bp.T₊, apply_energy_shift(problem.W₊ᴱᵖ, G))
        minus_values[name] =
            _embedding_component(bp.T₋, apply_energy_shift(problem.W₋ᴱᵖ, G))
    end
    plus = SelfEnergyFamily(plus_values[:Σᴿ], plus_values[:Σˡ], plus_values[:Σᵍ])
    minus = SelfEnergyFamily(minus_values[:Σᴿ], minus_values[:Σˡ], minus_values[:Σᵍ])
    total = SelfEnergyFamily(plus.Σᴿ + minus.Σᴿ, plus.Σˡ + minus.Σˡ, plus.Σᵍ + minus.Σᵍ)
    return total, plus, minus
end

"""
    finite_chain_green(energy, onsite, couplings; sigma_retarded,
                       sigma_lesser, sigma_greater=nothing, centre, return_full=false)

Независимый эталон на конечной открытой блочной цепочке.
`couplings[j]` — фактический блок гамильтониана `H[j,j+1]`.
Полевые сдвиги входят в `onsite[j]` без округления по сетке.
Локальные собственные энергии рассеяния и резервуара блочно-диагональны.
Левый и правый открытые края исключаются по отдельности точными
дополнениями Шура с меньшими и большими членами инжекции.

Уширение задаётся через все три компоненты собственной энергии.
Если большая компонента опущена, она восстанавливается по тождеству
Келдыша. Возвращаются `retarded/lesser/greater` центрального блока,
две граничные собственные энергии и, по запросу, независимые полные
обращённые матрицы для малых проверок. Рассеяние между ячейками
не учитывается. Для приближения бесконечной системы требуется
проверка по длине цепочки.
"""
function finite_chain_green(
    energy::Real,
    onsite::AbstractVector{<:AbstractMatrix},
    couplings::AbstractVector{<:AbstractMatrix};
    sigma_retarded = [zeros(ComplexF64, size(h)) for h in onsite],
    sigma_lesser = [zeros(ComplexF64, size(h)) for h in onsite],
    sigma_greater = nothing,
    centre::Integer = cld(length(onsite), 2),
    return_full::Bool = false,
)
    count = length(onsite)
    count > 0 && 1 <= centre <= count || throw(ArgumentError("invalid chain centre"))
    length(couplings) == count - 1 || throw(DimensionMismatch("chain couplings differ"))
    Nb = size(first(onsite), 1)
    Nb > 0 || throw(ArgumentError("empty chain block"))
    all(
        h ->
            size(h) == (Nb, Nb) &&
            all(isfinite, h) &&
            norm(h-h') <= 128eps(Float64)*max(norm(h), 1.0),
        onsite,
    ) || throw(ArgumentError("onsite blocks must be equally sized and Hermitian"))
    local_h = [Matrix{ComplexF64}((h+h')/2) for h in onsite]
    all(t -> size(t) == (Nb, Nb), couplings) ||
        throw(DimensionMismatch("coupling block differs"))
    for sigma in (sigma_retarded, sigma_lesser)
        length(sigma) == count && all(s -> size(s) == (Nb, Nb), sigma) ||
            throw(DimensionMismatch("local self-energy blocks differ"))
    end
    greater =
        sigma_greater === nothing ?
        [sigma_retarded[j] - sigma_retarded[j]' + sigma_lesser[j] for j = 1:count] :
        sigma_greater
    length(greater) == count && all(s -> size(s) == (Nb, Nb), greater) ||
        throw(DimensionMismatch("greater self-energy blocks differ"))
    eye = Matrix{ComplexF64}(I, Nb, Nb)
    zero_block = zeros(ComplexF64, Nb, Nb)
    function cavity(indices, direction)
        R = copy(zero_block)
        L = copy(zero_block)
        G = copy(zero_block)
        for j in indices
            coupling =
                direction == :left ? (j == 1 ? zero_block : couplings[j-1]') :
                (j == count ? zero_block : couplings[j])
            Rnew = inv(
                energy * eye - local_h[j] - sigma_retarded[j] - coupling * R * coupling',
            )
            Lnew = Rnew * (sigma_lesser[j] + coupling * L * coupling') * Rnew'
            Gnew = Rnew * (greater[j] + coupling * G * coupling') * Rnew'
            R, L, G = Rnew, Lnew, Gnew
        end
        return (retarded = R, lesser = L, greater = G)
    end
    left = cavity(1:(centre-1), :left)
    right = cavity(count:-1:(centre+1), :right)
    Tleft = centre == 1 ? zero_block : couplings[centre-1]'
    Tright = centre == count ? zero_block : couplings[centre]
    embedding(T, g) = (
        retarded = T * g.retarded * T',
        lesser = T * g.lesser * T',
        greater = T * g.greater * T',
    )
    minus = embedding(Tleft, left)
    plus = embedding(Tright, right)
    R = inv(
        energy * eye - local_h[centre] - sigma_retarded[centre] - minus.retarded -
        plus.retarded,
    )
    L = R * (sigma_lesser[centre] + minus.lesser + plus.lesser) * R'
    G = R * (greater[centre] + minus.greater + plus.greater) * R'
    full = nothing
    if return_full
        D = zeros(ComplexF64, count * Nb, count * Nb)
        SL, SG = similar(D), similar(D)
        fill!(SL, 0)
        fill!(SG, 0)
        for j = 1:count
            rows = ((j-1)*Nb+1):(j*Nb)
            D[rows, rows] .= energy * eye - local_h[j] - sigma_retarded[j]
            SL[rows, rows] .= sigma_lesser[j]
            SG[rows, rows] .= greater[j]
            if j < count
                next = (j*Nb+1):((j+1)*Nb)
                D[rows, next] .= -couplings[j]
                D[next, rows] .= -couplings[j]'
            end
        end
        fullR = inv(D)
        full =
            (retarded = fullR, lesser = fullR * SL * fullR', greater = fullR * SG * fullR')
    end
    return (retarded = R, lesser = L, greater = G, plus = plus, minus = minus, full = full)
end

"""Скалярная запаздывающая поверхностная функция Грина для ближайших соседей в верхней полуплоскости."""
function chain_surface_green(z::Complex, hopping::Number)
    imag(z) > 0 ||
        throw(ArgumentError("retarded argument must have positive imaginary part"))
    t = abs(hopping)
    t == 0 && return inv(z)
    root = sqrt(z - 2t) * sqrt(z + 2t)
    return 2 / (z + root)
end

"""
    cavity_embedding_self_energy(problem, local_scattering, h; periods=8)

Граничная собственная энергия открытой цепочки в полевой периодической
модели с локальным рассеянием. По обе стороны центральной ячейки
располагается по `periods` ячеек. В ячейке j гамильтониан равен
`h_j=h_0-j*Eperiod`, а три локальные собственные энергии —
`Σ_j(E)=Σ_0(E+j*Eperiod)`. Применяется та же нециклическая линейная
интерполяция. Возвращает `(total,plus,minus)` типа SelfEnergyFamily.

Вне дискретного энергетического окна локальная Σ равна нулю.
Сходимость проверяется по числу ячеек и ширине окна. Конечный размер
цепочки и отсутствие нелокального рассеяния ограничивают точность.
Функция служит эталоном для проверки корректности.
"""
function cavity_embedding_self_energy(
    problem::NEGFProblem,
    local_scattering::SelfEnergyFamily,
    h::AbstractArray{<:Number,3};
    periods::Int = 8,
    energy_shift::Symbol = :dense,
    worker_count::Int = 1,
)
    periods >= 1 ||
        throw(ArgumentError("cavity must include at least one neighbouring cell"))
    worker_count >= 1 || throw(ArgumentError("cavity worker_count must be positive"))
    energy_shift in (:dense, :sparse_plan, :conservative_pair) ||
        throw(ArgumentError("unsupported cavity energy shift"))
    NE, Nk, Nb, Nb2 = size(local_scattering.Σᴿ)
    Nb == Nb2 && size(h) == (Nk, Nb, Nb) ||
        throw(DimensionMismatch("cavity Hamiltonian differs"))
    size(local_scattering.Σˡ) == size(local_scattering.Σᵍ) == size(local_scattering.Σᴿ) ||
        throw(DimensionMismatch("cavity self-energy components differ"))
    ε = problem.grids.ε
    length(ε) == NE || throw(DimensionMismatch("cavity energy grid differs"))
    drop = _scaled_physics(problem.physical, problem.scales).Eᵖ
    plus, minus = _empty_selfenergy(NE, Nk, Nb), _empty_selfenergy(NE, Nk, Nb)
    eye = Matrix{ComplexF64}(I, Nb, Nb)
    zero_block = zeros(ComplexF64, Nb, Nb)
    edges = vcat(first(ε), (ε[1:(end-1)] .+ ε[2:end]) ./ 2, last(ε))
    function local_block(field, index, displacement, m)
        if energy_shift === :conservative_pair
            left, right = edges[index]+displacement, edges[index+1]+displacement
            width = problem.grids.wᴱ[index]
            value = copy(zero_block)
            first_source = clamp(searchsortedlast(edges, left), 1, NE)
            last_source = clamp(searchsortedfirst(edges, right), 1, NE)
            for j = first_source:last_source
                overlap = max(0.0, min(right, edges[j+1])-max(left, edges[j]))
                overlap == 0 && continue
                value .+= (overlap/width) .* view(field, j, m, :, :)
            end
            return value
        end
        target = ε[index]+displacement
        (target < ε[1] || target > ε[end]) && return copy(zero_block)
        target == ε[end] && return Matrix(view(field, NE, m, :, :))
        j = clamp(searchsortedlast(ε, target), 1, NE-1)
        fraction = (target-ε[j])/(ε[j+1]-ε[j])
        return (1-fraction) .* Matrix(view(field, j, m, :, :)) .+
               fraction .* Matrix(view(field, j+1, m, :, :))
    end
    couplings = [problem.basis.T₊ for _ = 1:(2periods)]
    function evaluate_block!(linear)
        e, m = (linear-1) % NE + 1, (linear-1) ÷ NE + 1
        onsite = [Matrix(view(h, m, :, :)) - j*drop*eye for j = (-periods):periods]
        sr = [local_block(local_scattering.Σᴿ, e, j*drop, m) for j = (-periods):periods]
        sl = [local_block(local_scattering.Σˡ, e, j*drop, m) for j = (-periods):periods]
        sg = [local_block(local_scattering.Σᵍ, e, j*drop, m) for j = (-periods):periods]
        result = finite_chain_green(
            ε[e],
            onsite,
            couplings;
            sigma_retarded = sr,
            sigma_lesser = sl,
            sigma_greater = sg,
            centre = periods+1,
        )
        plus.Σᴿ[e, m, :, :] .= result.plus.retarded
        plus.Σˡ[e, m, :, :] .= result.plus.lesser
        plus.Σᵍ[e, m, :, :] .= result.plus.greater
        minus.Σᴿ[e, m, :, :] .= result.minus.retarded
        minus.Σˡ[e, m, :, :] .= result.minus.lesser
        minus.Σᵍ[e, m, :, :] .= result.minus.greater
    end
    workers = min(worker_count, Base.Threads.nthreads(:default), NE*Nk)
    if workers == 1
        for linear = 1:(NE*Nk)
            evaluate_block!(linear)
        end
    else
        @sync for worker = 1:workers
            Base.Threads.@spawn for linear = worker:workers:(NE*Nk)
                evaluate_block!(linear)
            end
        end
    end
    total = SelfEnergyFamily(plus.Σᴿ + minus.Σᴿ, plus.Σˡ + minus.Σˡ, plus.Σᵍ + minus.Σᵍ)
    return total, plus, minus
end
