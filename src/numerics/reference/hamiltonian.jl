function _face_inverse_mass(m_left::Real, m_right::Real)
    return 2.0 / (m_left + m_right)
end

"""
    build_bdd_hamiltonian(Eᶜ, mᶻᵣ, Δx, C̄; U=zeros, boundary=:dirichlet)

Построить полную плотную вещественную симметричную матрицу БенДэниела —
Дьюка. Ненулевые внедиагональные элементы лежат только на соседних
диагоналях. Полная матрица формируется перед вызовом стандартного
решателя плотной эрмитовой задачи на собственные значения.

Реализует [EQ-BDD-001](@ref eq-bdd-matrix).
См. [гамильтониан БенДэниела — Дьюка и базис](@ref theory-basis).
"""
function build_bdd_hamiltonian(
    Eᶜ::AbstractVector{<:Real},
    mᶻᵣ::AbstractVector{<:Real},
    Δx::Real,
    C̄::Real;
    U::AbstractVector{<:Real} = zeros(length(Eᶜ)),
    boundary::Symbol = :dirichlet,
)
    N = length(Eᶜ)
    length(mᶻᵣ) == N == length(U) || throw(DimensionMismatch("profile lengths differ"))
    boundary in (:dirichlet, :periodic) || throw(ArgumentError("unknown boundary"))
    H = zeros(Float64, N, N)
    t = zeros(Float64, N - 1)
    for g = 1:(N-1)
        t[g] = C̄ * _face_inverse_mass(mᶻᵣ[g], mᶻᵣ[g+1]) / Δx^2
        H[g, g+1] = H[g+1, g] = -t[g]
    end
    t_left = C̄ / (mᶻᵣ[1] * Δx^2)
    t_right = C̄ / (mᶻᵣ[end] * Δx^2)
    for g = 1:N
        left = g == 1 ? t_left : t[g-1]
        right = g == N ? t_right : t[g]
        H[g, g] = Eᶜ[g] + U[g] + left + right
    end
    if boundary === :periodic
        tseam = C̄ * _face_inverse_mass(mᶻᵣ[end], mᶻᵣ[1]) / Δx^2
        H[1, 1] += tseam - t_left
        H[end, end] += tseam - t_right
        H[1, end] = H[end, 1] = -tseam
    end
    return H
end

# The two half-cell resistances add in series. The Hamiltonian acts
# on cell-normalized coefficients sqrt(width)*envelope.
_bdd_conductance(ml,mr,wl,wr,C) = 2C/(ml*wl+mr*wr)

function build_bdd_hamiltonian(
    edge::AbstractVector{<:Real},
    mass::AbstractVector{<:Real},
    widths::AbstractVector{<:Real},
    C::Real;
    U::AbstractVector{<:Real}=zeros(length(edge)),
    boundary::Symbol=:dirichlet,
)
    N = length(edge)
    length(mass)==N==length(widths)==length(U) && N>=3 ||
        throw(DimensionMismatch("nonuniform BDD needs at least three matching cells"))
    boundary in (:dirichlet,:periodic) || throw(ArgumentError("unknown boundary"))
    all(x->isfinite(x) && x>0,widths) && all(x->isfinite(x) && x>0,mass) ||
        throw(ArgumentError("BDD masses and cell widths must be finite and positive"))
    all(==(first(widths)),widths) &&
        return build_bdd_hamiltonian(edge,mass,first(widths),C;U,boundary)
    H = Matrix(Diagonal(Float64.(edge .+ U)))
    function add_face!(left,right)
        wl,wr = widths[left],widths[right]
        conductance = _bdd_conductance(mass[left],mass[right],wl,wr,C)
        H[left,left] += conductance/wl
        H[right,right] += conductance/wr
        H[left,right] = H[right,left] = -conductance/sqrt(wl*wr)
    end
    for left in 1:N-1
        add_face!(left,left+1)
    end
    if boundary === :periodic
        add_face!(N,1)
    else
        # Same zero-value ghost-centre convention as the uniform operator.
        H[1,1] += C/(mass[1]*widths[1]^2)
        H[N,N] += C/(mass[N]*widths[N]^2)
    end
    return H
end

# Open-chain form of the same cell-normalized operator. Retaining the
# tridiagonal storage permits selected eigenpairs of long physical windows.
function _open_bdd_operator(edge, mass, widths, C)
    cells = length(edge)
    length(mass) == length(widths) == cells && cells >= 3 ||
        throw(DimensionMismatch("open BDD requires at least three matching cells"))
    diagonal_values = Float64.(edge)
    off_diagonal = zeros(cells-1)
    if all(==(first(widths)),widths)
        dx = first(widths)
        hopping = [C*_face_inverse_mass(mass[g],mass[g+1])/dx^2 for g in 1:cells-1]
        for g in 1:cells
            left = g == 1 ? C/(mass[1]*dx^2) : hopping[g-1]
            right = g == cells ? C/(mass[end]*dx^2) : hopping[g]
            diagonal_values[g] += left+right
        end
        off_diagonal .= .-hopping
    else
        for i in 1:cells-1
            left,right = widths[i],widths[i+1]
            conductance = _bdd_conductance(mass[i],mass[i+1],left,right,C)
            diagonal_values[i] += conductance/left
            diagonal_values[i+1] += conductance/right
            off_diagonal[i] = -conductance/sqrt(left*right)
        end
        diagonal_values[1] += C/(mass[1]*widths[1]^2)
        diagonal_values[end] += C/(mass[end]*widths[end]^2)
    end
    return SymTridiagonal(diagonal_values,off_diagonal)
end

function build_bdd_hamiltonian(
    profiles::MaterialProfiles,
    grids::ModelGrids,
    scales::ScaleSystem;
    U = zeros(length(grids.x)),
    boundary = :dirichlet,
)
    return build_bdd_hamiltonian(
        profiles.Eᶜ,
        profiles.mᶻᵣ,
        grids.wˣ,
        _C̄(scales);
        U = U,
        boundary = boundary,
    )
end

function _boundary_hopping(
    profiles::MaterialProfiles,
    grids::ModelGrids,
    scales::ScaleSystem,
)
    wl,wr = last(grids.wˣ),first(grids.wˣ)
    wl == wr && return _C̄(scales) * _face_inverse_mass(last(profiles.mᶻᵣ),first(profiles.mᶻᵣ))/wl^2
    return _bdd_conductance(last(profiles.mᶻᵣ),first(profiles.mᶻᵣ),wl,wr,_C̄(scales)) /
        sqrt(wl*wr)
end
