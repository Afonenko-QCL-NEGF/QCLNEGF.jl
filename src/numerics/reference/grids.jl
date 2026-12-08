# Resolve compulsory physical faces before choosing any cell centres. Coordinates
# declared twice (for example as an IFR and a material boundary) are one face.
function _required_spatial_faces(p, s)
    layer_edges = [0.; cumsum(scaled_value(layer.d, s, :length) for layer in p.layers)]
    all(>(0), diff(layer_edges)) || throw(ArgumentError("layer widths are below coordinate precision"))
    tolerance = 16eps(Float64)*last(layer_edges)
    faces = copy(layer_edges)
    for position in sort([scaled_value(z, s, :length) for z in p.interfaces])
        isfinite(position) && -tolerance <= position <= last(layer_edges) + tolerance ||
            throw(ArgumentError("interface lies outside the physical period: $position"))
        right = clamp(searchsortedfirst(layer_edges, position), 2, length(layer_edges))
        min(abs(position-layer_edges[right-1]), abs(position-layer_edges[right])) <= tolerance && continue
        # All material faces are already present, and additional interfaces are ordered.
        length(faces) > length(layer_edges) && abs(position-last(faces)) <= tolerance && continue
        push!(faces, position)
    end
    sort!(faces)
    layer_ends = [searchsortedfirst(faces, edge)-1 for edge in layer_edges[2:end]]
    return faces, layer_ends, tolerance
end

# Assign the nearest nominal mesh index to each required face, leaving a cell
# for each subsequent interval even when layers are thinner than a nominal cell.
function _spatial_interval_counts(faces, total)
    intervals = length(faces)-1
    total >= intervals || throw(ArgumentError("$total spatial cells cannot resolve $intervals physical intervals"))
    counts = Vector{Int}(undef, intervals)
    previous = 0
    for i in 1:intervals
        fraction = (faces[i+1]-first(faces))/(last(faces)-first(faces))
        index = clamp(round(Int, fraction*total), previous+1, total-(intervals-i))
        counts[i] = index-previous
        previous = index
    end
    return counts
end

function _spatial_layout(p, n, s)
    faces, layer_ends, tolerance = _required_spatial_faces(p, s)
    if isnothing(n.spatial_layer_cells)
        counts = _spatial_interval_counts(faces, n.N_z)
    else
        explicit = n.spatial_layer_cells
        length(explicit) == length(layer_ends) ||
            throw(DimensionMismatch("spatial layer counts must match the physical layers"))
        all(>(0), explicit) && sum(big, explicit) == n.N_z ||
            throw(ArgumentError("positive spatial layer cell counts must sum to N_z"))
        counts = Int[]
        previous = 0
        for (layer, last_interval) in enumerate(layer_ends)
            append!(counts, _spatial_interval_counts(view(faces, previous+1:last_interval+1), explicit[layer]))
            previous = last_interval
        end
    end
    return (; faces, counts, layer_ends, tolerance)
end

function _check_spatial_grid_faces(x, widths, layout)
    left = x .- widths./2
    right = x .+ widths./2
    all(>(0), right .- left) &&
        all(abs.(left[2:end] .- right[1:end-1]) .<= layout.tolerance) ||
        throw(ArgumentError("spatial cell edges must be contiguous and have positive widths"))
    actual = [left; last(right)]
    all(>(0), diff(actual)) || throw(ArgumentError("spatial faces must be strictly increasing"))
    previous = 0
    for face in layout.faces
        first_match = searchsortedfirst(actual, face-layout.tolerance)
        last_match = searchsortedlast(actual, face+layout.tolerance)
        previous < first_match == last_match <= length(actual) ||
            throw(ArgumentError("physical interface at $face requires one distinct spatial face"))
        previous = first_match
    end
    return nothing
end

function _spatial_cell_faces(layout, quotas)
    faces = [0.]
    if !isnothing(quotas)
        # Preserve the previous layer-local arithmetic when its authored
        # quotas already put every extra interface on a face.
        start = 1
        for (finish, cells) in zip(layout.layer_ends .+ 1, quotas)
            append!(faces, Iterators.drop(range(layout.faces[start], layout.faces[finish]; length=cells+1), 1))
            start = finish
        end
        mandatory_indices = [1; cumsum(layout.counts) .+ 1]
        all(abs.(faces[mandatory_indices] .- layout.faces) .<= layout.tolerance) && return faces
        resize!(faces, 1)
    end
    for (i, cells) in enumerate(layout.counts)
        append!(faces, Iterators.drop(range(layout.faces[i], layout.faces[i+1]; length=cells+1), 1))
    end
    return faces
end

"""
    spatial_layer_counts(physical, numerical, scales=ScaleSystem())

Вернуть фактическое число ячеек в каждом авторском слое. При заданном общем
числе ячеек ближайшие к равномерной сетке индексы выбираются так, чтобы каждый
слой и каждый интервал между явно заданными интерфейсами получил хотя бы одну
ячейку. Явные квоты `spatial_layer_cells` сохраняются внутри каждого слоя.
"""
function spatial_layer_counts(p::PhysicalParameters, n::NumericalParameters, s::ScaleSystem=ScaleSystem())
    layout = _spatial_layout(p, n, s)
    return diff([0; cumsum(layout.counts)[layout.layer_ends]])
end

"""
    build_grids(physical, numerical, scales=ScaleSystem())

Построить координатную сетку с узлами в центрах ячеек, трапециевидные
квадратуры по энергии и продольному импульсу, кольцевые веса радиального
импульса и периодическую угловую сетку. Все значения безразмерны.
Порядок осей задаёт [контракт массивов](@ref array-contracts).
См. [физические границы и единицы](@ref full-input-contract).
"""
function build_grids(
    p::PhysicalParameters,
    n::NumericalParameters,
    s::ScaleSystem = ScaleSystem(),
)
    sp = _scaled_physics(p, s)
    layout = _spatial_layout(p, n, s)
    Δx = sp.Lp / n.N_z
    nominal_faces = cumsum(layout.counts) .* Δx
    aligned = all(abs.(layout.faces[2:end] .- nominal_faces) .<= layout.tolerance)
    if isnothing(n.spatial_layer_cells) && aligned
        x = [(g - 0.5) * Δx for g = 1:n.N_z]
        wˣ = fill(Δx, n.N_z)
    else
        faces = _spatial_cell_faces(layout,n.spatial_layer_cells)
        wˣ = diff(faces)
        all(>(0), wˣ) || throw(ArgumentError("spatial mesh has nonpositive cell widths"))
        x = faces[1:end-1] .+ wˣ./2
    end
    _check_spatial_grid_faces(x, wˣ, layout)

    εmin = (_electronvolts(n.E_min) - _electronvolts(p.E_ref)) / s.E₀_eV
    εmax = (_electronvolts(n.E_max) - _electronvolts(p.E_ref)) / s.E₀_eV
    ε = collect(range(εmin, εmax; length = n.N_E))
    Δε = (εmax - εmin) / (n.N_E - 1)
    wᴱ = fill(Δε, n.N_E)
    wᴱ[[1, end]] ./= 2
    margin = scaled_value(n.M_E, s, :energy)
    trusted_energy = BitVector((ε .>= εmin + margin) .& (ε .<= εmax - margin))

    κmax = scaled_value(n.k_max, s, :wavenumber)
    κ = isnothing(n.radial_fractions) ? collect(range(0.0,κmax;length=n.N_k)) :
        κmax .* n.radial_fractions
    boundaries = zeros(Float64, n.N_k + 1)
    boundaries[1] = 0.0
    for m = 2:n.N_k
        boundaries[m] = (κ[m-1] + κ[m]) / 2
    end
    boundaries[end] = κmax
    wᵏ = [(boundaries[m+1]^2 - boundaries[m]^2) / (4π) for m = 1:n.N_k]

    qmax = scaled_value(n.qz_max, s, :wavenumber)
    qᶻ = collect(range(-qmax, qmax; length = n.N_qz))
    Δq = 2qmax / (n.N_qz - 1)
    wᑫᶻ = fill(Δq, n.N_qz)
    wᑫᶻ[[1, end]] ./= 2
    φ = [2π * (r - 1) / n.N_φ for r = 1:n.N_φ]

    return ModelGrids(x, wˣ, ε, wᴱ, trusted_energy, κ, wᵏ, qᶻ, wᑫᶻ, φ)
end

"""
    build_profiles(physical, numerical, scales, grids)

Сопоставить слои структуры с центрами ячеек. Донорный профиль
перенормируется на фактической сетке так, что `dot(wˣ,Nᴰ) == Nᴰ²ᴰ`
с точностью округления.
См. [паспорт структуры](@ref theory-reference2019)
и [контракт массивов](@ref array-contracts).
"""
function build_profiles(
    p::PhysicalParameters,
    n::NumericalParameters,
    s::ScaleSystem,
    grids::ModelGrids,
)
    right_edges = cumsum(scaled_value(layer.d, s, :length) for layer in p.layers)
    N = n.N_z
    Eᶜ = zeros(Float64, N)
    mᶻᵣ = zeros(Float64, N)
    m_parallelᵣ = zeros(Float64, N)
    εᵣ = zeros(Float64, N)
    x_Al = zeros(Float64, N)
    layer_index = zeros(Int, N)
    χᴰ = zeros(Float64, N)
    Eref = _electronvolts(p.E_ref)
    for g = 1:N
        # Half-open layer convention: z_left <= z < z_right.  An exactly
        # coincident interface therefore belongs to the layer on its right.
        ℓ = min(searchsortedlast(right_edges, grids.x[g]) + 1, length(p.layers))
        layer = p.layers[ℓ]
        layer_index[g] = ℓ
        Eᶜ[g] = (_electronvolts(layer.Eᶜ) - Eref) / s.E₀_eV
        mᶻᵣ[g] = layer.mᶻᵣ
        m_parallelᵣ[g] = layer.m_parallelᵣ
        εᵣ[g] = layer.εᵣ
        x_Al[g] = layer.x_Al
        χᴰ[g] = layer.doped ? 1.0 : 0.0
    end
    normalization = dot(grids.wˣ, χᴰ)
    normalization > 0 || throw(ArgumentError("no doped grid cells were selected"))
    Nᴰ²ᴰ = scaled_value(ionized_sheet_density(p), s, :sheet_density)
    Nᴰ = Nᴰ²ᴰ .* χᴰ ./ normalization
    return MaterialProfiles(Eᶜ, mᶻᵣ, m_parallelᵣ, εᵣ, Nᴰ, x_Al, layer_index)
end
