"""
    LinkedProblem(energy, energy_weights, radial_weights, modes, block_width,
                  offsets, voltage, reach, hamiltonian, hopping, anchor, kernels;
                  spin_degeneracy, current_scale, density_scale, target_dimless, energy_scale_eV=0.1)

Physical inputs for a finite Q-linked chain in the dimensionless units of the
packed solver. The local coordinate frame and translated LO weights live in
`kernels`. Hamiltonians are mode × mode × k; the hopping array has one entry
per physical cut (including both seams) and radial ring. The causal anchor is
rank × rank × k × channel in `COLLISION_CHANNELS` order.
"""
struct LinkedProblem{K<:LocalCollisionKernels}
    en::Vector{Float64}
    we::Vector{Float64}
    support::Vector{Float64}
    wk::Vector{Float64}
    weights::Matrix{Float64}
    geo::TailGeometry
    h::Array{ComplexF64,3}
    hops::Matrix{Float64}
    const_by_channel::Array{ComplexF64,4}
    v::K
    ne::Int
    nk::Int
    r::Int
    nb::Int
    nz::Int
    spin_degeneracy::Float64
    current_scale::Float64
    density_scale::Float64
    target_dimless::Float64
    shift_error::Float64
    energy_scale_eV::Float64
end

function LinkedProblem(energy, energy_weights, radial_weights, modes, block_width,
        offsets, voltage, reach, hamiltonian, hopping, anchor, kernels::LocalCollisionKernels;
        spin_degeneracy, current_scale, density_scale, target_dimless, taper_edges=nothing,
        energy_scale_eV::Real=0.1)
    return _linked_problem(Val(:raw),energy,energy_weights,radial_weights,modes,block_width,
        offsets,voltage,reach,hamiltonian,hopping,anchor,kernels;
        spin_degeneracy,current_scale,density_scale,target_dimless,taper_edges,energy_scale_eV)
end

# Ненулевое поле с LA допускается после проверки паспорта мер в
# _linked_cell_problem. Публичный конструктор LinkedProblem не выбирает маршрут.
function _linked_problem(route,energy,energy_weights,radial_weights,modes,block_width,
        offsets,voltage,reach,hamiltonian,hopping,anchor,kernels::LocalCollisionKernels;
        spin_degeneracy,current_scale,density_scale,target_dimless,taper_edges=nothing,
        energy_scale_eV::Real=0.1)
    support = tapered_support(energy,taper_edges)
    ne,nk = length(energy),length(radial_weights)
    length(energy_weights)==ne && !isempty(radial_weights) &&
        all(w->isfinite(w) && w>0,energy_weights) && all(w->isfinite(w) && w>0,radial_weights) ||
        throw(ArgumentError("physical weights must be positive and match the axes"))
    radial_weights == kernels.weights_k ||
        throw(ArgumentError("collision and transport radial weights differ"))
    all(s->isfinite(s) && s>0,(spin_degeneracy,current_scale,density_scale,target_dimless,energy_scale_eV)) ||
        throw(ArgumentError("invalid physical scales"))
    isfinite(voltage) || throw(ArgumentError("nonfinite period voltage"))
    la = kernels.la
    if !isnothing(la)
        iszero(voltage) || route===Val(:centers) ||
            throw(ArgumentError("assemble biased LA through linked_field_problem"))
        _check_la_cells(kernels,energy,energy_weights,radial_weights,voltage,support,energy_scale_eV)
    end
    q = kernels.coordinate_frame
    nz,r = size(q)
    m = size(modes,2)
    size(hamiltonian)==(m,m,nk) && size(hopping)==(nz+1,nk) &&
        size(anchor)==(r,r,nk,length(COLLISION_CHANNELS)) && size(kernels.lo_plus)==(ne,ne) ||
        throw(DimensionMismatch("linked inputs differ in geometry, channels, or measure"))
    all(isfinite,hopping) || throw(ArgumentError("nonfinite physical hopping"))
    all(isfinite,anchor) || throw(ArgumentError("nonfinite causal anchor"))
    geo = TailGeometry(modes,q,block_width,offsets,voltage,reach)
    @views for k in 1:nk
        block = hamiltonian[:,:,k]
        norm(block-block') <= 1e-12*max(norm(block),1e-300) ||
            throw(ArgumentError("non-Hermitian mode Hamiltonian at ring $k"))
    end
    @views for i in eachindex(geo.block_ranges), j in eachindex(geo.block_ranges)
        abs(i-j)<=geo.reach && continue
        rows,cols=geo.block_ranges[i],geo.block_ranges[j]
        norm(geo.metric[rows,cols])+norm(hamiltonian[rows,cols,:]) <= 1e-12 ||
            throw(ArgumentError("mode geometry exceeds declared half-bandwidth at block ($i,$j)"))
        any(b->norm(b[:,rows])*norm(b[:,cols])>1e-12,geo.bases) &&
            throw(ArgumentError("local sources exceed declared half-bandwidth at block ($i,$j)"))
    end
    shift_error = _checked_lo_adjoint(energy_weights,kernels.lo_plus,kernels.lo_minus)
    weights = (energy_weights*radial_weights').*(spin_degeneracy/(2π))
    return LinkedProblem(collect(Float64,energy),collect(Float64,energy_weights), support,
        collect(Float64,radial_weights),weights,geo,convert(Array{ComplexF64,3},hamiltonian),
        convert(Matrix{Float64},hopping),convert(Array{ComplexF64,4},anchor),kernels,
        ne,nk,r,Int(block_width),nz,Float64(spin_degeneracy),Float64(current_scale),
        Float64(density_scale),Float64(target_dimless),shift_error,Float64(energy_scale_eV))
end
