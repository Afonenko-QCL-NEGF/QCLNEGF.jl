"""Finite-chain Q-linked transport with packed local collision sources."""
module LinkedTransport

using LinearAlgebra
using SparseArrays: SparseMatrixCSC, sparse
using ..QCLDomain: SelfEnergyFamily
import ..QCLNumerics as N

export LinkedProblem, LocalCollisionKernels, linked_fresh_map,
    project_linked, project_linked_uniform, project_linked_economical, linked_energy_transfers,
    LinkedEnergyRefinement, LinkedEnergyQuadrature, advance_linked, transfer_linked_radial_source,
    LinkedRadialRefinement, select_linked_radial, restrict_linked_radial,
    linked_spatial_probe, select_linked_spatial_target, transfer_linked_spatial_source, COLLISION_CHANNELS

# Numerical stages carried over from the validated linked-map-9de1c83 release.
include("tail.jl")
include("causal.jl")
include("energy_measure.jl")
include("collision.jl")
include("quadrature.jl")
include("adaptive_quadrature.jl")
include("selected_rows.jl")
include("projection.jl")
include("direct_lo.jl")
include("map.jl")
include("energy_adaptation.jl")
include("radial_adaptation.jl")
include("radial_selection.jl")
include("spatial_adaptation.jl")
include("spatial_selection.jl")

end
