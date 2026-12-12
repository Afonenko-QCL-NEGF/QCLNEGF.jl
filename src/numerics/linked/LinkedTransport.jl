"""Finite-chain Q-linked transport with packed local collision sources."""
module LinkedTransport

using LinearAlgebra
using Roots: Bisection, find_zero
using SparseArrays: SparseMatrixCSC, sparse
using Unitful: ustrip, @u_str
using ..QCLDomain: SelfEnergyFamily, _C̄, CODATA
import ..QCLReferenceOperators as RefOps
import ..QCLNumerics as N

export LinkedDysonCounter, linked_dyson_count, LinkedProblem, LocalCollisionKernels, linked_fresh_map,
    project_linked, project_linked_uniform, project_linked_economical, linked_energy_transfers,
    LinkedEnergyRefinement, LinkedEnergyQuadrature, advance_linked, transfer_linked_radial_source,
    LinkedRadialRefinement, select_linked_radial, restrict_linked_radial,
    linked_spatial_probe, linked_reference_geometry, linked_reference_problem, linked_reference_kernels, linked_fermi_seed, select_linked_spatial_target, transfer_linked_spatial_source, COLLISION_CHANNELS

# Numerical stages carried over from the validated linked-map-9de1c83 release.
include("tail.jl")
include("reference_geometry.jl")
include("sheet_profiles.jl")
include("causal.jl")
include("energy_measure.jl")
include("inelastic_la.jl")
include("collision.jl")
include("reference_kernels.jl")
include("quadrature.jl")
include("radial_gauss.jl")
include("adaptive_quadrature.jl")
include("selected_rows.jl")
include("projection.jl")
include("direct_lo.jl")
include("map.jl")
include("cold_seed.jl")
include("equilibrium.jl")
include("field_step.jl")
include("energy_adaptation.jl")
include("radial_adaptation.jl")
include("radial_selection.jl")
include("spatial_adaptation.jl")
include("spatial_selection.jl")

end
