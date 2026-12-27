"""Finite-chain Q-linked transport with packed local collision sources."""
module LinkedTransport

using LinearAlgebra
using SHA: sha256
using Roots: Bisection, find_zero
using SparseArrays: SparseMatrixCSC, sparse
using Unitful: ustrip, @u_str
using ..QCLDomain: SelfEnergyFamily, _C̄, CODATA
import ..QCLReferenceOperators as RefOps
import ..QCLNumerics as N

# Данные, геометрия, меры и операторы для всех путей.
export LinkedDysonCounter, linked_dyson_count, LinkedProblem, LocalCollisionKernels,
    linked_energy_transfers, linked_reference_geometry, linked_reference_problem,
    linked_reference_kernels, COLLISION_CHANNELS

# Вспомогательные операции для наблюдения за входом свободного шага.
public pack_hermitian!, unpack_hermitian!, mul_packed_pv!

include("tail.jl")
include("gauss.jl")
include("causal.jl")
include("energy_measure.jl")
include("inelastic_la.jl")
include("collision.jl")
include("radial_kernel.jl")
include("problem.jl")
include("source_residual.jl")
include("reference_geometry.jl")
include("impurity_radial.jl")
include("reference_kernels.jl")
include("sheet_profiles.jl")
include("radial_gauss.jl")

# Одна мера по центрам ячеек. Свободные шаги сохраняют независимость L и U.
include("guarded_la.jl")
include("equilibrium.jl")
include("kinetic_plan.jl")
include("field_la_guard.jl")
include("field_step.jl")
include("field_phase.jl")

# Равновесие на мнимой оси в открытой цепи БДД.
include("bdd_refinement.jl")
include("bdd_geometry.jl")
include("bdd_basis_audit.jl")
include("matsubara_transfer.jl")
include("matsubara_scattering.jl")
include("matsubara_resolvent.jl")
include("matsubara_equilibrium.jl")
include("thermal_contour.jl")
include("spectral_charge.jl")
include("spectral_cells.jl")
include("spectral_measure.jl")
include("contour_check.jl")
include("field_chain.jl")
include("field_shared_contacts.jl")
include("field_dispersion.jl")
include("field_scattering.jl")
include("field_observables.jl")
include("field_boundary.jl")
include("field_map.jl")
export linked_causal_lines, linked_bdd_causal_step, linked_bdd_causal_nodes, linked_bdd_radial_rule
include("field_causal_lines.jl")
include("field_smooth_width.jl")
include("field_energy_return.jl")
include("bdd_thermal_scatter.jl")
include("bdd_thermal_inject.jl")
include("bdd_causal_currents.jl")
include("bdd_blocks.jl")
include("bdd_causal_step.jl")
include("field_area_source.jl")
include("field_area_lattice.jl")
include("bdd_area_lines.jl")
include("bdd_area_refine.jl")
include("bdd_area_potential.jl")
include("bdd_area_root.jl")
include("bdd_contour_charge.jl")
include("bdd_width_contour.jl")
include("bdd_width_dispersion.jl")
export linked_bdd_width_storage, linked_bdd_width_lines
include("bdd_width_columns.jl")
include("bdd_width_lines.jl")
export linked_bdd_pack_width!, linked_bdd_width_batch, linked_bdd_width_return
include("bdd_strip_moments.jl")
include("bdd_strip_scatter.jl")
include("bdd_strip_return.jl")
include("bdd_width_batch.jl")
include("bdd_width_step.jl")
include("bdd_width_joint.jl")
include("bdd_width_acceleration.jl")
include("bdd_width_prepare.jl")
include("bdd_area_transfer.jl")
include("bdd_area_step.jl")
export linked_bdd_causal_mass
include("bdd_mass_contour.jl")
include("field_band_reference.jl")
include("field_band_measure.jl")
include("bdd_causal_mass.jl")
export linked_bdd_thermal_measure
include("bdd_thermal_measure.jl")
include("field_frozen_mu.jl")
include("field_coordinate.jl")
include("field_band.jl")
include("field_kinetic.jl")
include("field_spectral.jl")
include("field_elastic.jl")
include("field_mixing.jl")
include("field_adaptive.jl")
include("field_iteration.jl")
include("field_zero.jl")
include("field_zero_audit.jl")
include("field_zero_optical.jl")
include("field_free_zero.jl")
include("field_vertex.jl")
include("field_vertex_power.jl")
include("field_vertex_window.jl")
include("field_vertex_bound.jl")
include("field_vertex_audit.jl")
include("field_mass.jl")
include("bdd_axes.jl")
include("spectral_extension.jl")
include("spectral_kinetics.jl")
include("spectral_resolution.jl")
include("field_spectral_charge.jl")
include("field_cell_charge.jl")
include("field_ring_average.jl")
include("field_shared_response.jl")
include("field_shared_scaling.jl")
include("field_shared_band.jl")
include("field_shared_family.jl")
include("field_shared_limits.jl")
include("bdd_area_shared.jl")
include("bdd_area_kinetic.jl")
include("bdd_area_constrained.jl")
include("field_constrained.jl")
include("bdd_source_history.jl")
include("bdd_source_iteration.jl")
include("bdd_source_prepare.jl")
export linked_radial_sources, linked_radial_step
include("field_radial_sources.jl")
export linked_radial_lines, linked_radial_weights, linked_radial_vertex, linked_radial_product
include("field_radial_vertex.jl")
include("field_annular_resolvent.jl")
include("field_annular_gauss.jl")
include("field_annular_poles.jl")
export linked_resonance_integral, linked_resonance_budget,
    linked_annular_group, linked_annular_resolution, linked_annular_reference, linked_annular_update
include("field_annular_control.jl")
include("field_annular_chain.jl")
include("field_annular_group.jl")
include("field_annular_budget.jl")
include("field_annular_update.jl")
include("field_pair_resolution.jl")
include("field_cell_feedback.jl")
include("field_handoff.jl")
include("bdd_quadrature_plan.jl")
include("bdd_quadrature_controls.jl")
include("bdd_quadrature.jl")
include("bdd_joint_plan.jl")
include("bdd_joint_step.jl")
include("bdd_joint.jl")
include("bdd_replay_cache.jl")
include("bdd_cell_replay.jl")
include("bdd_replay.jl")

# Совместимость с проектируемым отображением и переносом состояния.
export linked_fermi_seed, linked_fresh_map, project_linked, project_linked_uniform,
    project_linked_economical, LinkedEnergyRefinement, LinkedEnergyQuadrature,
    advance_linked, transfer_linked_radial_source, LinkedRadialRefinement,
    select_linked_radial, restrict_linked_radial, linked_spatial_probe,
    select_linked_spatial_target, transfer_linked_spatial_source

include("quadrature.jl")
include("adaptive_quadrature.jl")
include("selected_rows.jl")
include("projection.jl")
include("direct_lo.jl")
include("map.jl")
include("cold_seed.jl")
include("energy_adaptation.jl")
include("radial_adaptation.jl")
include("radial_selection.jl")
include("spatial_adaptation.jl")
include("spatial_selection.jl")

include("bdd_panels.jl")
include("bdd_tails.jl")
include("bdd_field_probe.jl")

include("modular_space.jl")
include("modular_space_band.jl")
include("modular_scatter.jl")
include("modular_sigma.jl")
include("modular_power.jl")
include("modular_line.jl")
include("modular_problem.jl")
include("modular_step.jl")
include("modular_fill_start.jl")
include("modular_iteration.jl")
include("modular_wfast.jl")
include("modular_diagonal.jl")
include("modular_diagonal_scatter.jl")
include("modular_diagonal_sigma.jl")
include("modular_diagonal_iteration.jl")
include("modular_diagonal_tangent.jl")
include("modular_block.jl")
include("modular_block_scatter.jl")
include("modular_mass.jl")
include("modular_field_mass.jl")
include("modular_groups.jl")
include("modular_diagonal_newton.jl")
include("modular_offset.jl")
include("modular_cell_phase.jl")
include("modular_cell_probe.jl")
include("modular_cell_guard.jl")
include("modular_cell_rules.jl")
include("modular_cell_coverage.jl")
include("modular_cell_collect.jl")
include("modular_cell_integral.jl")
include("modular_cell_iteration.jl")
include("modular_cell_diagonal_green.jl")
include("modular_cell_diagonal_node.jl")
include("modular_cell_diagonal_reuse.jl")

end
