"""
    linked_reference_geometry(physical, numerical, scales, grids, profiles;
                              localization, local_rank, projection_tolerance, coordinates=false)

Build an open full-window mode frame and its common coordinate subspace for
linked transport. The returned frame uses cell-normalized coordinates. The
Hamiltonian and both current seams come from the same BDD operator. The
reported projection loss is a representation diagnostic for the window
modes, independent of scattering and stationarity.

При `coordinates=true` используйте `local_rank=n.N_z`. В этом случае
локальная рама — единичная матрица в координатах с множителем √w.
Модальное окно по-прежнему задаёт опорный гамильтониан. Для цепи БДД
не нужно расширять координатную раму зондами (`interface_count=0`).
"""
function linked_reference_geometry(p, n, s, grids, profiles;
        localization::Symbol=:pzp_tails, local_rank::Int,
        projection_tolerance::Real, coordinates::Bool=false)
    localization in (:pzp_tails,:wannier_stark) ||
        throw(ArgumentError("linked open-window geometry requires a Dirichlet reference localization"))
    n.N_b <= local_rank <= n.N_z ||
        throw(ArgumentError("linked local rank must be between the modes and the coordinate cells per period"))
    !coordinates || local_rank==n.N_z ||
        throw(ArgumentError("координатная рама требует полного числа ячеек периода"))
    isfinite(projection_tolerance) && 0 <= projection_tolerance < 1 ||
        throw(ArgumentError("linked mode projection tolerance must be in [0, 1)"))
    length(grids.x) == n.N_z || throw(DimensionMismatch("linked reference coordinates differ"))
    _check_linked_period(p,s,grids,n.N_z)
    reference = RefOps.build_multiperiod_reference_basis(p,n,s,grids,profiles;localization)
    modes = reference.transform
    per_period = reshape(modes,n.N_z,:)
    decomposition = svd(per_period)
    nvectors = size(decomposition.U,2)
    local_frame = if coordinates
        Matrix{ComplexF64}(I,n.N_z,n.N_z)
    elseif local_rank <= nvectors
        decomposition.U[:,1:local_rank]
    else
        qr(decomposition.U).Q * Matrix{ComplexF64}(I,n.N_z,local_rank)
    end
    residual = per_period - local_frame * (local_frame' * per_period)
    loss = norm(residual) / norm(per_period)
    mode_loss = [norm(view(residual,:,(m-1)*reference.periods .+ (1:reference.periods))) /
        norm(view(modes,:,m)) for m in axes(modes,2)]
    maximum_mode_loss = maximum(mode_loss)
    maximum_mode_loss <= projection_tolerance ||
        throw(ArgumentError("linked maximum mode projection loss $maximum_mode_loss exceeds $projection_tolerance"))
    physics = N._scaled_physics(p,s)
    static = reference.hamiltonian
    if !reference.field_included
        static -= physics.F .* (reference.position - physics.z₀ .* reference.overlap)
    end
    nk = length(grids.κ)
    dimensions = size(static)
    hamiltonian = Array{ComplexF64}(undef,dimensions...,nk)
    for k in 1:nk
        @views hamiltonian[:,:,k] .= static .+
            (_C̄(s)*grids.κ[k]^2) .* reference.inverse_parallel_mass
    end
    rows = reference.central_rows
    faces = first(rows)-1:last(rows)
    hopping = [reference.real_space_hamiltonian[i,i+1] for i in faces]
    return (
        (;modes,local_frame,hamiltonian,block_width=n.N_b,
          offsets=collect(-n.P_basis:n.P_basis),reach=reference.periods-1,
          voltage=physics.Eᵖ,hops=repeat(hopping,1,nk)),
        (;loss,maximum_mode_loss,mode_loss,singular_values=decomposition.S,local_rank,localization,
          orthogonality=norm(local_frame' * local_frame - I),
          full_window_residual=reference.subspace_residual),
    )
end

"""
Build a linked problem from its full-window geometry and coordinate-space
kernels. The causal constant remains an explicit physical input. The sheet
target and reporting scales are derived from the same declared device.
"""
function linked_reference_problem(geometry, p, s, grids, kernels, anchor)
    isnothing(kernels.la) || throw(ArgumentError("use a center-cell assembler for inelastic LA"))
    return _linked_reference_problem(Val(:raw),geometry,p,s,grids,kernels,anchor)
end

function _linked_reference_problem(route,geometry,p,s,grids,kernels,anchor)
    geometry.local_frame == kernels.coordinate_frame ||
        throw(ArgumentError("linked covariance frame differs from reference geometry"))
    physics = N._scaled_physics(p,s)
    geometry.voltage == physics.Eᵖ ||
        throw(ArgumentError("linked geometry bias differs from the physical point"))
    return _linked_problem(route,grids.ε,grids.wᴱ,grids.wᵏ,geometry.modes,geometry.block_width,
        geometry.offsets,geometry.voltage,geometry.reach,geometry.hamiltonian,geometry.hops,
        anchor,kernels;spin_degeneracy=p.g_s,current_scale=ustrip(u"A/cm^2",s.J₀),
        density_scale=inv(s.L₀_m^2 * 1e4),target_dimless=physics.Nᴰ²ᴰ,energy_scale_eV=s.E₀_eV)
end
