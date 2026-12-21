function _linked_matching_face(faces, face, atol)
    # A cumulative width can put a shared face one or two ulps from its
    # canonical material coordinate. Accept one unambiguous floating match.
    first_match = searchsortedfirst(faces,face-atol)
    last_match = searchsortedlast(faces,face+atol)
    first_match == last_match ||
        throw(ArgumentError("linked spatial mesh lacks an unambiguous face at $face nm"))
    return first_match
end

function _linked_spatial_cell_embedding(old_faces_nm, target_faces_nm, interfaces_nm)
    old, target = collect(Float64,old_faces_nm),collect(Float64,target_faces_nm)
    interfaces = collect(Float64,interfaces_nm)
    length(old) >= 3 && length(target) > length(old) && all(isfinite,old) && all(isfinite,target) &&
        all(>(0),diff(old)) && all(>(0),diff(target)) ||
        throw(ArgumentError("linked spatial refinement requires finite increasing faces and more target cells"))
    all(isfinite,interfaces) && all(>(0),diff(interfaces)) ||
        throw(ArgumentError("linked material interfaces must be finite and strictly increasing"))
    atol = 16eps(Float64)*max(maximum(abs,old),maximum(abs,target),last(old)-first(old))
    common = [_linked_matching_face(target,x,atol) for x in old]
    first(common) == 1 && last(common) == length(target) && all(>(0),diff(common)) ||
        throw(ArgumentError("linked spatial refinement must keep both period seams and nest every old face"))
    for interface in interfaces
        _linked_matching_face(old,interface,atol)
    end
    target[common] = old
    widths = diff(target)
    all(>(0),widths) || throw(ArgumentError("matching shared faces collapses a target cell"))
    parent = Vector{Int}(undef,length(widths))
    amplitude = similar(widths)
    for i in 1:length(old)-1, j in common[i]:common[i+1]-1
        parent[j] = i
        amplitude[j] = sqrt(widths[j]/(old[i+1]-old[i]))
    end
    return parent,amplitude
end

function _linked_mode_transfer_loss(old, target, parent, amplitude)
    # Orthonormalize the finite-chain mode frames in the cell-normalized
    # metric by their small Gram factors. Compare spans up to gauge rotation.
    source_modes,target_modes = old.geo.modes,target.geo.modes
    source_frame = source_modes/cholesky(Hermitian(source_modes'*source_modes)).U
    target_frame = target_modes/cholesky(Hermitian(target_modes'*target_modes)).U
    lifted = similar(target_frame)
    @views for period in 0:length(old.geo.offsets)-1, j in eachindex(parent)
        lifted[period*target.nz+j,:] .= amplitude[j].*source_frame[period*old.nz+parent[j],:]
    end
    return opnorm(lifted-target_frame*(target_frame'*lifted))^2
end

"""
    transfer_linked_spatial_source(old, target, seed, old_faces_nm, target_faces_nm;
        interfaces_nm, loss_tolerance)

Transfer packed lesser and greater self-energy per energy, ring and channel
between finite linked problems on nested spatial cells. Both face axes give
true one-period cell boundaries in nm, including the two seams.
`interfaces_nm` gives the frozen material interfaces on that period.

The coordinate frames act on cell-normalized amplitudes. Piecewise-constant
prolongation embeds each old envelope with coefficients
`sqrt(width_target/width_old)`. The congruence `B*S*B'` uses
`B = Q_target' * prolongation * Q_old` and preserves positive semidefiniteness.
The returned losses give the largest squared norm rejected by the local Q
and finite-chain mode spans, and the signed weighted trace loss per kinetic
component and channel. Each is checked against the declared dimensionless
`loss_tolerance` before the transferred source can be used.

The target provides its rebuilt operators and causal anchor. The transferred
source is a seed for recomputing the Green function and current in that target.
"""
function transfer_linked_spatial_source(old::LinkedProblem,target::LinkedProblem,
        seed::AbstractArray{Float64,5},old_faces_nm,target_faces_nm;
        interfaces_nm,loss_tolerance)
    _reject_historical_la(old)
    _reject_historical_la(target)
    _check_impurity_transfer(old.v,target.v)
    isfinite(loss_tolerance) && 0 < loss_tolerance < 1 ||
        throw(ArgumentError("linked spatial transfer loss_tolerance must be in (0,1)"))
    length(old_faces_nm)==old.nz+1 && length(target_faces_nm)==target.nz+1 ||
        throw(DimensionMismatch("linked spatial transfer needs one physical face more than cells"))
    shape = (old.r^2,2,old.ne,old.nk,length(COLLISION_CHANNELS))
    size(seed)==shape || throw(DimensionMismatch("seed does not match the old linked axes"))
    same_ring_measure = length(old.wk) == length(target.wk) &&
        all(i->isapprox(old.wk[i],target.wk[i];rtol=1e-12,atol=0),eachindex(old.wk))
    old.en == target.en && old.we == target.we && old.support == target.support &&
        same_ring_measure && old.geo.offsets == target.geo.offsets &&
        old.geo.voltage == target.geo.voltage && old.geo.reach == target.geo.reach &&
        old.nb == target.nb && old.spin_degeneracy == target.spin_degeneracy &&
        old.current_scale == target.current_scale && old.density_scale == target.density_scale &&
        old.target_dimless == target.target_dimless ||
        throw(ArgumentError("linked spatial transfer requires unchanged E/k measures, periods, mode count and physical scales"))
    old.v.bose == target.v.bose && old.v.lo_plus == target.v.lo_plus &&
        old.v.lo_minus == target.v.lo_minus ||
        throw(ArgumentError("linked spatial transfer requires unchanged LO translation and bath"))

    parent,amplitude = _linked_spatial_cell_embedding(old_faces_nm,target_faces_nm,interfaces_nm)
    q_old,q_target = old.v.coordinate_frame,target.v.coordinate_frame
    opnorm(q_old'*q_old-I) <= 1e-10 && opnorm(q_target'*q_target-I) <= 1e-10 ||
        throw(ArgumentError("linked spatial transfer requires orthonormal local frames"))
    lifted = amplitude .* q_old[parent,:]
    transform = q_target'*lifted
    subspace_loss = opnorm(lifted-q_target*transform)^2
    subspace_loss <= loss_tolerance ||
        throw(ArgumentError("linked spatial local-frame loss $subspace_loss exceeds $loss_tolerance"))
    mode_subspace_loss = _linked_mode_transfer_loss(old,target,parent,amplitude)
    mode_subspace_loss <= loss_tolerance ||
        throw(ArgumentError("linked spatial mode-subspace loss $mode_subspace_loss exceeds $loss_tolerance"))

    result = Array{Float64}(undef,target.r^2,shape[2:end]...)
    incoming = zeros(ComplexF64,old.r,old.r)
    scratch = zeros(ComplexF64,target.r,old.r)
    outgoing = zeros(ComplexF64,target.r,target.r)
    trace_loss = zeros(2,length(COLLISION_CHANNELS))
    trace_scale = similar(trace_loss)
    fill!(trace_scale,0)
    # Algebraic tolerance for the packed PSD inputs. Near zero it scales
    # with each block rather than permitting an absolute negative density.
    psd_roundoff = 1e-10
    @views for channel in axes(seed,5), ring in axes(seed,4), energy in axes(seed,3), component in axes(seed,2)
        source = seed[:,component,energy,ring,channel]
        all(isfinite,source) || throw(ArgumentError("nonfinite linked spatial seed"))
        unpack_hermitian!(incoming,source)
        destination = result[:,component,energy,ring,channel]
        if iszero(incoming)
            fill!(destination,0)
            continue
        end
        eigmin(Hermitian(incoming)) >= -psd_roundoff*opnorm(incoming,Inf) ||
            throw(ArgumentError("linked spatial seed is not positive at component $component, energy $energy, ring $ring, channel $channel"))
        mul!(scratch,transform,incoming)
        mul!(outgoing,scratch,transform')
        all(isfinite,outgoing) || throw(ArgumentError("nonfinite linked spatial source after transfer"))
        pack_hermitian!(destination,outgoing)
        before,after = real(tr(incoming)),real(tr(outgoing))
        old_weight = old.weights[energy,ring]
        target_weight = target.weights[energy,ring]
        trace_loss[component,channel] += old_weight*before-target_weight*after
        trace_scale[component,channel] += old_weight*abs(before)
    end
    all(isfinite,trace_loss) && all(isfinite,trace_scale) ||
        throw(ArgumentError("nonfinite weighted trace for linked spatial transfer"))
    weighted_trace_loss = map((loss,scale)->iszero(scale) && iszero(loss) ? 0.0 : loss/scale,
        trace_loss,trace_scale)
    max_weighted_trace_loss = maximum(abs,weighted_trace_loss)
    max_weighted_trace_loss <= loss_tolerance ||
        throw(ArgumentError("linked spatial weighted trace change $max_weighted_trace_loss exceeds $loss_tolerance"))
    return (;seed=result,subspace_loss,mode_subspace_loss,weighted_trace_loss,max_weighted_trace_loss)
end
