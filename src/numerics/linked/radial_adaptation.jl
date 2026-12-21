function linked_ring_area_edges(nodes)
    fractions = Float64.(nodes) ./ last(nodes)
    boundaries = [0.0; (fractions[1:end-1] .+ fractions[2:end]) ./ 2; 1.0]
    return boundaries .^ 2
end

function linked_ring_edges(nodes, weights)
    length(nodes) == length(weights) && length(nodes) >= 2 &&
        first(nodes) == 0 && all(isfinite, nodes) && all(>(0), diff(nodes)) ||
        throw(ArgumentError("linked radial nodes must increase from zero to the cutoff"))
    # The absolute normalization is supplied by the frozen problem. Ratios
    # are invariant under conversion between scaled k and inverse nm.
    areas = linked_ring_area_edges(nodes)
    area_widths = diff(areas)
    all(>(0),area_widths) &&
        isapprox(area_widths, weights ./ sum(weights); rtol=1e-11, atol=1e-15) ||
        throw(ArgumentError("linked radial weights differ from the disk measure"))
    return areas
end

function check_linked_radial_models(old, target, common)
    _reject_historical_la(old)
    _reject_historical_la(target)
    old.en == target.en && old.we == target.we && old.support == target.support ||
        throw(ArgumentError("radial transfer requires unchanged energy nodes, weights and taper"))
    old.geo.modes == target.geo.modes && old.geo.offsets == target.geo.offsets &&
        old.geo.reach == target.geo.reach && old.geo.voltage == target.geo.voltage &&
        old.nb == target.nb && old.v.coordinate_frame == target.v.coordinate_frame &&
        old.spin_degeneracy == target.spin_degeneracy && old.current_scale == target.current_scale &&
        old.density_scale == target.density_scale && old.target_dimless == target.target_dimless ||
        throw(ArgumentError("radial transfer requires the same linked geometry, basis and scales"))
    a,b = old.v,target.v
    _check_impurity_transfer(a,b)
    a.acoustic == b.acoustic && a.alloy == b.alloy &&
        a.interface_probes == b.interface_probes && a.interface_products == b.interface_products &&
        a.bose == b.bose &&
        a.lo_plus == b.lo_plus && a.lo_minus == b.lo_minus ||
        throw(ArgumentError("radial transfer requires unchanged local vertices and LO translation"))
    @views for (i,j) in enumerate(common)
        isapprox(old.h[:,:,i],target.h[:,:,j];rtol=1e-11,atol=0) &&
            isapprox(old.hops[:,i],target.hops[:,j];rtol=1e-11,atol=0) &&
            isapprox(old.const_by_channel[:,:,i,:],target.const_by_channel[:,:,j,:];rtol=1e-11,atol=0) ||
            throw(ArgumentError("linked radial operators differ at common ring $i"))
        for (u,v) in enumerate(common)
            isapprox(a.interface_pair[i,u],b.interface_pair[j,v];rtol=1e-11,atol=0) &&
                isapprox(a.lo_covariance[:,:,i,u],b.lo_covariance[:,:,j,v];rtol=1e-11,atol=0) &&
                isapprox(a.impurity_covariance[:,:,i,u],b.impurity_covariance[:,:,j,v];rtol=1e-11,atol=0) ||
                throw(ArgumentError("linked collision kernels differ at common ring pair ($i,$u)"))
        end
    end
    return nothing
end

"""
    transfer_linked_radial_source(old, target, seed, old_nodes, target_nodes)

Transfer the packed lesser and greater self-energy, per energy and channel,
to a nested radial mesh with the same cutoff. Integrate the piecewise
constant source by overlap of its annular cells in the physical measure
`k dk/(2π)`. The target must already contain operators evaluated on its
actual rings. Positive overlap weights preserve positivity and the radial
integral of the input source. A new Green function and its particle number
must be computed with the target operators.
"""
function transfer_linked_radial_source(old::LinkedProblem, target::LinkedProblem,
        seed::AbstractArray{Float64,5},old_nodes,target_nodes)
    size(seed) == (old.r^2,2,old.ne,old.nk,length(COLLISION_CHANNELS)) ||
        throw(DimensionMismatch("seed does not match the old linked axes"))
    all(isfinite,seed) || throw(ArgumentError("nonfinite linked radial seed"))
    from = linked_ring_edges(old_nodes,old.wk)
    to = linked_ring_edges(target_nodes,target.wk)
    last(old_nodes) == last(target_nodes) &&
        isapprox(sum(old.wk),sum(target.wk);rtol=1e-11,atol=0) ||
        throw(ArgumentError("linked radial refinement must preserve the cutoff and measure"))
    common = searchsortedfirst.(Ref(target_nodes),old_nodes)
    all(i->target_nodes[common[i]] == old_nodes[i],eachindex(old_nodes)) ||
        throw(ArgumentError("linked radial refinement must retain every old node"))
    check_linked_radial_models(old,target,common)
    next = zeros(Float64,old.r^2,2,old.ne,target.nk,length(COLLISION_CHANNELS))
    source = 1
    @views for dest in 1:target.nk
        lo,hi = to[dest],to[dest+1]
        while from[source+1] <= lo
            source += 1
        end
        i = source
        while i <= old.nk && from[i] < hi
            overlap = min(hi,from[i+1])-max(lo,from[i])
            next[:,:,:,dest,:] .+= (overlap/(hi-lo)).*seed[:,:,:,i,:]
            i += 1
        end
    end
    return next
end
