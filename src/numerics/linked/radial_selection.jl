"""
    LinkedRadialRefinement(; relative_tolerance, absolute_tolerance, max_nodes)

Controls the number of retained rings and the scaled defect measured
separately for lesser and greater Green tensors. The absolute tolerance
is in the units of the Frobenius norm weighted by scaled dE and the
annular k dk/(2π) measure, before spin counting and charge normalization.
"""
struct LinkedRadialRefinement
    relative_tolerance::Float64
    absolute_tolerance::Float64
    max_nodes::Int
    function LinkedRadialRefinement(;relative_tolerance,absolute_tolerance,max_nodes::Integer)
        all(x->isfinite(x) && x>0,(relative_tolerance,absolute_tolerance)) &&
            max_nodes >= 2 || throw(ArgumentError("invalid linked radial refinement controls"))
        return new(relative_tolerance,absolute_tolerance,max_nodes)
    end
end

function linked_radial_indices(nodes, retained)
    indices = searchsortedfirst.(Ref(nodes),retained)
    all(i->i<=length(nodes),indices) && nodes[indices]==retained ||
        throw(ArgumentError("every retained linked radial node must exist in the source archive"))
    return indices
end

"""
    restrict_linked_radial(candidate, candidate_nodes, retained_nodes)

Reconstruct a retained radial mesh by indexing operators already evaluated
on the supplied candidate rings and recomputing their annular weights.
Both endpoints must be retained. This operation leaves the cutoff fixed.
При `impurity_radial=:cell_pair` ковариация зависит от границ обоих
колец даже при сохранении их узлов. Для других границ требуется
новая сборка в любой модели примесей.
"""
function restrict_linked_radial(candidate::LinkedProblem,candidate_nodes,retained_nodes)
    linked_ring_edges(candidate_nodes,candidate.wk)
    indices = linked_radial_indices(candidate_nodes,retained_nodes)
    length(indices)>=2 && first(indices)==1 && last(indices)==length(candidate_nodes) &&
        all(>(0),diff(indices)) ||
        throw(ArgumentError("retained linked radial mesh must increase on the same cutoff"))
    retained_nodes == candidate_nodes && return candidate
    weights = diff(linked_ring_area_edges(retained_nodes)) .* sum(candidate.wk)
    v = candidate.v
    isnothing(v.la) || throw(ArgumentError("rebuild LA on the retained radial grid"))
    v.impurity_radial===:node ||
        throw(ArgumentError("при смене границ колец пересоберите парную ковариацию примесей"))
    lo,impurity = v.lo_covariance[:,:,indices,indices],v.impurity_covariance[:,:,indices,indices]
    kernels = LocalCollisionKernels{typeof(lo),typeof(impurity)}(v.coordinate_frame,weights,
        v.acoustic,v.alloy,v.interface_probes,v.interface_pair[indices,indices],lo,impurity,
        v.lo_plus,v.lo_minus,v.bose,nothing,v.interface_products,
        v.impurity_model,v.impurity_debye_nm_inv,v.impurity_radial)
    return LinkedProblem(candidate.en,candidate.we,weights,candidate.geo.modes,candidate.nb,
        candidate.geo.offsets,candidate.geo.voltage,candidate.geo.reach,candidate.h[:,:,indices],
        candidate.hops[:,indices],candidate.const_by_channel[:,:,indices,:],kernels;
        candidate.spin_degeneracy,candidate.current_scale,candidate.density_scale,
        candidate.target_dimless,candidate.energy_scale_eV,taper_edges=(first(candidate.support),last(candidate.support)))
end

function linked_radial_probe!(out,p,k,source,energies,plan,ws)
    reference = dropdims(sum(view(p.const_by_channel,:,:,k,:);dims=3);dims=3)
    sigma = sample_packed_ring(plan,source,reference)
    @views for (i,energy) in enumerate(energies)
        sample_node!(ws,p.geo,energy,p.h[:,:,k],p.hops[:,k],sigma[:,:,:,i,:])
        pack_hermitian!(out[:,1,i],-im .* ws.local_green[:,:,2])
        pack_hermitian!(out[:,2,i], im .* ws.local_green[:,:,3])
    end
    return out
end

function linked_radial_scores!(scores,old,candidate,seed,old_nodes,candidate_nodes,common,options;counter=nothing)
    original_energy = old.en
    midpoints = [a+(b-a)/2 for (a,b) in zip(original_energy[1:end-1],original_energy[2:end])]
    energies = sort!(unique!([original_energy;midpoints]))
    weights = energy_hat_weights(energies)
    batch = min(128,length(energies))
    left,right,measured = ntuple(_->zeros(Float64,old.r^2,2,batch),3)
    totals = zeros(Float64,3,2,length(candidate_nodes))
    probe_source = zeros(Float64,old.r^2,2,old.ne)
    work = TailWorkspace(old.geo,counter)
    from_ring(k) = dropdims(sum(view(seed,:,:,:,k,:);dims=4);dims=4)
    fractions = (Float64.(old_nodes)./last(old_nodes)).^2
    probe_fractions = (Float64.(candidate_nodes)./last(candidate_nodes)).^2
    matrix_weights = pack_fro_weights(old.r)
    @views for start in 1:batch:length(energies)
        indices = start:min(start+batch-1,length(energies))
        x = energies[indices]
        plan = CausalRows(old.en,shifted_queries(old.geo,x);support=old.support)
        wE = weights[indices]
        previous = 0
        left_source = probe_source
        for i in 1:(length(common)-1)
            common[i+1]-common[i] > 1 || continue
            if previous != i
                left_source = from_ring(i)
                linked_radial_probe!(left,old,i,left_source,x,plan,work)
            end
            right_source = from_ring(i+1)
            linked_radial_probe!(right,old,i+1,right_source,x,plan,work)
            width = fractions[i+1]-fractions[i]
            for j in (common[i]+1):(common[i+1]-1)
                t = (probe_fractions[j]-fractions[i])/width
                @. probe_source = (1-t)*left_source + t*right_source
                linked_radial_probe!(measured,candidate,j,probe_source,x,plan,work)
                for c in 1:2, e in eachindex(wE), a in eachindex(matrix_weights)
                    predicted = (1-t)*left[a,c,e]+t*right[a,c,e]
                    actual = measured[a,c,e]
                    w = wE[e]*matrix_weights[a]
                    totals[1,c,j] += w*abs2(predicted-actual)
                    totals[2,c,j] += w*abs2(predicted)
                    totals[3,c,j] += w*abs2(actual)
                end
            end
            left,right = right,left
            left_source = right_source
            previous = i+1
        end
    end
    radial_mass = sum(old.wk)
    for i in 1:(length(common)-1)
        measure = radial_mass*(fractions[i+1]-fractions[i])
        for j in (common[i]+1):(common[i+1]-1), c in 1:2
            difference,predicted,actual = view(totals,:,c,j)
            ratio = sqrt(measure*difference) /
                (options.absolute_tolerance + options.relative_tolerance*sqrt(measure*max(predicted,actual)))
            isfinite(ratio) || error("nonfinite linked radial defect at candidate ring $j")
            scores[c,j] = ratio
        end
    end
    return length(energies)
end

"""
    select_linked_radial(old, candidate, seed, old_nodes, candidate_nodes, options)

Compare directly solved lesser and greater fields at candidate rings
with their interpolants between old ring endpoints in k². For each
interval use a common finite energy sample consisting of storage nodes
and midpoints. The radial integration measure over the interval weights
the defect; both kinetic components have separate error indicators.
The positive interpolated input source is only used for probes. The
accepted seed is transferred by conservative annular overlap and fresh
scattering uses the selected candidate operators.
"""
function select_linked_radial(old::LinkedProblem,candidate::LinkedProblem,
        seed::AbstractArray{Float64,5},old_nodes,candidate_nodes,options::LinkedRadialRefinement;counter=nothing)
    size(seed)==(old.r^2,2,old.ne,old.nk,length(COLLISION_CHANNELS)) ||
        throw(DimensionMismatch("seed does not match the old linked axes"))
    linked_ring_edges(old_nodes,old.wk)
    linked_ring_edges(candidate_nodes,candidate.wk)
    last(old_nodes)==last(candidate_nodes) &&
        isapprox(sum(old.wk),sum(candidate.wk);rtol=1e-11,atol=0) ||
        throw(ArgumentError("linked radial refinement must preserve the cutoff and measure"))
    common = linked_radial_indices(candidate_nodes,old_nodes)
    options.max_nodes>=old.nk ||
        throw(ArgumentError("linked radial refinement max_nodes is below the input axis size"))
    check_linked_radial_models(old,candidate,common)
    probe_indices = setdiff(eachindex(candidate_nodes),common)
    scores = zeros(2,length(candidate_nodes))
    energy_samples = isempty(probe_indices) ? 0 :
        linked_radial_scores!(scores,old,candidate,seed,old_nodes,candidate_nodes,common,options;counter)
    violating = filter(j->maximum(view(scores,:,j))>1,probe_indices)
    sort!(violating;by=j->(-maximum(view(scores,:,j)),j))
    count = min(length(violating),options.max_nodes-old.nk)
    selected = sort!(violating[1:count])
    indices = sort!([common;selected])
    nodes = candidate_nodes[indices]
    problem = isempty(selected) ? old : restrict_linked_radial(candidate,candidate_nodes,nodes)
    transferred = isempty(selected) ? seed :
        transfer_linked_radial_source(old,problem,seed,old_nodes,nodes)
    diagnostics = (;probe_nodes=candidate_nodes[probe_indices],
        lesser_scores=scores[1,probe_indices],greater_scores=scores[2,probe_indices],
        energy_samples, selected_nodes=candidate_nodes[selected],violating_probes=length(violating),
        node_limit_reached=count<length(violating))
    return (;problem,nodes,seed=transferred,diagnostics)
end
