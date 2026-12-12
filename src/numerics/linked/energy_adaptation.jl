"""
    LinkedEnergyRefinement(lo_displacement; relative_tolerance, absolute_tolerance, max_nodes)

Refine storage within the frozen energy band. The lo displacement and the
absolute kinetic Frobenius tolerance are in linked dimensionless units.
The tolerances apply to sampled interpolation defects for each kinetic
tensor separately. The result reports how many violating probes were found.
"""
struct LinkedEnergyRefinement
    lo_displacement::Float64
    relative_tolerance::Float64
    absolute_tolerance::Float64
    max_nodes::Int

    function LinkedEnergyRefinement(lo_displacement; relative_tolerance, absolute_tolerance, max_nodes)
        all(isfinite,(lo_displacement,relative_tolerance,absolute_tolerance)) &&
            lo_displacement >= 0 && relative_tolerance > 0 && absolute_tolerance > 0 &&
            max_nodes >= 2 || throw(ArgumentError("invalid linked energy refinement parameters"))
        return new(lo_displacement,relative_tolerance,absolute_tolerance,max_nodes)
    end
end

function regrid_linked_energy(p::LinkedProblem, energy, displacement)
    first(energy) == first(p.en) && last(energy) == last(p.en) && all(in(energy),p.en) ||
        throw(ArgumentError("linked energy refinement requires a nested axis and unchanged band"))
    transfer = linked_energy_transfers(energy,displacement)
    prev = p.v
    kernels = typeof(prev)(prev.coordinate_frame,prev.weights_k,prev.acoustic,prev.alloy,
        prev.interface_probes,prev.interface_pair,prev.lo_covariance,prev.impurity_covariance,
        sparse(transfer.plus),sparse(transfer.minus),prev.bose)
    # The positional constructor retains the already reduced interface probes.
    return LinkedProblem(energy,transfer.weights,p.wk,p.geo.modes,p.nb,p.geo.offsets,p.geo.voltage,
        p.geo.reach,p.h,p.hops,p.const_by_channel,kernels;
        p.spin_degeneracy,p.current_scale,p.density_scale,p.target_dimless,p.energy_scale_eV,
        taper_edges=(first(p.support),last(p.support)))
end

function prolong_linked_source(seed, old, refined)
    next = similar(seed,size(seed,1),size(seed,2),length(refined),size(seed,4),size(seed,5))
    @views for (e,point) in enumerate(refined)
        left,right,t = point_sources(old,point)
        if iszero(t)
            next[:,:,e,:,:] .= seed[:,:,left,:,:]
        else
            next[:,:,e,:,:] .= (1-t).*seed[:,:,left,:,:] .+ t.*seed[:,:,right,:,:]
        end
    end
    return next
end

function add_energy_probe!(probes, axis, x)
    first(axis) < x < last(axis) || return nothing
    left = searchsortedlast(axis,x)
    gap = 64eps(Float64)*max(abs(x),1)
    min(x-axis[left],axis[left+1]-x) > gap && push!(probes,x)
    return nothing
end

function linked_shape_probes(p, ring, h, subdivisions)
    energy = p.en
    probes = [lo+(hi-lo)*t for (lo,hi) in zip(energy[1:end-1],energy[2:end])
        for t in (0.25,0.5,0.75)]
    scan = scan_poles(ring,p.geo,h;subdivisions)
    for pole in scan.poles, multiple in (-1,0,1)
        add_energy_probe!(probes,energy,pole.energy + multiple*pole.width)
    end
    sort!(unique!(probes))
    return probes
end

function linked_kinetic_defects!(scores, maxima, p, ring, h, hops, probes, options;subdivisions,counter=nothing)
    ws = TailWorkspace(p.geo,counter)
    # Use one fixed comparison rule even if the map requests independently
    # refined integration. The prediction comes from the retained hat moments.
    reference = project_linked(ring,p.geo,h,hops,1.0;subdivisions,counter)
    stored = reference.result.moments
    for start in 1:256:length(probes)
        points = probes[start:min(start+255,length(probes))]
        samples = sample_linked_chunk(sample_operator!,ws,ring,p.geo,h,hops,points)
        @views for (i,x) in enumerate(points)
            left,right,t = point_sources(p.en,x)
            for (component,sample) in enumerate((samples.gl,samples.gg))
                actual = sample[i,:,:]
                predicted = (1-t).*stored[:,:,component+1,left] .+ t.*stored[:,:,component+1,right]
                defect = norm(actual-predicted) /
                    (options.absolute_tolerance+options.relative_tolerance*max(norm(actual),norm(predicted)))
                isfinite(defect) || error("nonfinite linked kinetic shape defect")
                maxima[component] = max(maxima[component],defect)
                if defect > 1
                    scores[x] = max(get(scores,x,0.0),defect)
                end
            end
        end
    end
    return nothing
end

function propose_linked_energy(p,seed,options;subdivisions,counter=nothing)
    scores = Dict{Float64,Float64}()
    maxima = zeros(2)
    anchor = dropdims(sum(p.const_by_channel;dims=4);dims=4)
    total = dropdims(sum(seed;dims=5);dims=5)
    for k in 1:p.nk
        layout = CausalGeometry(p.en,p.support,anchor[:,:,k],p.geo.voltage,maximum(abs,p.geo.offsets))
        ring = CausalRing(layout,unpack_ring(view(total,:,:,:,k),p.r))
        h, hops = view(p.h,:,:,k),view(p.hops,:,k)
        probes = linked_shape_probes(p,ring,h,subdivisions)
        linked_kinetic_defects!(scores,maxima,p,ring,h,hops,probes,options;subdivisions,counter)
    end
    chosen = Float64[]
    room = options.max_nodes-p.ne
    limited = false
    offsets = (0.0, options.lo_displacement, -options.lo_displacement, -p.geo.voltage,p.geo.voltage)
    for point in sort!(collect(keys(scores));by=x->(-scores[x],x))
        additions = Float64[]
        for shift in offsets
            add_energy_probe!(additions,p.en,point+shift)
        end
        new = setdiff(additions,chosen)
        if length(new) > room
            limited = true
        else
            append!(chosen,new)
            room -= length(new)
        end
    end
    return sort!([p.en;chosen]), (;maxima,violating_probes=length(scores),
        inserted_nodes=length(chosen),node_limit_reached=limited)
end

"""
    advance_linked(p, seed; mixing, energy_refinement=nothing, options...)

Apply one linked map and linearly mix its fresh channel fields. Pass
`uniform_storage=(; subdivisions, lo_displacement)` to split each interval
equally once, or `energy_refinement` to select insertions from the kinetic
shape probes. When storage
is refined, the map, collision operators and mixed state use the new axis.
Prolongation preserves the previous affine causal source, including its
original outside-band taper. The incoming quadrature samples the same
old source in both storage spaces. The reported shape indicator applies to tested
probes of the input field. It does not certify the fresh field or quadrature.
"""
function advance_linked(p::LinkedProblem, seed; mixing, energy_refinement=nothing,
        uniform_storage=nothing, counter=nothing,
        projector=project_linked, projection_for_collision=true,
        subdivisions=projector === project_linked_economical ? 2 : 1, options...)
    isfinite(mixing) && 0 < mixing <= 1 || throw(ArgumentError("linked mixing must be in (0, 1]"))
    size(seed) == (p.r^2,2,p.ne,p.nk,length(COLLISION_CHANNELS)) ||
        throw(DimensionMismatch("seed must be rank² × LG × E × k × channel"))
    adaptation = nothing
    input_projection = nothing
    isnothing(energy_refinement) || isnothing(uniform_storage) ||
        throw(ArgumentError("select one linked energy storage strategy"))
    if !isnothing(energy_refinement) || !isnothing(uniform_storage)
        projection_for_collision && projector in (project_linked,project_linked_economical,project_linked_uniform) ||
            throw(ArgumentError("linked energy refinement requires a built-in projected collision rule"))
        !haskey(options,:lo_occupation_transfer) ||
            throw(ArgumentError("linked energy refinement cannot regrid custom LO occupation matrices"))
        displacement = isnothing(uniform_storage) ?
            energy_refinement.lo_displacement : uniform_storage.lo_displacement
        lo = linked_energy_transfers(p.en,displacement)
        isapprox(lo.plus,p.v.lo_plus;rtol=1e-12,atol=1e-14) &&
            isapprox(lo.minus,p.v.lo_minus;rtol=1e-12,atol=1e-14) ||
            throw(ArgumentError("linked energy refinement requires the standard LO finite-volume operators"))
        if isnothing(uniform_storage)
            energy_refinement.max_nodes >= p.ne ||
                throw(ArgumentError("linked energy refinement max_nodes is below the input axis size"))
            axis,adaptation = propose_linked_energy(p,seed,energy_refinement;subdivisions,counter)
        else
            parts = uniform_storage.subdivisions
            parts isa Int && parts >= 2 ||
                throw(ArgumentError("linked uniform storage requires at least two subdivisions"))
            axis = Float64[first(p.en)]
            for (lo, hi) in zip(p.en[1:end-1], p.en[2:end])
                append!(axis, Iterators.drop(range(lo, hi; length=parts+1), 1))
            end
            adaptation = (; strategy=:uniform, inserted_nodes=length(axis)-p.ne)
        end
        if axis != p.en
            input_projection = (;energy=p.en,support=p.support,seed)
            seed = prolong_linked_source(seed,p.en,axis)
            p = regrid_linked_energy(p,axis,displacement)
        end
        adaptation = (;adaptation..., plus_clipped_mass=dot(lo.weights,lo.loss_plus),
            minus_clipped_mass=dot(lo.weights,lo.loss_minus))
    end
    result = _linked_fresh_map(p,seed,input_projection;
        projector,projection_for_collision,subdivisions,counter,options...)
    next = (1-mixing).*seed .+ mixing.*result.source
    return (;problem=p,next,result,adaptation)
end
