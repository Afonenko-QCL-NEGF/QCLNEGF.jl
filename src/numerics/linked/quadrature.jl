# Positive Gauss–Legendre nodes on the reference interval.
function gauss_rule(order)
    order >= 2 || throw(ArgumentError("use Gauss order at least two"))
    steps = collect(1:order-1)
    gauss = eigen(SymTridiagonal(zeros(order), steps ./ sqrt.(4 .* steps.^2 .- 1)))
    return (;nodes=gauss.values, weights=2 .* gauss.vectors[1, :].^2)
end

function inverse_samples(ring, tail, h, energy)
    points,rows=shifted_rows(ring.geometry,energy)
    source=source_triplets(ring,points)
    modes=size(h,1)
    rank=size(first(tail.bases),1)
    temp=zeros(ComplexF64,rank,modes)
    result=Vector{Matrix{ComplexF64}}(undef,length(energy))
    for i in eachindex(energy)
        D=energy[i].*tail.metric-h
        for (j,basis) in enumerate(tail.bases)
            q=first(rows[j][i]).first
            @views mul!(temp,source.Σᴿ[q,1,:,:],basis)
            mul!(D,adjoint(basis),temp,-1,1)
        end
        result[i]=D
    end
    return result
end

struct Crossing
    eigindex::Int
    lo::Float64
    hi::Float64
    f_lo::Float64
    f_hi::Float64
end

hermitian_part(A) = Hermitian((A+A')/2)

function translated_knots(ring, extra_splits)
    ε=ring.geometry.energy
    lo,hi=extrema(ε)
    translated=sort!([y for j in -ring.geometry.periods:ring.geometry.periods
        for x in ring.geometry.support for y in (x-j*ring.geometry.drop,) if lo<=y<=hi])
    nodes=Float64[]
    threshold=64eps(Float64)*max(abs(lo),abs(hi),1)
    for e in [lo; translated; hi]
        (isempty(nodes) || e-last(nodes)>threshold) && push!(nodes,e)
    end
    last(nodes)<hi && (nodes[end]=hi)
    expanded=vec([[lo+(hi-lo)*q/extra_splits for q in 0:extra_splits-1] for
        (lo,hi) in zip(nodes[1:end-1],nodes[2:end])])
    return [vcat(expanded...); nodes[end]]
end

function crossings(inverse, points)
    eigs=map(A->eigvals(hermitian_part(A)),inverse)
    found=Crossing[]
    for i in 1:length(points)-1, n in eachindex(first(eigs))
        lo,hi=eigs[i][n],eigs[i+1][n]
        if signbit(lo)!=signbit(hi)
            push!(found,Crossing(n,points[i],points[i+1],lo,hi))
        end
    end
    return found
end

"""
Locate narrow-pole candidates by zero crossings in each ordered eigenvalue of
the Hermitian inverse Dyson pencil on a partition of shifted kinetic knots.
The contour and independent subdivision rule test the resulting pole list.
"""
function scan_poles(ring, tail, h; subdivisions=2, find_steps=28)
    points=translated_knots(ring,subdivisions)
    found=crossings(inverse_samples(ring,tail,h,points),points)
    for _ in 1:find_steps
        mid=[(r.lo+r.hi)/2 for r in found]
        matrices=inverse_samples(ring,tail,h,mid)
        found=map(zip(found,mid,matrices)) do (r,e,D)
            f=eigvals(hermitian_part(D))[r.eigindex]
            if signbit(f)==signbit(r.f_lo)
                Crossing(r.eigindex,e,r.hi,f,r.f_hi)
            else
                Crossing(r.eigindex,r.lo,e,r.f_lo,f)
            end
        end
    end
    grid=ring.geometry.energy
    radii=map(found) do r
        e=(r.f_hi*r.lo-r.f_lo*r.hi)/(r.f_hi-r.f_lo)
        isfinite(e) ? e : (r.lo+r.hi)/2
    end
    widths=map(zip(radii,found,inverse_samples(ring,tail,h,radii))) do (e,r,D)
        λ=eigen(hermitian_part(D))
        v=view(λ.vectors,:,r.eigindex)
        derivative=(r.f_hi-r.f_lo)/(r.hi-r.lo)
        loss=abs(imag(dot(v,D*v)))
        width=loss/max(abs(derivative),1e-15)
        (;energy=e,width,loss,slope=derivative,
            bracket_width=r.hi-r.lo,residual=abs(λ.values[r.eigindex]))
    end
    return (;points,poles=sort!(widths;by=q->q.energy))
end

function integrate_panel(lo,hi,pole,rule; grading=true)
    x,w=rule.nodes,rule.weights
    y=(x.+1)./2
    shape=grading ? y.^2 .* (3 .- 2y) : y
    derivative=grading ? 6y.*(1 .- y) : ones(length(y))
    if isnothing(pole)
        e=lo .+ (hi-lo).*shape
        weight=(hi-lo).*w./2 .* derivative
    else
        center=pole.energy
        width=max(pole.width,8eps(Float64)*max(abs(center),1))
        α,β=asinh((lo-center)/width),asinh((hi-center)/width)
        p=α .+ (β-α).*shape
        e=center .+ width.*sinh.(p)
        weight=width*(β-α).*cosh.(p).*w./2 .* derivative
    end
    # The transformed rule's mass on each disjoint panel is exact.
    weight .*= (hi-lo)/sum(weight)
    return e,weight
end

function linked_projection_weights(storage, energy)
    weights = energy_hat_weights(storage)
    first(storage) == first(energy) && last(storage) == last(energy) ||
        throw(ArgumentError("linked storage and integration must use the same band"))
    return weights
end

# Panel boundaries compare by energy, including the two representations of zero.
sorted_panel_knots!(knots) = sort!(unique!(x -> iszero(x) ? zero(x) : x, knots))

include_storage_knots(scan, energy, storage) = include_storage_knots(() -> scan, energy, storage)

function include_storage_knots(build_scan::Function, energy, storage)
    linked_projection_weights(storage, energy)
    scan = build_scan()
    storage == energy && return scan
    return merge(scan, (;points=sorted_panel_knots!([scan.points; storage])))
end

function resonance_panels(scan)
    centers=[p.energy for p in scan.poles]
    bisectors=[(lo+hi)/2 for (lo,hi) in zip(centers[1:end-1],centers[2:end])]
    return sorted_panel_knots!([scan.points; centers; bisectors])
end

function nearest_panel_pole(poles, lo, hi)
    mid=(lo+hi)/2
    nearby=filter(p->lo<=p.energy<=hi,poles)
    # A pole inside a shifted-knot interval is a panel boundary. Apply the
    # sinh map on each neighboring half.
    return isempty(nearby) ? nothing : nearby[argmin([abs(p.energy-mid) for p in nearby])]
end

function resonance_rule(ring, scan, order; grading=true)
    ε=ring.geometry.energy
    refined=resonance_panels(scan)
    points,weights=Float64[],Float64[]
    cell=Int[]
    rule=gauss_rule(order)
    for (lo,hi) in zip(refined[1:end-1],refined[2:end])
        mid=(lo+hi)/2
        pole=nearest_panel_pole(scan.poles,lo,hi)
        e,w=integrate_panel(lo,hi,pole,rule;grading)
        append!(points,e)
        append!(weights,w)
        append!(cell,fill(clamp(searchsortedlast(ε,mid),1,length(ε)-1),length(e)))
    end
    abs(sum(weights)-(last(ε)-first(ε)))<=32eps(Float64)*(last(ε)-first(ε)) ||
        error("positive quadrature changed energy measure")
    minimum(weights)>0 || error("adaptive quadrature produced a nonpositive panel weight")
    return (;points,weights,cell)
end

function sample_linked_chunk(sampler, ws, ring, tail, h, hops, points)
    queries, rows = shifted_rows(ring.geometry, points)
    source = source_triplets(ring, queries)
    return sampler(ws, tail, points, h, hops, source, rows)
end

function accumulate_linked_chunk!(out, results, rule, indices, storage, hats, wk)
    for (q, i) in enumerate(indices)
        w, c = rule.weights[i], rule.cell[i]
        gr = view(results.gr,q,:,:)
        out.spectrum .+= (im*w/(2π)).*(gr-gr')
        out.occupied[c] += w*wk*imag(tr(view(results.gl,q,:,:)))
        out.holes[c] -= w*wk*imag(tr(view(results.gg,q,:,:)))
        @views out.seams[:,:,c] .+= w*wk.*results.seams[:,:,q]
        @views out.seam_lesser .+= w.*results.seam_lesser[:,q]
        if !isnothing(out.moments)
            left, right, t = point_sources(storage, rule.points[i])
            for (tag, field) in enumerate((results.gr,results.gl,results.gg))
                @views out.moments[:,:,tag,left] .+= (w*(1-t)/hats[left]).*field[q,:,:]
                if right != left
                    @views out.moments[:,:,tag,right] .+= (w*t/hats[right]).*field[q,:,:]
                end
            end
        end
    end
    return nothing
end

function _linked_accumulator(tail,storage,nc,project)
    rank = size(first(tail.bases),1)
    return (; spectrum=zeros(ComplexF64,rank,rank), occupied=zeros(nc), holes=zeros(nc),
        seams=zeros(3,2,nc), seam_lesser=zeros(2),
        moments=project ? zeros(ComplexF64,rank,rank,3,length(storage)) : nothing)
end

function integrate_linked(ring,tail,h,hops,rule,wk; chunksize=256, project=false,
        sampler=sample_operator!, storage=ring.geometry.energy, chunk_workers=1,
        sampler_factory=nothing, counter=nothing)
    ε=ring.geometry.energy
    nc=length(ε)-1
    chunksize > 0 && chunk_workers > 0 || throw(ArgumentError("invalid linked chunk size or worker count"))
    chunk_workers == 1 || sampler === sample_operator! || !isnothing(sampler_factory) ||
        throw(ArgumentError("parallel linked sampling requires a factory for independent samplers"))
    hats = linked_projection_weights(storage, ε)
    out = _linked_accumulator(tail,storage,nc,project)
    chunks = (i:min(i+chunksize-1,length(rule.points)) for i in 1:chunksize:length(rule.points))
    if chunk_workers == 1
        ws = TailWorkspace(tail,counter)
        for indices in chunks
            samples = sample_linked_chunk(sampler, ws, ring, tail, h, hops, rule.points[indices])
            accumulate_linked_chunk!(out, samples, rule, indices, storage, hats, wk)
        end
    else
        slots = min(chunk_workers, cld(length(rule.points), chunksize), Threads.nthreads(:default))
        workspaces = [TailWorkspace(tail,counter) for _ in 1:slots]
        samplers = isnothing(sampler_factory) ? fill(sampler, slots) : [sampler_factory() for _ in 1:slots]
        for group in Iterators.partition(chunks, slots)
            tasks = Task[]
            @sync for (slot, indices) in enumerate(group)
                push!(tasks, Threads.@spawn sample_linked_chunk(
                    samplers[slot], workspaces[slot], ring, tail, h, hops, rule.points[indices]))
            end
            for (task, indices) in zip(tasks, group)
                accumulate_linked_chunk!(out, fetch(task), rule, indices, storage, hats, wk)
            end
        end
    end
    return _finish_projection(out,tail,hats,wk)
end

function _finish_projection(out,tail,hats,wk)
    metric=spectral_completeness(tail)
    if !isnothing(out.moments)
        for (tag, sign, raw) in ((2,1,out.occupied),(3,-1,out.holes))
            restored = sum(hats[e]*wk*sign*imag(tr(view(out.moments,:,:,tag,e))) for e in eachindex(hats))
            isapprox(restored,sum(raw);rtol=1e-11,atol=1e-16) ||
                error("linked nodal mass projection changed kinetic trace for component $(tag-1)")
        end
    end
    return (;out...,defect=norm(out.spectrum-metric)/norm(metric))
end

"""
Resolve the linked Green tensors and project them onto positive affine hats on `storage`.
A distinct strictly increasing storage axis on the source band adds its exact
knots as panel boundaries. The pole scan uses the source geometry.
"""
function project_linked(ring,tail,h,hops,wk;subdivisions=1,order=12,grading=true,
        sampler=sample_operator!, storage=ring.geometry.energy, chunk_workers=1,
        sampler_factory=nothing, quadrature=nothing, counter=nothing)
    poles=include_storage_knots(ring.geometry.energy,storage) do
        scan_poles(ring,tail,h;subdivisions)
    end
    if !isnothing(quadrature) && chunk_workers==1
        # The adaptive estimator already solves every accepted node. Consume
        # its high-order values while they are live, in the same energy order.
        hats = linked_projection_weights(storage,ring.geometry.energy)
        out = _linked_accumulator(tail,storage,length(ring.geometry.energy)-1,true)
        accept = (samples,rule)->accumulate_linked_chunk!(out,samples,rule,
            eachindex(rule.points),storage,hats,wk)
        rule = adaptive_linked_rule(ring,tail,h,hops,poles,order,quadrature;
            grading,sampler,counter,accept)
        result = _finish_projection(out,tail,hats,wk)
        return (;result,poles,rule)
    end
    rule=isnothing(quadrature) ? resonance_rule(ring,poles,order;grading) :
        adaptive_linked_rule(ring,tail,h,hops,poles,order,quadrature;grading,sampler,counter)
    result=integrate_linked(ring,tail,h,hops,rule,wk;sampler,project=true,storage,
        chunk_workers,sampler_factory,counter)
    return (;result,poles,rule)
end

"""
    project_linked_uniform(ring, tail, h, hops, wk; subdivisions=1, order=12, ...)

Use a fixed Gauss rule between translated source knots and storage knots.
Equal subdivisions refine the source spans without moving the band
endpoints or using a pole estimate.
"""
function project_linked_uniform(ring,tail,h,hops,wk;subdivisions=1,order=12,grading=false,
        sampler=sample_operator!,storage=ring.geometry.energy,chunk_workers=1,
        sampler_factory=nothing, counter=nothing)
    subdivisions >= 1 || throw(ArgumentError("linked uniform subdivisions must be positive"))
    panels=include_storage_knots(ring.geometry.energy,storage) do
        (;points=translated_knots(ring,subdivisions),poles=NamedTuple[])
    end
    rule = resonance_rule(ring,panels,order;grading=false)
    result = integrate_linked(ring,tail,h,hops,rule,wk;sampler,project=true,storage,
        chunk_workers,sampler_factory,counter)
    return (;result,poles=panels,rule)
end

function economical_rule(ring, scan, orders, cutoffs; grading=true)
    energy = ring.geometry.energy
    poles = scan.poles
    centers = [pole.energy for pole in poles]
    cut = resonance_panels(scan)
    rules = Dict(order=>gauss_rule(order) for order in orders)
    points,weights,cell = Float64[],Float64[],Int[]
    counts = Dict(order=>0 for order in keys(rules))
    for (lo,hi) in zip(cut[1:end-1],cut[2:end])
        width,mid = hi-lo,(lo+hi)/2
        pole = nearest_panel_pole(poles,lo,hi)
        distance = minimum(max(lo-e,e-hi,0) for e in centers;init=Inf)
        order = distance>=cutoffs[1]*width ? orders[1] : (distance>=cutoffs[2]*width ? orders[2] : orders[3])
        e,w = integrate_panel(lo,hi,pole,rules[order];grading)
        append!(points,e)
        append!(weights,w)
        append!(cell,fill(clamp(searchsortedlast(energy,mid),1,length(energy)-1),order))
        counts[order] += 1
    end
    isapprox(sum(weights),last(energy)-first(energy);rtol=32eps(Float64),atol=0) || error("measure mismatch")
    minimum(weights)>0 || error("nonpositive weight")
    return (;points,weights,cell,counts)
end
"""Project with the validated distance-tiered GL9/13/18 rule on two knot subdivisions."""
function project_linked_economical(ring,tail,h,hops,wk;subdivisions=2,order=18,grading=true,
        sampler=sample_operator!, storage=ring.geometry.energy, chunk_workers=1, sampler_factory=nothing, counter=nothing)
    order == 18 || throw(ArgumentError("distance-tiered linked projection uses order 18 near poles"))
    poles=include_storage_knots(ring.geometry.energy,storage) do
        scan_poles(ring,tail,h;subdivisions)
    end
    rule=economical_rule(ring,poles,(9,13,18),(5,2);grading)
    result=integrate_linked(ring,tail,h,hops,rule,wk;sampler,project=true,storage,
        chunk_workers,sampler_factory,counter)
    return (;result,poles,rule)
end
