# Candidate panels use the full LO covariance at three fixed transferred
# momenta. The positive longitudinal axis is mirrored to preserve the
# symmetry of the original quadrature and its two fixed cutoffs.
function _refine_lo_longitudinal(p, numerical, scales, grids, basis, tolerance)
    n = numerical.N_qz
    isodd(n) && n >= 5 ||
        throw(ArgumentError("adaptive LO qz requires an odd N_qz of at least five"))
    screen = scaled_value(p.qᴸᴼ_s,scales,:wavenumber)
    screen > 0 || throw(ArgumentError("adaptive LO qz requires positive LO screening"))
    cutoff = last(grids.qᶻ)
    qprobes = (0.,last(grids.κ),2last(grids.κ))
    factors = Dict{Float64,Matrix{ComplexF64}}()
    function covariance(qz)
        form = get!(factors,qz) do
            basis.χ' * ((grids.wˣ .* cis.(qz.*grids.x)) .* basis.χ)
        end
        forward = vec(form)
        reverse = vec(form')
        return forward*forward' + reverse*reverse'
    end
    function panel(lo,hi)
        mid = lo+(hi-lo)/2
        width = hi-lo
        left, center, right = covariance(lo),covariance(mid),covariance(hi)
        probes = map(qprobes) do q
            squared = q^2+screen^2
            a,b,c = left/(squared+lo^2),center/(squared+mid^2),right/(squared+hi^2)
            fine = (width/4).*(a+2b+c)
            delta = (width/4).*(2b-a-c)
            return (norm(delta)/3,norm(fine))
        end
        return (;lo,hi,errors=first.(probes),scales=last.(probes))
    end
    limit = (n-1)÷2
    # A uniform seeding guard samples potential form-factor oscillations
    # before the error indicator concentrates nodes near qz=0.
    seed_panels = min(limit,max(4,ceil(Int,cutoff*sum(grids.wˣ)/π)))
    seed_nodes = collect(range(0.,cutoff;length=seed_panels+1))
    panels = [panel(lo,hi) for (lo,hi) in zip(seed_nodes[1:end-1],seed_nodes[2:end])]
    nodes = copy(seed_nodes)
    scale_for(i) = max(sum(panel.scales[i] for panel in panels),floatmin(Float64))
    while length(panels) < limit
        scales_local = ntuple(scale_for,length(qprobes))
        chosen = argmax([maximum(p.errors ./ scales_local) for p in panels])
        lo,hi = panels[chosen].lo,panels[chosen].hi
        mid = lo+(hi-lo)/2
        lo < mid < hi || error("LO qz panel cannot be subdivided at machine precision")
        panels[chosen] = panel(lo,mid)
        push!(panels,panel(mid,hi))
        push!(nodes,mid)
    end
    # Use the actual retained trapezoid rule. The parent estimator bounds
    # resolution heuristically and is deliberately separate from cutoff loss.
    errors = ntuple(i->3sum(panel.errors[i] for panel in panels)/scale_for(i),length(qprobes))
    maximum(errors) <= tolerance ||
        error("LO qz quadrature unresolved at N_qz=$n; estimated probe errors $errors exceed $tolerance")
    sort!(nodes)
    axis = [-reverse(nodes[2:end]);nodes]
    widths = diff(axis)
    weights = [first(widths);widths[1:end-1]+widths[2:end];last(widths)] ./ 2
    refined = ModelGrids(grids.x,grids.wˣ,grids.ε,grids.wᴱ,grids.trusted_energy,
        grids.κ,grids.wᵏ,axis,weights,grids.φ)
    diagnostic = (; construction=:symmetric_local_trapezoids, nodes=n,cutoff,
        qbar_probes=qprobes, relative_indicators=errors, tolerance, seed_panels,
        form_factor_evaluations=length(factors))
    return refined, diagnostic
end

function _configured_longitudinal_grid(p,n,s,grids,basis,scattering,options)
    tolerance = options.longitudinal_relative_tolerance
    isnothing(tolerance) && return grids,nothing
    scattering.LO || throw(ArgumentError("adaptive qz requires enabled LO scattering"))
    isfinite(tolerance) && 0 < tolerance < 1 ||
        throw(ArgumentError("longitudinal_relative_tolerance must be in (0,1)"))
    return _refine_lo_longitudinal(p,n,s,grids,basis,tolerance)
end
