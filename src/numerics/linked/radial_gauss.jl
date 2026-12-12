export linked_gauss_radial

"""
    linked_gauss_radial(grids, edges, orders)

Replace the annular rule of an unmodified device grid by composite
Gauss–Legendre quadrature in x=(κ/κ_max)^2. The supplied edges partition
[0,1]. Each panel has its own order, with sum equal to the allocated number
of rings. Nodes lie strictly inside the panels, and each weight includes
κ dκ/(2π). Rebuild both the Hamiltonian and scattering kernels on this rule.
"""
function linked_gauss_radial(grids,edges,orders)
    length(edges)==length(orders)+1 && !isempty(orders) &&
        first(edges)==0 && last(edges)==1 && all(>(0),diff(edges)) ||
        throw(ArgumentError("radial panel edges must partition [0,1]"))
    all(n->n isa Integer && n≥2,orders) && sum(big,orders)==length(grids.κ) ||
        throw(ArgumentError("panel orders ≥ 2 must sum to the declared radial size"))
    cutoff = last(grids.κ)
    iszero(first(grids.κ)) && isfinite(cutoff) && cutoff>0 ||
        throw(ArgumentError("expected the original radial grid including both endpoints"))
    κ,w = similar(grids.κ), similar(grids.wᵏ)
    index = 0
    for (j,order) in enumerate(orders)
        a,b = edges[j],edges[j+1]
        rule = gauss_rule(order)
        for i in eachindex(rule.nodes)
            index += 1
            x = a+(b-a)*((rule.nodes[i]+1)/2)
            κ[index] = cutoff*sqrt(x)
            w[index] = (cutoff^2/(4π))*(b-a)*rule.weights[i]/2
        end
    end
    0 < first(κ) < last(κ) < cutoff && all(>(0),diff(κ)) && all(>(0),w) &&
        isapprox(sum(w),cutoff^2/(4π);rtol=64eps(Float64)) ||
        throw(ArgumentError("degenerate radial panel or inaccurate quadrature measure"))
    return typeof(grids)(grids.x,grids.wˣ,grids.ε,grids.wᴱ,grids.trusted_energy,
        κ,w,grids.qᶻ,grids.wᑫᶻ,grids.φ)
end
