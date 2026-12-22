export linked_gauss_radial

_bdd_panel_rule(n) = n==1 ? (;nodes=[0.],weights=[2.]) : gauss_rule(n)

"""
    linked_gauss_radial(grids, edges, orders)

Строит составную квадратуру Гаусса — Лежандра в переменной
`x = (κ/κ_max)²` по исходной радиальной сетке с обоими концами.
`edges` задаёт разбиение отрезка [0, 1], `orders` задаёт порядок на каждом
интервале. При порядке 1 используется середина по площади. Сумма порядков равна числу колец. Узлы лежат внутри интервалов,
веса включают меру `κ dκ/(2π)`. Для возвращённой сетки заново соберите
гамильтониан и ядра рассеяния.
"""
function linked_gauss_radial(grids,edges,orders)
    length(edges)==length(orders)+1 && !isempty(orders) &&
        first(edges)==0 && last(edges)==1 && all(>(0),diff(edges)) ||
        throw(ArgumentError("radial panel edges must partition [0,1]"))
    all(n->n isa Integer && !(n isa Bool) && n≥1,orders) && sum(big,orders)==length(grids.κ) ||
        throw(ArgumentError("panel orders ≥ 1 must sum to the declared radial size"))
    cutoff = last(grids.κ)
    iszero(first(grids.κ)) && isfinite(cutoff) && cutoff>0 ||
        throw(ArgumentError("expected the original radial grid including both endpoints"))
    κ,w = similar(grids.κ), similar(grids.wᵏ)
    index = 0
    for (j,order) in enumerate(orders)
        a,b = edges[j],edges[j+1]
        rule = _bdd_panel_rule(order)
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
