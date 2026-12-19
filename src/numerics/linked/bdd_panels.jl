export linked_bdd_panels

function _bdd_panel!(nodes,weights,a,b,order,radial)
    order isa Int && 2 <= order <= 128 && isfinite(a) && isfinite(b) && a < b ||
        throw(ArgumentError("неверные границы или порядок внешней панели БДД"))
    rule = gauss_rule(order)
    # Мера dE или d(κ²)/(4π). Старый край и его вес не перестраиваем.
    span = radial ? (b-a)*(b+a) : b-a
    for (x,w) in zip(rule.nodes,rule.weights)
        t = span*((x+1)/2)
        node = radial ? sqrt(a*a+t) : a+t
        weight = radial ? span*w/(8π) : span*w/2
        a < node < b && isfinite(weight) && weight > 0 ||
            throw(ArgumentError("внешняя панель БДД не разрешается в Float64"))
        push!(nodes,node)
        push!(weights,weight)
    end
end

function _bdd_panel_axis(x,w,lo,hi,lower,upper,radial,max_nodes)
    length(x) == length(w) > 0 || throw(DimensionMismatch("узлы и веса панели БДД"))
    all(isfinite,x) && all(>(0),diff(x)) && all(t->isfinite(t) && t>0,w) &&
        isfinite(lo) && isfinite(hi) && lo < hi ||
        throw(ArgumentError("неверная внутренняя ось БДД"))
    old_mass = radial ? (hi^2-lo^2)/(4π) : hi-lo
    tol = 128eps(Float64)*max(abs(lo),abs(hi))
    lo-tol <= first(x) <= last(x) <= hi+tol &&
        isapprox(sum(w),old_mass;rtol=128eps(Float64)) ||
        throw(ArgumentError("веса не соответствуют внутренней границе БДД"))
    right = hi
    total = length(x)
    total <= max_nodes || throw(ArgumentError("исходная ось превышает лимит $max_nodes"))
    for extension in (lower,upper), panel in extension
        panel isa Tuple && length(panel)==2 && first(panel) isa Real &&
            last(panel) isa Int && 2 <= last(panel) <= 128 ||
            throw(ArgumentError("панель требует пару (граница, порядок Гаусса от 2 до 128)"))
        last(panel) <= max_nodes-total || throw(ArgumentError("ось БДД превысит лимит $max_nodes"))
        total += last(panel)
    end
    nodes,weights = Float64[],Float64[]
    # Нижние панели объявлены от старого края к меньшим энергиям.
    left = isempty(lower) ? lo : Float64(first(last(lower)))
    a = left
    for j in length(lower):-1:1
        b = j==1 ? lo : Float64(first(lower[j-1]))
        _bdd_panel!(nodes,weights,a,b,last(lower[j]),radial)
        a = b
    end
    inner = length(nodes) .+ (1:length(x))
    append!(nodes,x)
    append!(weights,w)
    for (edge,order) in upper
        _bdd_panel!(nodes,weights,right,Float64(edge),order,radial)
        right = Float64(edge)
    end
    all(>(0),diff(nodes)) || throw(ArgumentError("совпали узлы соседних панелей"))
    return (;nodes,weights,inner,bounds=(lo,hi),limits=(left,right))
end

function _bdd_source_indices(k,k_prime)
    x = k_prime.nodes
    indices = map(k.inner) do i
        tol = 64eps(Float64)*max(1.,k.nodes[i])
        a = searchsortedfirst(x,k.nodes[i]-tol)
        b = searchsortedlast(x,k.nodes[i]+tol)
        a == b && a in k_prime.inner ||
            throw(ArgumentError("для каждого внутреннего k нужен один совпадающий узел k′"))
        a
    end
    all(>(0),diff(indices)) || throw(ArgumentError("неразличимые радиальные узлы БДД"))
    return indices
end

function _bdd_check_panel(axis,radial)
    (;nodes,weights,inner,bounds,limits) = axis
    length(nodes)==length(weights)>0 && inner isa UnitRange{Int} &&
        1<=first(inner)<=last(inner)<=length(nodes) && all(isfinite,nodes) &&
        all(>(0),diff(nodes)) && all(t->isfinite(t) && t>0,weights) ||
        throw(ArgumentError("нарушены узлы или веса панелей БДД"))
    a,b = bounds
    lo,hi = limits
    tol = 128eps(Float64)*max(abs(lo),abs(hi))
    lo<=a<b<=hi && lo-tol<=first(nodes)<=last(nodes)<=hi+tol &&
        a-tol<=nodes[first(inner)]<=nodes[last(inner)]<=b+tol &&
        (first(inner)==1 || nodes[first(inner)-1]<a) &&
        (last(inner)==length(nodes) || nodes[last(inner)+1]>b) ||
        throw(ArgumentError("внутренние узлы не соответствуют границам панелей"))
    measure(x,y) = radial ? (y-x)*(y+x)/(4π) : y-x
    for (span,x,y) in ((1:first(inner)-1,lo,a),(inner,a,b),(last(inner)+1:length(nodes),b,hi))
        isapprox(sum(view(weights,span)),measure(x,y);rtol=256eps(Float64)) ||
            throw(ArgumentError("изменилась мера панели БДД"))
    end
end

"""
    linked_bdd_panels(g; max_nodes, energy=nothing, source=g,
                      lower=(),upper=(),k=(),k_prime=())

Независимые внешние панели по энергии, радиусу наблюдения и радиусу
интегрирования в столкновениях. Каждая последовательность пар
`(граница, порядок Гаусса)` идёт от внутреннего края наружу в E₀ или 1/L₀.
Исходная мера берётся из `g`, входящая радиальная мера — из `source`.
Для рабочих ячеек энергии задайте `energy=window.working` из
[`linked_bdd_window`](@ref). Иначе сохраняются трапециевидные веса `g.wᴱ`.

В массивах `nodes` и `weights` срез `inner` сохраняет старые узлы и веса.
Внутренние узлы k должны входить в исходную ось k′. На `source_grids`
пересоберите ядра для [`linked_bdd_tail_audit`](@ref). Лимит `max_nodes`
относится к каждой оси в отдельности.
"""
function linked_bdd_panels(g;max_nodes::Int,energy=nothing,source=g,
        lower=(),upper=(),k=(),k_prime=())
    base = isnothing(energy) ? (;nodes=g.ε,weights=g.wᴱ,edges=g.ε) : energy
    E = _bdd_panel_axis(base.nodes,base.weights,first(base.edges),last(base.edges),
        lower,upper,false,max_nodes)
    radial(grid,ext) = _bdd_panel_axis(grid.κ,grid.wᵏ,0.,last(_annular_faces(grid)),
        (),ext,true,max_nodes)
    target,incoming = radial(g,k),radial(source,k_prime)
    indices = _bdd_source_indices(target,incoming)
    source_grids = N.ModelGrids(g.x,g.wˣ,g.ε,g.wᴱ,g.trusted_energy,incoming.nodes,
        incoming.weights,g.qᶻ,g.wᑫᶻ,g.φ)
    return (;energy=E,k=target,k_prime=incoming,indices,source_grids)
end
