# Открытые узлы δ в долях шага между соседними точками хранения.
# Разрез в нуле разделяет полиномы по обе стороны узла Γ.
function _fixed_panel(l,r,order)
    -.5<=l<r<=.5 && order in 1:32 || throw(ArgumentError("неверная панель"))
    half,mid = (r-l)/2,(r+l)/2
    g = order==1 ? (nodes=[0.],weights=[2.]) : gauss_rule(order)
    nodes = mid .+ half .* g.nodes
    isodd(order) && (nodes[1+order÷2] = mid)
    l<first(nodes)<=last(nodes)<r && all(>(0.),diff(nodes)) ||
        throw(ArgumentError("неразличимые узлы панели"))
    return (;nodes,weights=half .* g.weights)
end

function _fixed_combine(panels)
    nodes = reduce(vcat,[p.nodes for p in panels])
    weights = reduce(vcat,[p.weights for p in panels])
    return _modular_cell_rule(nodes,weights)
end

function _fixed_gauss(order;cuts=[-.5,0.,.5])
    first(cuts)==-.5 && last(cuts)==.5 || throw(ArgumentError("изменено окно"))
    return _fixed_combine([_fixed_panel(l,r,order) for (l,r) in zip(cuts,cuts[2:end])])
end

# Порог относится к индикатору в явно масштабированных компонентах.
# Согласие не исключает неразрешённого пика. При исчерпании бюджета
# остаётся целая положительная мера последнего уровня и причина остановки.
function _fixed_adapt(probe;cuts=[-.5,0.,.5],budget=36)
    low,high = 2,4
    first(cuts)==-.5 && last(cuts)==.5 && all(>(0.),diff(cuts)) &&
        budget isa Int && budget>=(low+high)*(length(cuts)-1) ||
        throw(ArgumentError("не хватит проб на начальные панели"))
    calls = 0
    function panel(l,r)
        small,large = _fixed_panel(l,r,low),_fixed_panel(l,r,high)
        integrate(p) = sum(w*probe(t) for (t,w) in zip(p.nodes,p.weights))
        err = abs.(integrate(large)-integrate(small))
        all(isfinite,err) || throw(ArgumentError("нечисловая проба"))
        calls += low+high
        return (;l,r,large,err)
    end
    panels = [panel(l,r) for (l,r) in zip(cuts,cuts[2:end])]
    history = Float64[]
    while true
        defect = maximum(sum(p->p.err,panels))
        push!(history,defect)
        if defect<=1 || calls+2(low+high)>budget
            reason = defect<=1 ? :agreement : :budget
            rule = _fixed_combine([p.large for p in panels])
            return (;rule,reason,calls,history,bounds=[first(cuts);[p.r for p in panels]],
                coverage_verified=false)
        end
        j = argmax([maximum(p.err) for p in panels])
        l,r = panels[j].l,panels[j].r
        middle = (l+r)/2
        splice!(panels,j:j,[panel(l,middle),panel(middle,r)])
    end
end
