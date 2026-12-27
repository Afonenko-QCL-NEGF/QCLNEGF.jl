function _modular_panel_nodes(n)
    nodes = [-.5cospi(j/n) for j in 1:n-1]
    nodes[n÷2] = 0.
    return nodes
end

# Порядок n−1 на панели, n кратно четырём. У младшего правила
# знаменатель n/2. Старые узлы сохраняются, веса вычисляются заново.
function _modular_panel_fejer(n)
    ispow2(n) && return _modular_cell_fejer(trailing_zeros(n))
    nodes = _modular_panel_nodes(n)
    weights = [(2/n)*sinpi(j/n)*sum(sinpi(k*j/n)/k for k in 1:2:n-1) for j in 1:n-1]
    return _modular_cell_rule(nodes,weights)
end

function _modular_panel_shifted(n)
    ispow2(n) && return _modular_cell_shifted(trailing_zeros(n))
    g = gauss_rule(n÷2)
    u,v = 7/32,9/32
    return _modular_cell_rule(vcat(u.*g.nodes .- v,v.*g.nodes .+ u),
        vcat(u.*g.weights,v.*g.weights))
end

# Отсчитываем от ближайшей границы. Округление на границу или
# слипание двух фаз не исправляем искусственным сдвигом на один ulp.
function _modular_panel_add!(dest,a,b,rule)
    h = b-a
    for (t,w) in zip(rule.nodes,rule.weights)
        p = if a==-.5 && b==.5
            t
        elseif iszero(t)
            (a+b)/2
        elseif t<0
            muladd(h,.5+t,a)
        else
            muladd(-h,.5-t,b)
        end
        a<p<b || throw(ArgumentError("непредставимый узел внутри панели"))
        push!(dest.nodes,iszero(p) ? 0. : p)
        push!(dest.weights,w*h)
    end
end

function _modular_panel_budget(max_nodes)
    3<=max_nodes<=255 || throw(ArgumentError("бюджет от 3 до 255 узлов Фейера"))
    return 4*((max_nodes+1)÷4)
end

"""
    _modular_cell_panels(bounds,orders;max_nodes::Int=255)

Одна мера по φ=(E−Eᵢ)/ΔE для всей сетки и всех партнёров. Границы от
−1/2 до 1/2 строго возрастают. На панели порядка 4m−1 применяются
открытые правила Фейера II из 2m−1 и 4m−1 узлов и контроль из двух
правил Гаусса по 2m узлов со стыком на 7/16 ширины. Сумма 4m по всем
панелям ограничена max_nodes+1, включая обе части сдвинутого контроля.

low_index задаёт соответствие low.nodes и high.nodes. count учитывает
различные фазы с прямым центром, max_real — три последовательных сбора
с переиспользованием только центра. Правило не доказывает полноту линий.
"""
function _modular_cell_panels(bounds,orders;max_nodes::Int=255)
    budget = _modular_panel_budget(max_nodes)
    1<=length(orders)<=budget÷4 && length(bounds)==length(orders)+1 &&
        all(o->o isa Integer && 3<=o<=255 && o%4==3,orders) &&
        all(x->x isa Real && isfinite(x),bounds) && first(bounds)==-.5 && last(bounds)==.5 ||
        throw(ArgumentError("неверные границы или порядки панелей"))
    b,n = collect(Float64,bounds),collect(Int,orders)
    all(>(0.),diff(b)) && sum(n)+length(n)<=budget ||
        throw(ArgumentError("повтор границы, нарушение порядка или превышение бюджета панелей"))
    low,high,shifted = ntuple(_->(;nodes=Float64[],weights=Float64[]),3)
    low_index = Int[]
    for i in eachindex(n)
        a,c,m = b[i],b[i+1],n[i]+1
        start = length(high.nodes)
        append!(low_index,start+2:2:start+m-2)
        _modular_panel_add!(low,a,c,_modular_panel_fejer(m÷2))
        _modular_panel_add!(high,a,c,_modular_panel_fejer(m))
        _modular_panel_add!(shifted,a,c,_modular_panel_shifted(m))
    end
    for rule in (low,high,shifted)
        _modular_cell_rule(rule.nodes,rule.weights)
    end
    low.nodes==high.nodes[low_index] && isdisjoint(high.nodes,shifted.nodes) ||
        throw(ArgumentError("нарушена вложенность или слиплись независимые фазы"))
    calls(r) = count(!iszero,r.nodes)
    distinct = 1+calls(high)+calls(shifted)
    return (;bounds=b,orders=n,low,high,shifted,low_index,count=distinct,
        max_real=distinct+calls(low),coverage_verified=false)
end

# Размер промежутка вокруг отметки. При точном попадании в узел
# берём худший из соседних промежутков. На грани учитываем и хвост от
# крайнего открытого узла до самой грани, где вычислять Γ нельзя.
function _modular_panel_gap(nodes,p)
    i = searchsortedfirst(nodes,p)
    a = i==1 ? -.5 : nodes[i-1]
    i>length(nodes) && return .5-a
    nodes[i]==p || return nodes[i]-a
    b = i==length(nodes) ? .5 : nodes[i+1]
    return max(p-a,b-p)
end

# В середине панели с полушириной r шаг равен r sin(π/n).
# При n=8 берём до двух разбросов по каждую сторону от центра,
# при n≥16 — до четырёх. Дополнительно ограничиваем шаг по Фейеру.
function _modular_panel_radius(phase,spread,focus,budget)
    local_scale = sqrt((.5-phase)*(.5+phase))
    return min(min(4.,focus/4)*spread,.25*(focus/budget)*local_scale)
end

# Сначала резервируем обе грани и фон между выделенными интервалами.
# Число панелей ограничено ещё до генерации таблиц. При бюджете
# 31/63/127/255 помещаются 1/3/4/6 раздельных внутренних центров.
function _modular_panel_layout(points,budget)
    edge = 4max(1,budget÷64)
    focus = 4clamp(budget÷32,2,6)
    background = budget<64 ? 4 : 8
    capacity = (budget-2edge-background)÷(focus+background)
    # Минимальная ширина оставляет различимыми оба открытых правила
    # при привязке к ±1/2. Ещё более узкая линия требует диагностики.
    tiny = 2.0^(-38)
    gaps = fill(.25*(edge/budget)^2,2)
    marks = zeros(Int,2)
    chosen,omitted = Int[],Int[]
    for i in sortperm(points;by=c->(-c.score,c.phase,c.spread))
        (;phase,spread) = points[i]
        d = .5-abs(phase)
        radius = _modular_panel_radius(phase,spread,focus,budget)
        if d<=max(6tiny,radius)
            side = phase<0 ? 1 : 2
            width = max(tiny,d+4spread)
            if iszero(marks[side]) || width<gaps[side]
                marks[side] = i
                gaps[side] = min(gaps[side],width)
            end
        elseif any(j->abs(points[j].phase-phase)<=6tiny,chosen)
            continue
        elseif length(chosen)<capacity
            push!(chosen,i)
        else
            push!(omitted,i)
        end
    end
    sort!(chosen;by=i->points[i].phase)
    centres = [-.5;[points[i].phase for i in chosen];.5]
    bounds = Float64[-.5]
    orders = Int[edge-1]
    for (j,i) in pairs(chosen)
        (;phase,spread) = points[i]
        distance = min(phase-centres[j],centres[j+2]-phase)
        radius = max(tiny,min(_modular_panel_radius(phase,spread,focus,budget),distance/3))
        push!(bounds,phase-radius,phase+radius)
        push!(orders,background-1,focus-1)
    end
    push!(bounds,.5)
    insert!(bounds,2,-.5+min(gaps[1],(bounds[2]+.5)/2))
    insert!(bounds,length(bounds),.5-min(gaps[2],(.5-bounds[end-1])/2))
    push!(orders,background-1,edge-1)
    # Остаток квоты распределяем по наибольшему шагу на фоне.
    slots = 2:2:length(orders)-1
    for _ in 1:(budget-sum(orders)-length(orders))÷4
        i = argmax(j->(bounds[j+1]-bounds[j])/(orders[j]+1),slots)
        orders[i] += 4
    end
    append!(chosen,filter(!iszero,marks))
    sort!(chosen;by=i->points[i].phase)
    return (;bounds,orders,chosen,omitted)
end

"""
    _modular_cell_panels(candidates;max_nodes::Int=255)

Строит панели по независимым отметкам (phase, spread, score) в единицах
фазы. Приоритет у большего score. Индексы chosen, omitted, unresolved
относятся к исходному списку. Не выбранная отдельно отметка может
попасть в окрестность другой. Для всех отметок измеряются фактические
промежутки на основном и сдвинутом правилах. Оба должны быть не шире
spread, а основной вдвое меньше местного шага единого правила Фейера.
Эти геометрические признаки не заменяют проверки массы, моментов и
обеих кинетик. Пропуски до передачи списка контролирует его источник.
"""
function _modular_cell_panels(candidates;max_nodes::Int=255)
    budget = _modular_panel_budget(max_nodes)
    points = map(candidates isa Vector ? candidates : collect(candidates)) do c
        all(k->hasproperty(c,k) && getproperty(c,k) isa Real,(:phase,:spread,:score)) ||
            throw(ArgumentError("нужны вещественные phase, spread и score"))
        phase,spread,score = Float64(c.phase),Float64(c.spread),Float64(c.score)
        -.5<=phase<=.5 && 0<spread<=.5 && 0<score<Inf ||
            throw(ArgumentError("неверное положение, разброс или вес отметки"))
        return (;phase,spread,score)
    end
    if budget<16
        plan = _modular_cell_panels([-.5,.5],[budget-1];max_nodes)
        ids = collect(1:length(points))
        return (;plan...,chosen=Int[],omitted=ids,unresolved=copy(ids),reason=:budget)
    end
    layout = _modular_panel_layout(points,budget)
    plan = _modular_cell_panels(layout.bounds,layout.orders;max_nodes)
    original = _modular_panel_nodes(budget)
    unresolved = Int[]
    for (i,c) in pairs(points)
        gap = _modular_panel_gap(plan.high.nodes,c.phase)
        check = _modular_panel_gap(plan.shifted.nodes,c.phase)
        reference = _modular_panel_gap(original,c.phase)
        max(gap,check)<=c.spread && 2gap<=reference || push!(unresolved,i)
    end
    reason = isempty(points) ? :no_candidates : isempty(unresolved) ? :planned :
        isempty(layout.omitted) ? :resolution : :budget
    return (;plan...,layout.chosen,layout.omitted,unresolved,reason)
end
