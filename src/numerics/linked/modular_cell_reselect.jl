export linked_modular_cell_reselect

# Контроль подписывается по фазе φ. Сравнение весов делаем относительным,
# чтобы не потерять превышение на очень узкой панели.
function _modular_reselect_excess(w,cap)
    d = w-cap
    return d>128eps(Float64)*max(w,cap) ? d : 0.
end

function _modular_reselect_validate(p,result)
    (;limits,gap,invalid) = result
    invalid isa Int && invalid>=0 || throw(ArgumentError("неверный счётчик недопустимых троек"))
    limits isa AbstractVector && length(limits)==length(p.low.nodes) ||
        throw(DimensionMismatch("нужно одно ограничение на каждую фазу пилота"))
    Base.require_one_based_indexing(limits)
    address(v) = v.e isa Int && v.e>0 && v.k isa Int && v.k>0 &&
        v.component isa Int && v.component>=0
    finite(v) = v isa Real && !(v isa Bool) && isfinite(v)
    for r in limits
        address(r) && finite(r.cap) && 0<=r.cap<=1 && finite(r.value) &&
            (invalid>0 || r.cap==1 || r.value>0) ||
            throw(ArgumentError("неверное ограничение веса пилота"))
    end
    x = [-.5;p.high.nodes;.5]
    address(gap) && gap.flag isa Bool &&
        all(finite,(gap.left,gap.right,gap.phase,gap.lower)) &&
        gap.left<=gap.phase<=gap.right &&
        (gap.flag ? (gap.lower>0 && gap.left<gap.phase<gap.right) : iszero(gap.lower)) ||
        throw(ArgumentError("неверный признак пропуска в промежутке"))
    j = clamp(searchsortedfirst(x,gap.phase),2,length(x))
    gap.left==x[j-1] && gap.right==x[j] ||
        throw(ArgumentError("промежуток не относится к исходному старшему правилу"))
    return nothing
end

function _modular_reselect_result(p,base,action;panel=0,index=0,halves=0,donor=0,receiver=0)
    # Не переносим chosen, unresolved или reason на новую геометрию.
    # Они остаются в plan0 и относятся только к первоначальному отбору.
    plan = (;p.bounds,p.orders,p.low,p.high,p.shifted,p.low_index,p.count,p.max_real,
        coverage_verified=false)
    count = p.count+Base.count(!iszero,base.low.nodes)
    report = (;action,panel,index,halves,donor,receiver,bounds=copy(p.bounds),
        orders=copy(p.orders),count,distinct=p.count,changed=action in (:shrink,:redistribute,:split_background),
        coverage_verified=false)
    return (;plan,report)
end

function _modular_reselect_trial(bounds,orders,max_nodes)
    try
        return _modular_cell_panels(bounds,orders;max_nodes)
    catch e
        # После округления внутренние точки могут совпасть с границей
        # или друг с другом. Не сдвигаем их искусственно.
        e isa ArgumentError || rethrow()
        return nothing
    end
end

function _modular_reselect_at(rule,x)
    i = searchsortedfirst(rule.nodes,x)
    return i<=length(rule.nodes) && rule.nodes[i]==x ? rule.weights[i] : 0.
end

function _modular_reselect_weights(p,base,limits)
    for i in eachindex(limits)
        x,cap = base.low.nodes[i],limits[i].cap
        w = max(_modular_reselect_at(p.high,x),_modular_reselect_at(p.low,x))
        if iszero(w)
            # Удаление уже обнаруженной перегруженной фазы замаскировало
            # бы противоречие между её весом и остаточными моментами.
            old = max(base.low.weights[i],base.high.weights[base.low_index[i]])
            iszero(_modular_reselect_excess(old,cap)) || return false
        else
            iszero(_modular_reselect_excess(w,cap)) || return false
        end
    end
    return true
end

_modular_reselect_widest(p) = maximum(diff([-.5;p.high.nodes;.5]))

function _modular_reselect_safe(p,base,limits,candidates,max_nodes;split::Bool=false)
    cost = p.count+count(!iszero,base.low.nodes)
    (split ? cost<=base.max_real : cost==base.max_real) &&
        length(p.orders)==length(base.orders)+(split ? 2 : 0) &&
        length(p.high.nodes)<=length(base.high.nodes) &&
        !any(iszero,p.shifted.nodes) && isdisjoint(p.shifted.nodes,base.low.nodes) &&
        _modular_reselect_weights(p,base,limits) || return false
    # Пересечение shifted с high и вложенность проверяет конструктор.
    tol = 32eps(Float64)
    _modular_reselect_widest(p)<=_modular_reselect_widest(base)+tol || return false
    reference = _modular_panel_nodes(max_nodes+1)
    for c in candidates
        x = Float64(c.phase)
        h = _modular_panel_gap(base.high.nodes,x)
        g = max(h,_modular_panel_gap(base.shifted.nodes,x))
        nh = _modular_panel_gap(p.high.nodes,x)
        ng = max(nh,_modular_panel_gap(p.shifted.nodes,x))
        ng<=g+tol || return false
        ref = _modular_panel_gap(reference,x)
        if g<=c.spread && 2h<=ref
            ng<=c.spread && 2nh<=ref || return false
        end
    end
    return true
end

# Разбиваем одну фоновую панель на три. У внутренней панели один узел
# low и три high. Отмеченная фаза в центре, вес low равен
# ширине. При нехватке узлов пробуем снять одну или две четвёрки только
# с другого фона. Никаких изменений бюджетов, торцов и выделенных панелей.
function _modular_reselect_background(base,candidates,limits,i,max_nodes)
    x = base.low.nodes[i]
    j = searchsortedlast(base.bounds,x)
    iseven(j) || return _modular_reselect_result(base,base,:blocked)
    l,r = base.bounds[j],base.bounds[j+1]
    initial = min(x-l,r-x)
    # Сначала пробуем исходный ресурс. Для каждого варианта заново
    # строим три положительных правила и проверяем ВСЕ отметки.
    for extra in (0,4,8)
        total = base.orders[j]+1+extra
        total>=12 || continue
        donors = iszero(extra) ? (0:0) : (2:2:length(base.orders)-1)
        for donor in donors
            donor==j && continue
            !iszero(donor) && base.orders[donor]-extra<3 && continue
            radius = initial
            for halves in 1:40
                radius /= 2
                radius>=2.0^-38 || break
                a,b = x-radius,x+radius
                l<a<x<b<r && (a+b)/2==x || continue
                iszero(_modular_reselect_excess(b-a,limits[i].cap)) || continue
                # Боковые части получают по крайней мере по одной четвёрке.
                # Сравниваем два округления пропорционального распределения.
                units = (total-4)÷4
                ratio = units*(a-l)/((a-l)+(r-b))
                lo,hi = clamp(floor(Int,ratio),1,units-1),clamp(ceil(Int,ratio),1,units-1)
                for left in lo:hi
                    bounds = copy(base.bounds)
                    insert!(bounds,j+1,a)
                    insert!(bounds,j+2,b)
                    orders = copy(base.orders)
                    !iszero(donor) && (orders[donor]-=extra)
                    splice!(orders,j:j,[4left-1,3,4*(units-left)-1])
                    trial = _modular_reselect_trial(bounds,orders,max_nodes)
                    isnothing(trial) && continue
                    x in trial.low.nodes || continue
                    _modular_reselect_safe(trial,base,limits,candidates,max_nodes;split=true) ||
                        continue
                    return _modular_reselect_result(trial,base,:split_background;
                        panel=j,index=i,halves,donor)
                end
            end
        end
    end
    return _modular_reselect_result(base,base,:blocked)
end

function _modular_reselect_shrink(base,candidates,limits,i,max_nodes)
    x = base.low.nodes[i]
    j = searchsortedlast(base.bounds,x)
    if j in 3:2:length(base.orders)-2 && (base.bounds[j]+base.bounds[j+1])/2==x
        radius = (base.bounds[j+1]-base.bounds[j])/2
        n = base.orders[j]+1
        # Вес центра на единичной панели. До построения всех трёх
        # правил можно исключить заведомо слишком большие интервалы.
        peak = max(_modular_panel_fejer(n).weights[n÷2],
            _modular_panel_fejer(n÷2).weights[n÷4])
        bounds = copy(base.bounds)
        for halves in 1:40
            radius /= 2
            radius>=2.0^-38 || break
            a,b = x-radius,x+radius
            (a+b)/2==x || continue
            iszero(_modular_reselect_excess(peak*(b-a),limits[i].cap)) || continue
            bounds[j],bounds[j+1] = a,b
            p = _modular_reselect_trial(bounds,base.orders,max_nodes)
            isnothing(p) && continue
            p.low.nodes[i]==x || continue
            _modular_reselect_safe(p,base,limits,candidates,max_nodes) || break
            return _modular_reselect_result(p,base,:shrink;panel=j,index=i,halves)
        end
    end
    return _modular_reselect_result(base,base,:blocked)
end

function _modular_reselect_redistribute(base,candidates,limits,phase,max_nodes)
    receiver = searchsortedlast(base.bounds,phase)
    initial = _modular_panel_gap(base.high.nodes,phase)
    for donor in 2:length(base.orders)-1
        donor!=receiver && base.orders[donor]>=7 || continue
        orders = copy(base.orders)
        orders[donor] -= 4
        orders[receiver] += 4
        p = _modular_reselect_trial(base.bounds,orders,max_nodes)
        isnothing(p) && continue
        initial-_modular_panel_gap(p.high.nodes,phase)>128eps(Float64) || continue
        _modular_reselect_safe(p,base,limits,candidates,max_nodes) || continue
        return _modular_reselect_result(p,base,:redistribute;donor,receiver)
    end
    return _modular_reselect_result(base,base,:blocked)
end

"""
    linked_modular_cell_reselect(plan0,candidates,limits_result;max_nodes,split_background=false)

Один повторный выбор общей меры по φ=(E−Eᵢ)/ΔE в пределах одной подстановки.
Передайте первоначальный выбор `_modular_cell_panels(candidates;max_nodes)`,
весь список оставленных после отсечки отметок и результат
`linked_modular_cell_limits` для того же U, n, p и пилота `plan0.low`.
Уровням 5…8 соответствуют бюджеты `max_nodes` 31, 63, 127, 255.
Новых обращений к G нет. Возвращаются окончательные правила `plan` и
решение `report`. Исходные причины отказа, в том числе `:panel_resolution`,
остаются в силе. Полнота опоры не подтверждается.

При `invalid>0` действие `:invalid` сохраняет старую меру. Иначе выбираем
максимальное превышение `max(wlow,whigh)−cap` на фазах пилота с относительным
запасом 128ε. При равенстве берём первый индекс. Для центра внутренней
выделенной панели пробуем `:shrink`. Делим её радиус пополам до первого
представимого варианта с тем же центром и допустимыми весами. Минимальный
радиус равен 2⁻³⁸. Поля `panel,index,halves` задают панель, индекс в пилоте
и число делений. Вне центра или при отказе защиты возвращаем `:blocked`.

Без превышений сигнал пустого промежутка по трём моментам разрешает
`:redistribute`. Панель `receiver` содержит `gap.phase` (на грани берётся
правая). Первая допустимая некраевая панель `donor` отдаёт четыре узла
при уменьшении фактического просвета high у цели более чем на 128ε.
Если это невозможно, действие `:blocked`. Без обоих сигналов действие
`:kept`. Дефицит одной только массы M₀ не задаёт положения линии.

В обоих вариантах защищены все обнаруженные перегруженные узлы, пределы
весов на общих с пилотом фазах, максимальный просвет high с краями и
худший из просветов high и shifted у каждой отметки с запасом 32ε по φ.
Уже разрешённые отметки обязаны пройти исходный строгий критерий.
Сдвинутые узлы отделены от пилота, центра и high. Положительные правила
сохраняют вложенность, число панелей и бюджет прямых вычислений.

Индексы считаются с единицы, неиспользуемые поля равны нулю.
`report.distinct` учитывает центр и уникальные фазы финальных правил.
`report.count` дополнительно учитывает все ненулевые фазы исходного
пилота, даже при совпадении с финальными. Этот счёт равен `plan0.max_real`.
У `plan.max_real` сохраняется значение обычной стоимости трёх раздельных
сборов на новой геометрии.

Отдельная проба `split_background=true` разрешает для перегруженного
узла фона действие `:split_background`. Исходная панель `panel` заменяется
тремя. Для пробы нужны пределы с `diagnostics=true`. Если расхождение
порядков хотя бы одного из трёх моментов превышает 10⁻⁵, сохраняем
прежнюю опору с отказом `:invalid`.
Средняя панель сохраняет фазу `plan0.low.nodes[index]`. Её полуширина
равна расстоянию до ближайшей границы фона, делённому на 2^`halves`.
`donor` относится к исходному фону либо равен нулю. Ограничения на
отметки и перегрузки остаются прежними, `report.count` может снизиться.
Результат не заменяет штатную опору итерации. Необходим повторный сбор
обеих кинетик и проверка разрешения на новых фазах.
"""
function linked_modular_cell_reselect(plan0,candidates,limits_result;max_nodes::Int,
        split_background::Bool=false)
    max_nodes in (31,63,127,255) || throw(ArgumentError("нужен уровень фаз от 5 до 8"))
    # Даже для однопроходного итератора сохраняем все отметки до
    # проверки защиты, включая не получившие собственной панели.
    points = candidates isa Vector ? candidates : collect(candidates)
    base = _modular_cell_panels(points;max_nodes)
    isequal(plan0,base) && !any(iszero,base.shifted.nodes) ||
        throw(ArgumentError("нарушена исходная геометрия или независимость контроля"))
    _modular_reselect_validate(base,limits_result)
    (;limits,gap,invalid) = limits_result
    invalid>0 && return _modular_reselect_result(base,base,:invalid)
    if split_background
        hasproperty(limits_result,:contour) && limits_result.contour isa NTuple{3,Float64} &&
            all(x->0<=x<Inf,limits_result.contour) ||
            throw(ArgumentError("для пробы фона нужны три расхождения дуг из diagnostics=true"))
        maximum(limits_result.contour)<=1.e-5 || return _modular_reselect_result(base,base,:invalid)
    end
    index,largest = 0,0.
    for i in eachindex(limits)
        weight = max(base.low.weights[i],base.high.weights[base.low_index[i]])
        excess = _modular_reselect_excess(weight,limits[i].cap)
        if excess>largest
            index,largest = i,excess
        end
    end
    if index>0
        if split_background && iseven(searchsortedlast(base.bounds,base.low.nodes[index]))
            return _modular_reselect_background(base,points,limits,index,max_nodes)
        end
        return _modular_reselect_shrink(base,points,limits,index,max_nodes)
    elseif gap.flag
        return _modular_reselect_redistribute(base,points,limits,gap.phase,max_nodes)
    end
    return _modular_reselect_result(base,base,:kept)
end
