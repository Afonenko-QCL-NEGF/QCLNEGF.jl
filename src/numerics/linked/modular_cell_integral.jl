export linked_modular_cell_integral

# Полная пара дуг принадлежит этому входу, включая Γ и U.
# В журнале оставляем только выбранные интервалы и признаки отказа.
function _modular_resonance_measure(q,control,plan)
    # В плане хранится уже ограниченная ёмкость. Повторный отбор не
    # должен молча вернуться к стандартным 4096 или выйти за смету.
    limit = get(plan,:candidate_capacity,nothing)
    limit isa Int && get(plan,:rule,nothing)===:resonance &&
        get(plan,:cell_moments,false)===true ||
        throw(ArgumentError("для отбора нужен план панелей с моментами и ёмкостью списка"))
    (;nz,ne,nk) = q.op
    cost = linked_modular_cell_candidates_plan(nz,ne,nk;cell_candidate_limit=limit)
    limit==cost.capacity && get(plan,:candidate_bytes,nothing)===cost.extra_bytes ||
        throw(ArgumentError("ёмкость или стоимость списка не совпала с осями"))
    (;candidates,summary) = _modular_cell_candidates(q,control;cell_candidate_limit=limit)
    p = _modular_cell_panels(candidates;max_nodes=plan.max_nodes)
    p.max_real<=plan.max_real || error("превышен бюджет фаз")
    panels = (;summary,p.bounds,p.orders,chosen=candidates[p.chosen],
        omitted=length(p.omitted),unresolved=length(p.unresolved),p.reason,distinct=p.count)
    chosen = (;p.low,p.high,p.shifted,panels,count=p.max_real)
    return get(plan,:cell_support,:none)===:refine ?
        (;chosen...,initial=p,candidates) : chosen
end

function _modular_cell_quadrature(q,x,plan;check_pairs=false,accelerator=:none)
    accelerator in (:none,:diagonal) || throw(ArgumentError("неизвестный решатель фаз"))
    resonance = plan.rule===:resonance
    if resonance
        # Подготовка может повторно использовать план. До расчёта дуг
        # проверяем стоимость всего шага, включая массивы пилота.
        limit = get(plan,:candidate_capacity,nothing)
        limit isa Int && plan===_modular_cell_admission(q,plan.level,plan.guard_order,
            :resonance,true,get(plan,:cell_support,:none);cell_candidate_limit=limit) ||
            throw(ArgumentError("несогласованный план панелей на текущем входе"))
    end
    compact = ndims(x.n)==3
    short = !compact && accelerator===:diagonal ? _modular_compact(q,x) : nothing
    # В каждом состоянии полностью обновляем две дуги и исходную фазу.
    # Не переносим ни ранее разрешённые ячейки, ни старый список пиков.
    moments = get(plan,:cell_moments,false)
    audit = hasproperty(plan,:cell_support)
    refine = get(plan,:cell_support,:none)===:refine
    control = _modular_cell_guard_pair(q,x,plan.guard_order;moments)
    selection = resonance ? _modular_resonance_measure(q,control,plan) : nothing
    # Кэш принадлежит только этой подстановке. Оставляем второй половине
    # плана обе массы, аккумуляторы, центр, журнал и временные разности.
    ordinary = plan.extra_bytes-get(plan,:moment_bytes,0)-get(plan,:candidate_bytes,0)-
        get(plan,:support_bytes,0)-get(plan,:pilot_bytes,0)
    cache = compact && _modular_cell_reuse_bytes(q)<=ordinary÷2 ?
        _modular_cell_reuse(q,x) : nothing
    first = if !compact
        linked_modular_cell_phase(q,x,0.;balance=true)
    elseif isnothing(cache)
        _modular_cell_diagonal(q,x,0.)
    else
        map(copy,_modular_cell_reuse!(cache,0.))
    end
    # Обе опоры принадлежат только этому состоянию. Центр может не входить
    # в основное правило. Все узлы low уже есть среди узлов high.
    (;nz,ne,nk) = q.op
    main = audit ? _modular_envelope(nz,ne,nk) : nothing
    combined = audit ? _modular_envelope(nz,ne,nk) : nothing
    project(rule,envelope=nothing) = _modular_cell_collect(q,x,rule,compact,control;
        first,check_pairs,short,cache,envelope)
    centre = project(_modular_cell_fejer(1),combined)
    updating = refine ? _modular_cell_refine(q,x,plan,control,selection,compact;first,short,cache) : nothing
    low = resonance && !refine ? project(selection.low) : centre
    history = NamedTuple[]
    count = 1
    start = resonance ? plan.level : 2
    for level in start:plan.level
        if resonance
            if refine
                # И младшее, и старшее правила на окончательных панелях
                # собираются за один проход по общим старшим узлам.
                both = _modular_cell_nested(q,x,updating.final,compact,control;
                    first,check_pairs,short,cache,envelope=main)
                low,high = both.low,both.high
            else
                high = project(selection.high,main)
            end
            audit && _modular_envelope_merge!(combined,main)
            other = project(refine ? updating.final.shifted : selection.shifted,combined)
            count = selection.count
        else
            high = project(_modular_cell_fejer(level,plan.rule))
            other = project(_modular_cell_shifted(level,plan.rule))
            count += length(high.rule.nodes)-1+length(other.rule.nodes)
        end
        change = _modular_cell_distance(q,high,low)
        shifted = _modular_cell_distance(q,high,other)
        failures = _modular_cell_gates(control.guard,high.mass)
        extra = if moments
            m = _modular_cell_moment_report(q,control,high,low,other)
            append!(failures,_modular_cell_moment_gates(m))
            (;moments=m)
        else
            NamedTuple()
        end
        _modular_cell_agree(change) || push!(failures,:nested)
        _modular_cell_agree(shifted) || push!(failures,:shifted)
        if resonance
            panels = selection.panels
            if !iszero(panels.summary.status) || panels.reason!==:planned
                push!(failures,:panel_resolution)
            end
        end
        if audit
            arrays = (;high_min=main.minimum,high_max=main.maximum,
                union_min=combined.minimum,union_max=combined.maximum)
            support = linked_modular_cell_envelope(control.low,control.high,
                control.guard.scale,high.rule,other.rule,arrays)
            distinct = refine ? updating.final.count : selection.panels.distinct
            support.high.nodes==length(high.rule.nodes) &&
                support.combined.nodes==distinct ||
                error("контроль опоры использовал иной состав фаз")
            append!(failures,_modular_envelope_failures(support))
            refine && append!(failures,_modular_cell_refine_failures(updating.refinement.decision.action))
        end
        entry = (;level,count,change,shifted,high.mass,failures,extra...)
        push!(history,entry)
        if isempty(failures) || level==plan.level
            direct = _modular_cell_distance(q,high,centre)
            reason = isempty(failures) ? :consistent : :level_limit
            witness = (;level,count,compact,reason,coverage_verified=false,
                control.guard,centre_mass=centre.mass,history,direct)
            resonance && (witness = (;witness...,selection.panels))
            if audit
                witness = (;witness...,support)
                refine && (witness = (;witness...,updating.refinement))
                result = (;high,centre,control,witness,cache,support=arrays)
                return refine ? (;result...,updating.pilot) : result
            end
            return (;high,centre,control,witness,cache)
        end
        low = high
    end
    error("нет двух правил вещественной квадратуры")
end

function _modular_cell_balance_failures(energy)
    b = energy.balance
    failed = Symbol[]
    all(isfinite,b) && all(isfinite,energy.powers) &&
        isfinite(energy.channel_gap) && isfinite(energy.pair_error) ||
        error("нечисловая проверка баланса фаз")
    for k in (:field_plus_used,:field_plus_fresh,:energy_continuity,:seam_power)
        abs(b[k])<=5.e-5 || push!(failed,Symbol(:phase_,k))
    end
    max(energy.channel_gap,energy.pair_error)<=5.e-5 || push!(failed,:phase_channel)
    max(b.seam_L1,b.continuity_L1)<=.05 || push!(failed,:phase_continuity)
    return failed
end

function _modular_cell_finish(q,x,plan,check_pairs;accelerator=:none)
    integral = _modular_cell_quadrature(q,x,plan;check_pairs,accelerator)
    (;high,centre,control,witness) = integral
    result = _modular_complete_step(q,x,high.data;audit=true,check_pairs)
    direct = _modular_complete_step(q,x,centre.data;audit=true,check_pairs)
    gates = _modular_cell_balance_failures(high.energy)
    if witness.reason!==:consistent
        pushfirst!(gates,:quadrature)
    end
    # Линейные источники пересобраны из средних L,P. Канальные мощности
    # в energy относятся к другой проверке, до усреднения произведений.
    info = (;witness...,high.rule...,high.energy,high.rows,high.roundoff,gates)
    cells = (;info,direct,low=control.low.mass,high=control.high.mass)
    if hasproperty(high,:moments)
        a,b = control.low,control.high
        full = (;low_m1=a.m1,low_m2=a.m2,high_m1=b.m1,high_m2=b.m2,
            low_edge=a.edge,high_edge=b.edge,high.moments...)
        cells = (;cells...,moments=full)
    end
    hasproperty(integral,:support) && (cells = (;cells...,integral.support))
    hasproperty(integral,:pilot) && (cells = (;cells...,integral.pilot))
    return (;result...,cells)
end

"""
    linked_modular_cell_integral(q,x; level=4,guard_order=8,check_pairs=false,
        accelerator=:none,cell_rule=:fejer2,cell_moments=false,cell_support=:none,
        cell_candidate_limit=4096)

Адаптивная подстановка на исходных энергетических ячейках с общими
фазами для полевых и фононных сдвигов. Ширина и обе исходные инжекции
постоянны на ячейке. Дисперсия меняется с абсолютной энергией. Средние
по фазе G,L,P и токи возвращаются в прежних осях. Используются открытые
правила Фейера с 3, 7, …, 2^level−1 узлами и независимый сдвинутый Гаусс.
На панелях `:resonance` предел `cell_candidate_limit` относится к отбору
по дугам. Счётчик `count` в `panels.summary` учитывает и отброшенные метки.
Опция `cell_rule=:edge_cubic` у обоих правил сгущает узлы к границам
ячейки для разрешения логарифмических особенностей. Базовое правило
`:fejer2` оставляет исходные координаты. Правило `:resonance` после
двух дуг строит общие панели по текущим матричным моментам. На них
сравниваются два вложенных правила и независимая квадратура Гаусса.
Нехватка разрешения или неоднозначный отбор дают `:panel_resolution`.
На каждом новом состоянии сравниваются две контурные массы на каждой
ячейке. При `cell_moments=true` на тех же узлах измеряются два
следующих момента в координате t=2φ. На дугах используется Gᴿ, на
вещественной оси — обе кинетики по отдельности. Мера dE/(2π) включена.
Дополнительно проверяется концентрация массы около границ по −η Im tr G.
Даже согласие всех оценок не гарантирует полноты спектра.

В `cells` сохранены прямой шаг по центрам, обе контрольные массы, история
изменения правила и обмен энергией при пересборке источников на каждой
фазе. `cells.info.gates` дополняет нарушения уравнений для средних.
При исчерпании бюджета сохраняется диагностический ответ последнего уровня.
В нуле тепловая подготовка заново делит усреднённое L+P по f центра.
Для отдельной сверки профиля и следующего потенциала при заполнении
по фактическим энергиям используйте `linked_modular_cell_thermal`.
С `accelerator=:diagonal` для M3–M8 на полосной БДД вне центра
используется скалярная рекурсия с восстановлением полных матриц.
Обе входные инжекции обязаны быть диагональными. В центре остаётся
прямой путь с теми же границами открытой цепи.

На панелях `:resonance` опция `cell_support=:audit` проверяет основную
опору и объединение с центром и сдвинутыми узлами при тех же весах
интегрирования. В `cells.support` лежат минимум и максимум ΔE(L+P)/(2π)
по фазам до взвешивания, по каждой диагонали и по следу в последней
строке. В `cells.info.support` записаны проверки моментов двух дуг.
Отсутствие сигнала не доказывает полноту спектра.

С `cell_support=:refine` младшее правило исходного разбиения служит
пробой до интегрирования. По двум дугам и значениям L+P на пробных
фазах оценивается допустимый вклад узла. Solver может один раз изменить
геометрию панелей при прежнем числе обращений. В `info.panels` остаётся
первоначальная сетка, в `info.refinement.decision` записана окончательная.
Два вложенных интеграла считаются вместе на окончательной опоре.
В `support.combined` входят её узлы, центр и независимое разбиение.
Пробная таблица и исходные кандидаты хранятся отдельно в `cells.pilot`.
При сомнении сохраняется старая опора с отказом `pilot_resolution`.
Ни одна первоначальная причина отказа панелей не снимается.
"""
function linked_modular_cell_integral(q,x;level::Int=4,guard_order::Int=8,
        check_pairs::Bool=false,accelerator::Symbol=:none,cell_rule::Symbol=:fejer2,
        cell_moments::Bool=false,cell_support::Symbol=:none,cell_candidate_limit::Int=4096)
    _modular_validate_state(q,x)
    plan = _modular_cell_admission(q,level,guard_order,cell_rule,cell_moments,cell_support;
        cell_candidate_limit)
    return _modular_cell_finish(q,x,plan,check_pairs;accelerator)
end
