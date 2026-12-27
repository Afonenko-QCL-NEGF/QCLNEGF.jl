export linked_modular_cell_integral

function _modular_cell_quadrature(q,x,plan;check_pairs=false,accelerator=:none)
    accelerator in (:none,:diagonal) || throw(ArgumentError("неизвестный решатель фаз"))
    compact = ndims(x.n)==3
    short = !compact && accelerator===:diagonal ? _modular_compact(q,x) : nothing
    # В каждом состоянии полностью обновляем две дуги и исходную фазу.
    # Не переносим ни ранее разрешённые ячейки, ни старый список пиков.
    control = _modular_cell_guard_pair(q,x,plan.guard_order)
    # Кэш принадлежит только этой подстановке. Оставляем второй половине
    # плана обе массы, аккумуляторы, центр, журнал и временные разности.
    cache = compact && _modular_cell_reuse_bytes(q)<=plan.extra_bytes÷2 ?
        _modular_cell_reuse(q,x) : nothing
    first = if !compact
        linked_modular_cell_phase(q,x,0.;balance=true)
    elseif isnothing(cache)
        _modular_cell_diagonal(q,x,0.)
    else
        map(copy,_modular_cell_reuse!(cache,0.))
    end
    project(rule) = _modular_cell_collect(q,x,rule,compact,control;first,check_pairs,short,cache)
    centre = project(_modular_cell_fejer(1))
    low = centre
    history = NamedTuple[]
    count = 1
    for level in 2:plan.level
        high = project(_modular_cell_fejer(level,plan.rule))
        other = project(_modular_cell_shifted(level,plan.rule))
        count += length(high.rule.nodes)-1+length(other.rule.nodes)
        change = _modular_cell_distance(q,high,low)
        shifted = _modular_cell_distance(q,high,other)
        failures = _modular_cell_gates(control.guard,high.mass)
        _modular_cell_agree(change) || push!(failures,:nested)
        _modular_cell_agree(shifted) || push!(failures,:shifted)
        entry = (;level,count,change,shifted,high.mass,failures)
        push!(history,entry)
        if isempty(failures) || level==plan.level
            direct = _modular_cell_distance(q,high,centre)
            reason = isempty(failures) ? :consistent : :level_limit
            witness = (;level,count,compact,reason,coverage_verified=false,
                control.guard,centre_mass=centre.mass,history,direct)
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
    (;high,centre,control,witness) = _modular_cell_quadrature(q,x,plan;check_pairs,accelerator)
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
    return (;result...,cells)
end

"""
    linked_modular_cell_integral(q,x; level=4,guard_order=8,check_pairs=false,
        accelerator=:none,cell_rule=:fejer2)

Адаптивная подстановка на исходных энергетических ячейках с общими
фазами для полевых и фононных сдвигов. Ширина и обе исходные инжекции
постоянны на ячейке. Дисперсия меняется с абсолютной энергией. Средние
по фазе G,L,P и токи возвращаются в прежних осях. Используются открытые
правила Фейера с 3, 7, …, 2^level−1 узлами и независимый сдвинутый Гаусс.
Опция `cell_rule=:edge_cubic` у обоих правил сгущает узлы к границам
ячейки для разрешения логарифмических особенностей. Базовое правило
`:fejer2` оставляет исходные координаты.
На каждом новом состоянии сравниваются две контурные массы на каждой
ячейке. Даже согласие двух оценок не гарантирует полноты спектра.

В `cells` сохранены прямой шаг по центрам, обе контрольные массы, история
изменения правила и обмен энергией при пересборке источников на каждой
фазе. `cells.info.gates` дополняет нарушения уравнений для средних.
При исчерпании бюджета сохраняется диагностический ответ последнего уровня.
С `accelerator=:diagonal` для M3–M8 на полосной БДД вне центра
используется скалярная рекурсия с восстановлением полных матриц.
Обе входные инжекции обязаны быть диагональными. В центре остаётся
прямой путь с теми же границами открытой цепи.
"""
function linked_modular_cell_integral(q,x;level::Int=4,guard_order::Int=8,
        check_pairs::Bool=false,accelerator::Symbol=:none,cell_rule::Symbol=:fejer2)
    _modular_validate_state(q,x)
    plan = _modular_cell_admission(q,level,guard_order,cell_rule)
    return _modular_cell_finish(q,x,plan,check_pairs;accelerator)
end
