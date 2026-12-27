# Пробная опора, оба контура и сам повторный выбор принадлежат одному
# входу U,n,p. При изменении входа ни метки, ни оценки не переносятся.
function _modular_cell_refine(q,x,plan,control,selection,compact;first,short,cache)
    p,candidates = selection.initial,selection.candidates
    _modular_candidate_record(selection.panels.summary,plan.candidate_capacity,candidates;op=q.op)
    length(p.low.nodes)<=plan.pilot_nodes || error("превышен размер пробной опоры")
    values = _modular_cell_pilot(q,x,p.low,compact;first,short,cache)
    stats = linked_modular_cell_limits(control.low,control.high,control.guard.scale,p,values)
    chosen = linked_modular_cell_reselect(p,candidates,stats;max_nodes=plan.max_nodes)
    final,decision = chosen.plan,chosen.report
    calls = final.count+count(!iszero,p.low.nodes)
    # Повторные ненулевые обращения с тем же аргументом не бесплатны.
    # Число дополнительных вызовов при коррекции заряда равно длине high.
    calls==decision.count==p.max_real<=plan.max_real &&
        decision.distinct==final.count && length(final.high.nodes)==length(p.high.nodes) &&
        (!decision.changed || isdisjoint(p.low.nodes,final.shifted.nodes)) ||
        error("повторный выбор изменил расход или независимость фаз")
    refinement = (;stats...,decision)
    return (;final,refinement,pilot=(;values,candidates))
end

function _modular_cell_refine_failures(action)
    action in (:invalid,:blocked,:kept,:shrink,:redistribute) ||
        throw(ArgumentError("неизвестное решение о повторном выборе"))
    return action in (:invalid,:blocked) ? [:pilot_resolution] : Symbol[]
end

# У сокращённой записи остались только начало списка и выбранные метки.
# Не считать допустимость на известных метках доказательством глобального
# выбора. Для сохранённого шага повторить полный выбор по всем кандидатам.
function _modular_refinement_replay(known,retained,stats,d;max_nodes)
    p = _modular_cell_panels(known;max_nodes)
    candidate = linked_modular_cell_reselect(p,known,stats;max_nodes)
    candidate.report==d && return candidate.plan
    retained>length(known) && candidate.report.changed ||
        throw(ArgumentError("не воспроизведено решение о повторной сетке"))
    # Скрытые метки могут запретить перенос вообще или исключить несколько
    # первых доноров. Сжатие прекращается при первой недопустимой геометрии.
    if d.action===:blocked
        fallback = _modular_reselect_result(p,p,:blocked)
        fallback.report==d && return fallback.plan
    elseif d.action===:redistribute && candidate.report.action===:redistribute
        i,j = d.donor,d.receiver
        i>candidate.report.donor && i<length(p.orders) && j==candidate.report.receiver &&
            i!=j && p.orders[i]>=7 || throw(ArgumentError("неверный перенос узлов"))
        orders = copy(p.orders)
        orders[i] -= 4
        orders[j] += 4
        trial = _modular_cell_panels(p.bounds,orders;max_nodes)
        f = stats.gap.phase
        result = _modular_reselect_result(trial,p,:redistribute;donor=i,receiver=j)
        result.report==d && _modular_reselect_safe(trial,p,stats.limits,known,max_nodes) &&
            _modular_panel_gap(p.high.nodes,f)-_modular_panel_gap(trial.high.nodes,f)>128eps(Float64) &&
            return trial
    end
    throw(ArgumentError("сдвиг пробной опоры не подтверждён исходными метками"))
end
