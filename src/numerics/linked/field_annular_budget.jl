# Индикаторы не компенсируются при сложении симметричных участков.
# Знак и компоненты сохраняются отдельно от абсолютной оценки.
function _resonance_terms(row)
    (;ring,channel,integral) = row
    label = (;ring,channel,axis=integral.axis,
        index=get(row,:index,get(integral,:index,nothing)))
    parts = [(;label...,q.lo,q.hi,q.signed,q.shift,q.error) for q in integral.panels]
    if integral.method===:poles
        # Разность с независимым интегралом относится ко всей ячейке.
        (;lo,hi,signed,shift) = integral
        error = integral.candidate.error
        push!(parts,(;label...,lo,hi,signed,shift,error))
    end
    return parts
end

"""
    linked_resonance_budget(rows; atol, rtol=0., keep=8, original=nothing, updated=nothing)

Суммирует результаты по ячейкам, кольцам и каналам. Элемент `rows`
содержит `ring,channel,integral` и необязательный индекс энергии `index`.
Вклады должны быть аддитивны и иметь одинаковые единицы. В `influential`
попадают интервалы с наибольшим отношением оценки к допуску. `remainder`
содержит сумму модулей остальных оценок. `original` задаёт измерение на
исходной сетке, `updated` — такой же интеграл на изменённом решении.
"""
function linked_resonance_budget(rows;atol,rtol=0.,keep=8,original=nothing,updated=nothing)
    !isempty(rows) && keep isa Int && keep>=0 && 0<=rtol<1 ||
        throw(ArgumentError("неверный список интервалов или допуск"))
    bad = findfirst(r->!r.integral.accepted,rows)
    if any(r->isnothing(r.integral.value),rows)
        return (;accepted=false,reason=:incomplete,first_failure=bad,value=nothing,
            error=nothing,numerical_error=nothing,influential=NamedTuple[],remainder=nothing,
            measurement_change=nothing,solution_change=nothing)
    end
    total(k) = mapreduce(r->r.integral[k],_resonance_add,rows)
    value,error = total(:value),total(:error)
    numerical_error = total(:numerical_error)
    limit = _resonance_limit(value,atol,rtol)
    parts = reduce(vcat,map(_resonance_terms,rows))
    sort!(parts;by=t->_resonance_score(t.error,limit),rev=true)
    last = min(keep,length(parts))
    influential = parts[1:last]
    remainder = mapreduce(t->t.error,_resonance_add,view(parts,last+1:length(parts));
        init=map(zero,error))
    measurement_change = isnothing(original) ? nothing : _resonance_sub(value,original)
    solution_change = isnothing(updated) ? nothing : _resonance_sub(updated,value)
    accepted = isnothing(bad) && _resonance_score(error,limit)<=1
    reason = accepted ? :tolerance : isnothing(bad) ? :total : :incomplete
    return (;value,error,numerical_error,influential,remainder,measurement_change,solution_change,
        accepted,reason,first_failure=bad)
end
