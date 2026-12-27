export linked_modular_step_score

const _MODULAR_FIELD_READINGS = (:I,:rP,:mean,:dU,:wn,:wp,:width,:dyson,:psd_relative,
    :jump,:spread,:seam_L1,:continuity_L1,:collision_used,:collision_fresh,:continuity_max,
    :field_plus_used,:field_plus_fresh,:energy_continuity,:seam_power,:window)

"""
    linked_modular_step_score(m, shift)

Оценка одного измеренного свободного шага в ненулевом поле. Передайте
`m = result.metrics` полного прямого шага с `audit=true` и `shift = q.line.shift`.
Учитываются число в долях N₀, потенциал в E₀, токи в А/см² и мощности
за период в Вт/см². Отсутствие хотя бы одного из 21 измерения, неконечные
значения и результаты с коррекцией числа приводят к `ArgumentError`.

`ratios` содержит 20 безразмерных отклонений в единицах допуска с именами
из `linked_modular_failures`. Для знака спектра учитывается только отрицательная
часть. `R` равен максимуму этих отклонений, `W` отдельно измеряет отклонение
на окне в единицах его допуска. В `failures` сохранены исходные проверки
до деления, включая окно. Проверки выбранной квадратуры выполняются отдельно.

Сравнивайте R только на одной мере и при одинаковом статусе окна. Оценка
относится к входу данного шага и ничего не утверждает о его продолжении.
"""
function linked_modular_step_score(m,shift)
    shift isa Int && !iszero(shift) ||
        throw(ArgumentError("для оценки нужен ненулевой целый сдвиг поля"))
    m isa NamedTuple && !hasproperty(m,:after) && !hasproperty(m,:kms) ||
        throw(ArgumentError("нужны измерения свободного шага в поле"))
    for key in _MODULAR_FIELD_READINGS
        x = get(m,key,nothing)
        x isa Real && !(x isa Bool) && isfinite(x) ||
            throw(ArgumentError("нет конечного измерения $key"))
    end
    rows = Pair{Symbol,Float64}[]
    sizehint!(rows,length(_MODULAR_FIELD_READINGS)-1)
    window = Ref(NaN)
    _modular_step_checks(m,shift) do name,x,limit
        value = name===:psd ? max(0.,x) : x
        ratio = Float64(value/limit)
        isfinite(ratio) && ratio>=0 ||
            throw(ArgumentError("недопустимая невязка $name"))
        if name===:window
            window[] = ratio
        else
            push!(rows,name=>ratio)
        end
    end
    isfinite(window[]) && length(rows)==length(_MODULAR_FIELD_READINGS)-1 ||
        error("изменился состав проверок свободного шага")
    ratios = (;rows...)
    return (;ratios,R=maximum(ratios),W=window[],failures=linked_modular_failures(m,shift))
end
