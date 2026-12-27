# Проверяем меру и соответствие сохранённых данных той же подстановке.
# Смена U или источников требует заново получить центр и компактный кэш.
function _modular_pilot_rule(rule)
    hasproperty(rule,:nodes) && hasproperty(rule,:weights) &&
        rule.nodes isa AbstractVector{Float64} && rule.weights isa AbstractVector{Float64} ||
        throw(ArgumentError("нужны вещественные узлы и веса панели"))
    Base.require_one_based_indexing(rule.nodes,rule.weights)
    _modular_cell_rule(rule.nodes,rule.weights)
    return nothing
end

function _modular_pilot_state(q,x,compact,first,short,cache)
    (;nz,ne,nk) = q.op
    shape = _modular_cell_moment_shape(first.L,first.P)
    shape==(compact ? (nz,ne,nk) : (nz,nz,ne,nk)) ||
        throw(DimensionMismatch("оси отклика центра не совпадают с задачей"))
    if compact
        _modular_cell_compact(q,x)
        isnothing(short) || throw(ArgumentError("задана вторая компактная пара"))
        if !isnothing(cache)
            cache.q===q && cache.n==x.n && cache.p==x.p ||
                throw(ArgumentError("компактный кэш построен для другого входа"))
            for A in (first.L,first.P), B in (cache.L,cache.P)
                Base.mightalias(A,B) && throw(ArgumentError("сохраните центр отдельно от буфера кэша"))
            end
            # В кэше хранится уже собранный H. Сравниваем только две
            # его диагонали без плотного преобразования или обращения.
            for k in 1:nk, (j,space) in pairs(q.line.spaces)
                h = _modular_open_hamiltonian(space,k,x.U,q.line.voltage)
                saved = cache.H[j,k]
                h.dv==saved.dv && h.ev==saved.ev ||
                    throw(ArgumentError("изменён потенциал компактного кэша"))
            end
        end
    else
        _modular_validate_state(q,x)
        isnothing(cache) || throw(ArgumentError("кэш диагоналей несовместим с полными матрицами"))
        if !isnothing(short)
            _modular_cell_compact(q,short)
            short.U==x.U && short.mu==x.mu ||
                throw(ArgumentError("не совпали потенциал или химический потенциал"))
            for k in 1:nk, e in 1:ne, j in 1:nz, i in 1:nz
                x.n[i,j,e,k]==(i==j ? short.n[i,e,k] : 0.) &&
                    x.p[i,j,e,k]==(i==j ? short.p[i,e,k] : 0.) ||
                    throw(ArgumentError("не совпали инжекции полного и компактного входов"))
            end
        end
    end
    return nothing
end

"""
    _modular_cell_pilot(q,x,rule,compact;first,short=nothing,cache=nothing)

Снять на узлах исходного младшего правила значения ΔE·(L+P)/(2π)
без веса фазы и деления на норму проектора. Выход Float64 на осях
(nz+1,ne,nk,length(rule.nodes)). Последняя строка содержит след
на той же фазе. Исходный центр используется только при наличии нуля
среди узлов. Канальные мощности и интегралы для пилота не вычисляются.

Передайте в `first` сохранённый центр текущего состояния. Как и у
`_modular_cell_collect`, при переиспользовании компактных буферов
центр надо сохранить через `map(copy,...)`. По завершении таблица
пилота независима от этих буферов. В общий план внешнего шага входит
дополнительный объём таблицы 8·(nz+1)·ne·nk·length(rule.nodes) байт.
"""
function _modular_cell_pilot(q,x,rule,compact::Bool;first,short=nothing,cache=nothing)
    _modular_pilot_rule(rule)
    _modular_pilot_state(q,x,compact,first,short,cache)
    (;nz,ne,nk,step) = q.op
    n = length(rule.nodes)
    bytes = 8*(big(nz)+1)*ne*nk*n
    resident = isnothing(cache) ? q.storage.required_bytes : cache.required_bytes
    bytes+resident<=min(typemax(Int),q.max_bytes) ||
        throw(ArgumentError("не хватает памяти на таблицу пилота объёмом $bytes байт"))
    factor = step/(2π)
    0<factor<Inf || throw(ArgumentError("неверный шаг энергии пилота"))
    values = Array{Float64}(undef,nz+1,ne,nk,n)
    for (j,phase) in pairs(rule.nodes)
        data = _modular_cell_sample(q,x,phase,compact,first,short,cache)
        for k in 1:nk, e in 1:ne
            trace = 0.
            for z in 1:nz
                value = factor*(_modular_envelope_diagonal(data.L,z,e,k)+
                                _modular_envelope_diagonal(data.P,z,e,k))
                values[z,e,k,j] = value
                trace += value
            end
            isfinite(trace) || throw(ArgumentError("неконечная спектральная масса пилота"))
            values[nz+1,e,k,j] = trace
        end
    end
    return values
end

"""
    _modular_cell_nested(q,x,plan1,compact,control;first,check_pairs=false,
        short=nothing,cache=nothing,envelope=nothing)

Собрать `(;low,high)` за один проход по `plan1.high`. Для обоих ответов
сохраняются собственные веса, моменты, токи, балансы и строки фаз
в формате `_modular_cell_collect`. Индексы `plan1.low_index` должны
задавать точное вложение с сохранением порядка. Экстремумы `envelope`
пополняются только по фактической итоговой старшей мере.
"""
function _modular_cell_nested(q,x,plan1,compact::Bool,control;first,check_pairs=false,
        short=nothing,cache=nothing,envelope=nothing)
    (;low,high,low_index) = plan1
    _modular_pilot_rule(low)
    _modular_pilot_rule(high)
    low_index isa AbstractVector{Int} && length(low_index)==length(low.nodes) ||
        throw(DimensionMismatch("нужен один целый индекс на каждый младший узел"))
    Base.require_one_based_indexing(low_index)
    previous = 0
    for (j,i) in pairs(low_index)
        previous<i<=length(high.nodes) && low.nodes[j]==high.nodes[i] ||
            throw(ArgumentError("младшее правило не вложено в старшее в исходном порядке"))
        previous = i
    end
    _modular_pilot_state(q,x,compact,first,short,cache)
    return _modular_cell_sweep(q,x,high,compact,control,plan1;
        first,check_pairs,short,cache,envelope)
end
