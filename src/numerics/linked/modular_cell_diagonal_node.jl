# Полные L и P могут иметь большие внедиагональные элементы даже при
# диагональных источниках. Проверяем всю матрицу один раз. В свёртке и
# скалярных произведениях с диагональными инжекциями нужны только Lᵢᵢ,Pᵢᵢ.
function _modular_cell_node_line(op,A)
    _modular_occupation(op,A)
    line = Array{ComplexF64}(undef,op.nz,op.ne,op.nk)
    @inbounds for k in 1:op.nk, e in 1:op.ne, i in 1:op.nz
        line[i,e,k] = A[i,i,e,k]
    end
    return line
end

# Как в _modular_occupation, масштаб задаёт весь блок (E,k).
function _modular_cell_node_source(A)
    @inbounds for k in axes(A,3), e in axes(A,2)
        scale = defect = 0.
        for i in axes(A,1)
            a = A[i,e,k]
            scale = max(scale,abs(a))
            defect = max(defect,abs(a-conj(a)))
        end
        isfinite(scale) && defect<=1.e-10*scale ||
            throw(ArgumentError("неэрмитова или неконечна инжекция при индексах ($e,$k)"))
    end
    return nothing
end

# Вычисляем один механизм с тем же порядком входных колец, сдвигов и
# встречных весов, что у прямой свёртки. Буфер переиспользуем после
# измерения канала. В суммарную пару каналы попадают в порядке op.terms.
function _modular_cell_node_channel!(part,op,t,L,P,workers;grouped=false)
    plan = (_modular_diagonal_schedule(op,t),)
    blocks = t.rings.blocks
    next = 1
    for (g,b) in enumerate(blocks)
        !isempty(b) && first(b)==next && last(b)<=op.nk &&
            all(k->t.rings.group[k]==g,b) || throw(ArgumentError("изменены границы группы колец"))
        next = last(b)+1
    end
    next==op.nk+1 || throw(ArgumentError("неполное покрытие колец"))
    fill!(part.n,0.)
    fill!(part.p,0.)
    if grouped
        isreal(L) && isreal(P) || throw(ArgumentError("невещественная свёртка LA"))
        _modular_common_la!(part,op,only(plan),L,P,workers)
        _modular_cell_node_source(part.n)
        _modular_cell_node_source(part.p)
        return nothing
    end
    count = op.ne*length(blocks)
    slots = _matsubara_resolvent_workers(workers,count)
    N._production_worker_ranges!(count,slots;nested=true) do _,lo,hi
        while lo<=hi
            start = mod1(lo,op.ne)
            stop = min(op.ne,start+hi-lo)
            _modular_diagonal_block!(part,op,plan,L,P,blocks[cld(lo,op.ne)],start,stop)
            lo += stop-start+1
        end
    end
    _modular_cell_node_source(part.n)
    _modular_cell_node_source(part.p)
    return nothing
end

# Обе _modular_moments сворачивают пространственную пару через dot.
# При диагональном левом множителе достаточно столбца длины nz.
_modular_cell_node_column(A) = reshape(A,size(A,1),1,size(A,2),size(A,3))
_modular_cell_node_columns(x) =
    (;n=_modular_cell_node_column(x.n),p=_modular_cell_node_column(x.p))

"""
    _modular_cell_diagonal_node(q,x,data,phase,weight,pairs;channel_collisions=false)

Моменты одной фазы на полосной БДД с диагональными ядрами. Вход
`x` полный или заранее проверенный через `_modular_compact(q,x)`.
У `data` остаются полные L,P и токи через все грани. Выход имеет поля
и единицы `_modular_cell_node`. При `pairs=true` встречные потоки
вычисляются непосредственно по L,P на исходных парах колец.
Только для передачи по фазам `channel_collisions=true` добавляет к строке
приход минус уход по каждому каналу в А/см².
"""
function _modular_cell_diagonal_node(q,x,data,phase,weight,pairs;
        capture=nothing,grouped_la=false,channel_collisions::Bool=false)
    shifted = _modular_cell_problem(q,phase)
    (;op,line,units,workers) = shifted
    if x isa NamedTuple && hasproperty(x,:n) && x.n isa _ModularDiagonalArray
        _modular_cell_compact(q,x)
        Base.require_one_based_indexing(x.n,x.p)
        z = x
    else
        _modular_validate_state(q,x)
        z = _modular_compact(q,x)
    end
    _modular_diagonal_positive(z.n)
    _modular_diagonal_positive(z.p)
    all(a->isfinite(a) && a>0,units) && isfinite(line.voltage) ||
        throw(ArgumentError("неверные шкалы баланса фазы"))
    Tuple(t.channel for t in op.terms)==op.channels ||
        throw(ArgumentError("изменён набор каналов рассеяния"))
    L = _modular_cell_node_line(op,data.L)
    P = _modular_cell_node_line(op,data.P)
    small = (;data...,L=_modular_cell_node_column(L),P=_modular_cell_node_column(P))
    total = (;n=zero(L),p=zero(P))
    part = (;n=similar(L),p=similar(P))
    source = _modular_cell_node_columns(part)
    scales = (;units.spin,units.current_scale,units.energy_scale_eV,line.voltage)
    power = Vector{Float64}(undef,length(op.terms))
    rates = channel_collisions ? similar(power) : nothing
    pair_error = 0.
    for (c,t) in enumerate(op.terms)
        grouped = grouped_la && t.channel===:acoustic
        _modular_cell_node_channel!(part,op,t,L,P,workers;grouped)
        total.n .+= part.n
        total.p .+= part.p
        direct = _modular_moments(op,small.L,small.P,source,scales)
        all(isfinite,direct) || throw(ArgumentError("нечисловая мощность канала $(t.channel)"))
        power[c] = direct.power
        channel_collisions && (rates[c] = direct.collision)
        if pairs
            # Те же исходные диагонали L,P. Пары с разными сдвигами
            # независимы, внутри сдвига сохраняем порядок суммирования.
            events = grouped ? _modular_common_la_events(op,t,L,P,scales,direct,workers) :
                _modular_events_diagonal(op,t,L,P,scales,direct,workers)
            all(isfinite,events) || throw(ArgumentError("нечисловой обмен по парам $(t.channel)"))
            _modular_pair_balance(direct,events)
            pair_error = max(pair_error,abs(events.power_error))
        end
    end
    all(isfinite,total.n) && all(isfinite,total.p) ||
        throw(ArgumentError("неконечная суммарная инжекция"))
    if !isnothing(capture)
        isreal(total.n) && isreal(total.p) ||
            throw(ArgumentError("компактная передача требует вещественных источников"))
        capture.n .= real.(total.n)
        capture.p .= real.(total.p)
    end
    powers = NamedTuple{op.channels}(Tuple(power))
    moments = _modular_moments(shifted,small,_modular_cell_node_columns(z),
        _modular_cell_node_columns(total))
    profile = _modular_charge(shifted,data.L)
    extra = channel_collisions ? (;collisions=NamedTuple{op.channels}(Tuple(rates))) : NamedTuple()
    return (;phase,weight,profile,moments.current,moments.balance,powers,extra...,pair_error,
        dyson=maximum(data.residual))
end
