# Вычисляем две разные величины. Обмен, посчитанный на средних L,P,
# относится к уравнениям ячеек. Обмен на каждой общей фазе до усреднения
# проверяет произведение источника на кинетику при том же самом E.
# Подстановка средних в это произведение в общем случае неверна.
function _modular_cell_node(q,x,data,phase,weight,pairs)
    shifted = _modular_cell_problem(q,phase)
    (;op,line,units,workers) = shifted
    terms = linked_modular_scatter(op,data.L,data.P;workers)
    moments = _modular_moments(shifted,data,x,terms)
    channel = linked_modular_power(op,data.L,data.P,terms.by_channel;
        units.current_scale,units.energy_scale_eV,units.spin,line.voltage,check_pairs=pairs,workers,
        pair_workspace_bytes=q.storage.matrix)
    powers = NamedTuple{op.channels}(Tuple(v.power for v in channel))
    pair_error = pairs ? maximum(abs(v.pairs.power_error) for v in channel) : 0.
    charge = _modular_charge(shifted,data.L)
    return (;phase,weight,profile=charge,moments.current,moments.balance,powers,pair_error,
        dyson=maximum(data.residual))
end

function _modular_cell_energy(nodes,channels)
    function add(f)
        return sum(t->t.weight*f(t),nodes)
    end
    fields = keys(first(nodes).balance)
    balance = NamedTuple{fields}(Tuple(add(t->t.balance[k]) for k in fields))
    powers = NamedTuple{channels}(Tuple(add(t->t.powers[k]) for k in channels))
    return (;balance,powers,pair_error=maximum(t.pair_error for t in nodes),
        channel_gap=abs(sum(powers)-balance.fresh))
end

function _modular_cell_add!(total,data,weight)
    for k in keys(total)
        dest = total[k]
        isnothing(dest) && continue
        if k===:residual
            dest .= max.(dest,data[k])
        else
            dest .+= weight .* data[k]
        end
    end
end

function _modular_cell_sample(q,x,phase,compact,first,short,cache)
    iszero(phase) && return first
    if compact
        return isnothing(cache) ? _modular_cell_diagonal(q,x,phase) :
            _modular_cell_reuse!(cache,phase)
    end
    isnothing(short) || return _modular_cell_diagonal_green(q,short,phase)
    return linked_modular_cell_phase(q,x,phase;balance=true)
end

function _modular_cell_accumulator(first,control)
    total = map(v->isnothing(v) ? nothing : zero(v),first)
    # До усреднения L и P сохраняем моменты каждой кинетики. При
    # компактной подготовке это только физическая диагональ.
    moments = hasproperty(control.high,:m1) ? _modular_cell_moment_arrays(first) : nothing
    return (;total,moments,rows=NamedTuple[])
end

function _modular_cell_accumulate!(out,data,phase,weight,step)
    _modular_cell_add!(out.total,data,weight)
    isnothing(out.moments) || _modular_cell_moment_add!(out.moments,data,phase,weight,step)
    return nothing
end

function _modular_cell_collected(q,rule,compact,control,out)
    (;total,moments,rows) = out
    extra = isnothing(moments) ? NamedTuple() : (;moments)
    (;guard,high) = control
    if compact
        mass = _modular_cell_compact_error(q,total,high,guard.scale)
        return (;data=total,mass,rule,extra...)
    end
    # Внутренние грани линейны относительно L. Устраняем различия
    # порядка суммирования при компенсации токов разного знака.
    hop = q.line.spaces[1].geometry.links
    roundoff = 0.
    for k in 1:q.op.nk, e in 1:q.op.ne, i in 1:q.op.nz-1
        value = 2*(hop[i]*imag(total.L[i,i+1,e,k]))
        roundoff = max(roundoff,abs(value-total.face_current[i+1,e,k]))
        total.face_current[i+1,e,k] = value
    end
    mass = _modular_cell_mass_error(q,total,high,guard.scale)
    energy = _modular_cell_energy(rows,q.op.channels)
    return (;data=total,mass,rule,energy,rows,roundoff,extra...)
end

# Один проход по основному правилу. У вложенного правила собственные
# веса и накопители. Сохраняем обе суммы до перезаписи кэша следующей
# фазой. На одном узле составляем только одну строку по всем каналам.
function _modular_cell_sweep(q,x,rule,compact,control,nested;
        first,check_pairs,short,cache,envelope)
    main = _modular_cell_accumulator(first,control)
    sub = isnothing(nested) ? nothing : _modular_cell_accumulator(first,control)
    j = 1
    for (i,(phase,weight)) in enumerate(zip(rule.nodes,rule.weights))
        data = _modular_cell_sample(q,x,phase,compact,first,short,cache)
        if !compact
            row = !isnothing(short) && !iszero(phase) ?
                _modular_cell_diagonal_node(q,short,data,phase,weight,check_pairs) :
                _modular_cell_node(q,x,data,phase,weight,check_pairs)
            push!(main.rows,row)
        end
        isnothing(envelope) || _modular_envelope_add!(envelope,data,q.op.step)
        _modular_cell_accumulate!(main,data,phase,weight,q.op.step)
        if !isnothing(nested) && j<=length(nested.low_index) && i==nested.low_index[j]
            w = nested.low.weights[j]
            if !compact
                # Строка хранит невзвешенные наблюдаемые. Отделяем
                # изменяемые векторы, чтобы два отчёта были независимы.
                push!(sub.rows,(;row...,weight=w,profile=copy(row.profile),current=copy(row.current)))
            end
            _modular_cell_accumulate!(sub,data,phase,w,q.op.step)
            j += 1
        end
    end
    high = _modular_cell_collected(q,rule,compact,control,main)
    isnothing(nested) && return high
    j==length(nested.low_index)+1 || error("не все узлы вложенного правила учтены")
    low = _modular_cell_collected(q,nested.low,compact,control,sub)
    return (;low,high)
end

function _modular_cell_collect(q,x,rule,compact,control;first,check_pairs=false,short=nothing,
        cache=nothing,envelope=nothing)
    return _modular_cell_sweep(q,x,rule,compact,control,nothing;
        first,check_pairs,short,cache,envelope)
end

function _modular_cell_distance(q,a,b)
    # Обе кинетики до повторного применения ядра. При ненулевой разности
    # сравниваем и обе новые инжекции, чтобы увидеть усиление при свёртке.
    x,y = a.data,b.data
    ma,mb = (;n=x.L,p=x.P),(;n=y.L,p=y.P)
    pair = _modular_pair_errors(q.op,ma,mb)
    sources = _modular_pair_errors(q.op,_modular_prepare_scatter(q,x.L,x.P),
        _modular_prepare_scatter(q,y.L,y.P))
    profile = _modular_cell_profile_gap(q,x.L,y.L)
    common = (;profile,L=pair.wn,P=pair.wp,sources...)
    !hasproperty(a,:energy) && return common
    current = 0.
    for i in 1:q.op.nz+1
        v = 0.
        for k in 1:q.op.nk
            scale = q.units.spin*q.op.wk[k]*q.op.step*q.units.current_scale/(2π)
            for e in 1:q.op.ne
                v += scale*abs(x.face_current[i,e,k]-y.face_current[i,e,k])
            end
        end
        current = max(current,v)
    end
    power = maximum(abs(a.energy.balance[k]-b.energy.balance[k])
        for k in (:used,:fresh,:field_plus_used,:field_plus_fresh,:energy_continuity,:seam_power))
    channel = maximum(abs(a.energy.powers[k]-b.energy.powers[k]) for k in q.op.channels)
    return (;common...,current,power,channel)
end

function _modular_cell_agree(err)
    all(isfinite,err) || error("нечисловая разность двух правил интегрирования")
    return err.profile<=1.e-10 && max(err.L,err.P,err.wn,err.wp,err.width)<=1.e-8 &&
        get(err,:current,0.)<=.05 && max(get(err,:power,0.),get(err,:channel,0.))<=5.e-5
end
