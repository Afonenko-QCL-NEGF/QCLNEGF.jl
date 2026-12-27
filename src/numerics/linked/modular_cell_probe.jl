export linked_modular_cell_probe

# Прямые шаги выполняются последовательно. Сверх одного шага учитываем
# исходную пару, её свежий выход и его перенос, по две таблицы I,J для
# A…F, временные оси и отчёты обоих направлений. G,L,P между шагами
# не нужны. Хранить предыдущие инжекции для сравнения dI тоже не нужно.
function _modular_cell_probe_bytes(q)
    (;nz,ne,nk) = q.op
    small = 12big(ne)*nk+4big(ne)+80big(nz+1)+1024
    required = big(q.storage.required_bytes)+6big(q.storage.matrix)+sizeof(Float64)*small
    required<=typemax(Int) || throw(ArgumentError("слишком большой размер пробы по фазе"))
    return Int(required)
end

# Вклад каждого (E,k) уже содержит меру, спин и полный вес ячейки ΔE.
# Нормировка заряда та же, что в _modular_charge, ток усреднён по длине.
function _modular_cell_probe_nodes(q,data)
    (;op,units) = q
    charge = zeros(op.ne,op.nk)
    current = similar(charge)
    length2 = 2sum(op.widths)
    for k in 1:op.nk
        a = units.spin*op.wk[k]*op.step/(2π*units.target_dimless)
        b = units.spin*op.wk[k]*op.step*units.current_scale/(2π)
        for e in 1:op.ne
            t = flow = 0.
            for i in 1:op.nz
                t += real(data.L[i,i,e,k])
                flow += op.widths[i]*(data.face_current[i,e,k]+data.face_current[i+1,e,k])
            end
            charge[e,k] = a*t
            current[e,k] = b*flow/length2
        end
    end
    all(isfinite,charge) && all(isfinite,current) || error("нечисловой вклад узла пробы")
    return (;charge,current,op.en,op.radii)
end

function _modular_cell_probe_entry(q,r)
    nodes = _modular_cell_probe_nodes(q,r.data)
    index = argmax(i->abs(nodes.charge[i]),CartesianIndices(nodes.charge))
    e,k = Tuple(index)
    peak = (;e,k,energy=nodes.en[e],radius=nodes.radii[k],
        I=nodes.charge[index],J=nodes.current[index])
    (;metrics,profile,moments) = r
    (;current,balance) = moments
    channels = NamedTuple{keys(r.channels)}(Tuple(v.power for v in r.channels))
    report = (;metrics.I,J=metrics.current_mean,profile,current,power=balance.fresh,
        balance,channels,metrics.wn,metrics.wp,metrics.width,metrics.dU,metrics.rP,metrics.jump,peak)
    return (;report,nodes)
end

function _modular_cell_probe_difference(row,reference)
    a,b = row.report,reference.report
    A,B = row.nodes,reference.nodes
    index = CartesianIndex(1,1)
    largest = -1.
    sum_dI = correction = 0.
    for i in CartesianIndices(A.charge)
        d = A.charge[i]-B.charge[i]
        if abs(d)>largest
            largest = abs(d)
            index = i
        end
        # У больших встречных вкладов малая разность может быть
        # чувствительна к порядку сложения по кольцам и энергиям.
        t = d-correction
        total = sum_dI+t
        correction = (total-sum_dI)-t
        sum_dI = total
    end
    e,k = Tuple(index)
    peak = (;e,k,energy=A.en[e],reference_energy=B.en[e],radius=A.radii[k],
        dI=A.charge[index]-B.charge[index],dJ=A.current[index]-B.current[index])
    return (;dI=a.I-b.I,dJ=a.J-b.J,dprofile=a.profile-b.profile,dcurrent=a.current-b.current,
        dpower=a.power-b.power,dwn=a.wn-b.wn,dwp=a.wp-b.wp,dwidth=a.width-b.width,
        peak,sum_dI)
end

function _modular_cell_probe_compare(row,previous,original)
    return (;row.report...,previous=_modular_cell_probe_difference(row,previous),
        original=_modular_cell_probe_difference(row,original))
end

function _modular_cell_probe_centre(q,x)
    r = linked_modular_step(q,x;audit=false)
    return _modular_cell_probe_entry(q,r),r.fresh
end

function _modular_cell_probe_transfer(moved,x,fresh,offset)
    used = _modular_offset_state(moved,x,offset)
    r = linked_modular_step(moved,used;audit=false)
    carried = _modular_offset_state(moved,fresh,offset)
    transferred = _modular_pair_errors(moved.op,r.fresh,carried)
    return _modular_cell_probe_entry(moved,r),r.fresh,transferred
end

function _modular_cell_probe_side(q,moved,x,offset,a,fresh)
    # У B дисперсия взята по исходным граням. В энергетическом
    # моменте и B, и C используется фактическая точка внутри ячейки.
    b = _modular_cell_probe_entry(moved,_modular_complete_step(moved,x,
        linked_modular_cell_phase(q,x,offset);audit=false))
    c = _modular_cell_probe_entry(moved,linked_modular_step(moved,x;audit=false))
    d,y,transferred = _modular_cell_probe_transfer(moved,x,fresh,offset)
    # E и F построены из одного выхода D. Меняется только U.
    e = _modular_cell_probe_entry(moved,linked_modular_step(moved,(;y...,U=x.U);audit=false))
    f = _modular_cell_probe_entry(moved,linked_modular_step(moved,y;audit=false))
    return (;offset,B=_modular_cell_probe_compare(b,a,a),C=_modular_cell_probe_compare(c,b,a),
        D=(;_modular_cell_probe_compare(d,c,a)...,transferred),
        E=_modular_cell_probe_compare(e,d,a),F=_modular_cell_probe_compare(f,e,a))
end

"""
    linked_modular_cell_probe(q,x; fraction=.25)

Разложить чувствительность полевого шага к смещению ±`fraction` при
0 < fraction < 1/2. A — исходные центры. B — точки внутри тех же
ячеек с интегралом Γ по исходным граням. C — вместе с точками смещены
грани, значения n,p по индексам прежние. D — перенесены также n,p
по правилу `linked_modular_offset`. Для E берётся свежая пара D при
исходном U. Для F берётся тот же выход D вместе с его новым U.

В каждом результате I и профиль нормированы на целевой лист, J и все
токи по граням даны в А/см². Поле `power` и значения `channels` дают
мощность свежих столкновений в Вт/см², со знаком изменения энергии
электронов. Поля `wn,wp,width` сравнивают свежую пару со входом этого
же шага. В `D.transferred` она сравнивается с переносом свежей пары A.

Для B…F в `previous` и `original` приведены разности с предыдущим
этапом и с A. Поле `peak` указывает узел максимального |I|, для разности
— максимального |dI| при одинаковых индексах e,k. Энергии в E₀, радиусы
в 1/L₀. Сумма вкладов узлов `sum_dI` служит проверкой полного dI.
Все одиннадцать шагов диагностические, без смешивания и отбора по сходимости.
"""
function linked_modular_cell_probe(q,x;fraction=.25)
    f = _modular_cell_offset(q,fraction)
    f>0 && !iszero(q.line.shift) ||
        throw(ArgumentError("для пробы нужны ненулевое поле и доля шага в (0,1/2)"))
    _modular_validate_state(q,x)
    required_bytes = _modular_cell_probe_bytes(q)
    required_bytes<=q.max_bytes ||
        throw(ArgumentError("для пробы по фазе нужно $required_bytes байт"))
    left = _modular_cell_problem(q,-f)
    right = _modular_cell_problem(q,f)
    a,fresh = _modular_cell_probe_centre(q,x)
    minus = _modular_cell_probe_side(q,left,x,-f,a,fresh)
    plus = _modular_cell_probe_side(q,right,x,f,a,fresh)
    return (;fraction=f,required_bytes,A=a.report,minus,plus)
end
