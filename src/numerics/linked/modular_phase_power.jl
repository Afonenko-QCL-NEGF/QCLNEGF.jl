export linked_modular_phase_plan, linked_modular_phase_power

"""
    linked_modular_phase_plan(nz::Int,ne::Int,nk::Int,s::Int)

Дополнительный план для переноса инжекций и контроля мощности.
`ne` — число всех подузлов, `s` — число подузлов в исходной ячейке.
Учитываем полное состояние для смены старта и рабочие диагонали.
Внешних массивов для сохранения результата измерения нет.
"""
function linked_modular_phase_plan(nz::Int,ne::Int,nk::Int,s::Int)
    min(nz,ne,nk)>0 && s in 3:2:15 && ne%s==0 && ne÷s>=2 ||
        throw(ArgumentError("неверные оси или число подузлов контроля фаз"))
    # Две полные линии и U. Для контроля — до 16 комплексных диагоналей
    # на тонкой оси, включая короткие массивы на родительской сетке.
    # Таблицы вкладов и расписания переиспользуются между каналами.
    state = 32big(nz)^2*ne*nk+8big(nz)
    extra = state+256big(nz)*ne*nk+1024big(ne)+4096
    extra<=typemax(Int) || throw(ArgumentError("переполнение плана контроля фаз"))
    return (;extra_bytes=Int(extra),disk_bytes=0)
end

# Само среднее нельзя пускать в Дайсон как ещё один измеренный отклик.
# Здесь оно служит только аргументом билинейных форм и свёрток.
function _modular_phase_average(A,s)
    nz,ne,nk = size(A)
    B = similar(A,nz,ne÷s,nk)
    for k in 1:nk,j in 1:ne÷s,i in 1:nz
        value = zero(eltype(A))
        for a in 1:s
            value += A[i,(j-1)*s+a,k]
        end
        B[i,j,k] = value/s
    end
    return B
end

_modular_phase_average_pair(x,s) =
    (;n=_modular_phase_average(x.n,s),p=_modular_phase_average(x.p,s))

function _modular_phase_ratios(a,b,wk)
    column = _modular_cell_node_column
    ratio(A,B) = _field_norm_ratio(column(A),column(B),wk)
    out = (;n=ratio(a.n,b.n),p=ratio(a.p,b.p),width=ratio(a.n+a.p,b.n+b.p))
    all(v->isfinite(v) && v<=1.e-10,out) ||
        throw(ArgumentError("свёртка двух кинетик или её фазовое среднее не воспроизводится"))
    return out
end

# Это проверки арифметики на одних и тех же матрицах. Штатные критерии
# приёмки решения, в том числе баланса мощности, применяются отдельно.
function _modular_phase_match(a,b,atol,scale=0.)
    isfinite(a) && isfinite(b) && isfinite(scale) &&
        abs(a-b)<=atol+1.e-10*max(abs(a),abs(b),abs(scale)) ||
        throw(ArgumentError("не воспроизводится баланс на заданных подузлах"))
end

function _modular_phase_coarse_term(op,t,s)
    all(x->isfinite(x) && x>=0,t.covariance) && isnothing(t.probes) &&
        size(t.covariance,2)==1 && length(t.shifts)==length(t.emission)==length(t.absorption) ||
        throw(ArgumentError("нужны положительные диагональные ядра с парными весами"))
    for r in eachindex(t.shifts)
        m = t.shifts[r]
        em,ab = t.emission[r],t.absorption[r]
        0<=m<op.ne && m%s==0 && isfinite(em) && isfinite(ab) && min(em,ab)>=0 &&
            abs(ab-em*exp(-m*op.step/op.kT))<=256eps(Float64)*max(em,ab) ||
            throw(ArgumentError("изменились фаза партнёра или тепловые веса"))
    end
    # Обе передачи используют исходные кольца и ту же ковариацию,
    # включая все запрещённые пары. Меняются только единицы индекса.
    return _ModularTerm(t.channel,t.rings,div.(t.shifts,s),t.emission,t.absorption,
        t.covariance,t.probes)
end

function _modular_pair_balance(direct,pairs)
    for d in (direct.collision,pairs.gain_error,pairs.loss_error)
        _modular_phase_match(d,0.,1.e-6,max(direct.gain,direct.loss))
    end
end

function _modular_phase_product(op,data,source,units)
    value = _modular_moments(op,_modular_cell_node_column(data.L),
        _modular_cell_node_column(data.P),_modular_cell_node_columns(source),units)
    all(isfinite,value) || throw(ArgumentError("неконечное произведение инжекций и отклика"))
    return value
end

function _modular_phase_channel!(op,t,data,units,workers,reference;grouped=false)
    (;L,P,part,total) = data
    _modular_cell_node_channel!(part,op,t,L,P,workers;grouped)
    total.n .+= part.n
    total.p .+= part.p
    direct = _modular_phase_product(op,data,part,units)
    pairs = grouped ? _modular_common_la_events(op,t,L,P,units,direct,workers) :
        _modular_events_diagonal(op,t,L,P,units,direct,workers)
    all(isfinite,pairs) || throw(ArgumentError("неконечный обмен по парам подузлов"))
    scale = max(direct.gain,direct.loss)
    energy = units.energy_scale_eV*(maximum(abs,op.en)+abs(units.voltage)/2)
    _modular_pair_balance(direct,pairs)
    _modular_phase_match(pairs.power,direct.power,1.e-9,energy*scale)
    if !isnothing(reference)
        isnothing(reference.pairs) && throw(ArgumentError("не выполнен исходный контроль пар"))
        for key in keys(direct)
            _modular_phase_match(direct[key],reference[key],
                key in (:power,:power_L1) ? 1.e-9 : 1.e-6)
        end
        for key in keys(pairs)
            watts = key in (:power,:absorption_power,:emission_power,:power_error)
            _modular_phase_match(pairs[key],reference.pairs[key],watts ? 1.e-9 : 1.e-6)
        end
    end
    return (;direct.gain,direct.loss,direct.collision,direct.power,pairs.elastic,
        pairs.absorption,pairs.emission,pairs.absorption_power,pairs.emission_power,
        pair_power=pairs.power)
end

# Знак обоих слагаемых уже включён в ковариации. Считаем произведения
# отклонений непосредственно, без вычитания двух больших мощностей.
function _modular_phase_contrast(op,coarse,units,s,fine,mean,x,y,delta)
    coordinate = covariance_n = covariance_p = 0.
    for k in 1:op.nk
        w = units.spin*op.wk[k]*op.step*units.current_scale/(2π)
        for e in 1:op.ne
            j = cld(e,s)
            centre = (coarse.en[j]-units.voltage/2)*units.energy_scale_eV
            offset = (op.en[e]-coarse.en[j])*units.energy_scale_eV
            c = nP = pL = 0.
            for i in 1:op.nz
                n,p = x.n[i,e,k],x.p[i,e,k]
                L,P = fine.L[i,e,k],fine.P[i,e,k]
                c += real(conj(n)*P-conj(p)*L)
                nP += real(conj(n-y.n[i,j,k])*(P-mean.P[i,j,k]))
                pL += real(conj(p-y.p[i,j,k])*(L-mean.L[i,j,k]))
            end
            coordinate += w*offset*c
            covariance_n += w*centre*nP
            covariance_p -= w*centre*pL
        end
    end
    remainder = delta-coordinate-covariance_n-covariance_p
    out = (;delta,coordinate,covariance_n,covariance_p,remainder)
    all(isfinite,out) || throw(ArgumentError("нечисловая разность двух произведений"))
    return out
end

function _modular_phase_balance(op,data,u,f,units,field)
    used = _modular_phase_product(op,data,u,units)
    fresh = _modular_phase_product(op,data,f,units)
    return (;collision_used=used.collision,collision_fresh=fresh.collision,
        used=used.power,fresh=fresh.power,field_plus_used=field+used.power,
        field_plus_fresh=field+fresh.power)
end

function _modular_phase_left(q,r)
    (;op,units,line) = q
    faces = r.data.face_current
    size(faces)==(op.nz+1,op.ne,op.nk) && all(isfinite,faces) ||
        throw(ArgumentError("неполная матрица токов по граням"))
    left = 0.
    for k in 1:op.nk
        w = units.spin*op.wk[k]*op.step*units.current_scale/(2π)
        for e in 1:op.ne
            left += w*faces[1,e,k]
        end
    end
    field = line.voltage*units.energy_scale_eV*left
    _modular_phase_match(left,r.moments.current[1],1.e-6)
    _modular_phase_match(field,r.metrics.field,1.e-9)
    return left,field
end

"""
    linked_modular_phase_power(q,r)

Сравнить среднее произведений `resolved` и произведение средних `mean`
на одной оси подузлов. Требуется полный `linked_modular_step` в поле
с `check_pairs=true`, БДД M3…M8 или S и прежние фононные передачи.
Токи, приходы и уходы в А/см². Мощности в Вт/см² положительны при
нагреве электронов. `emission_power` — положительная величина отдачи.
Работа поля в обоих балансах использует общую левую грань.

`delta` равна разности двух мощностей. `coordinate` учитывает смещение
энергии подузла от центра, `covariance_n` и `covariance_p` содержат
произведения отклонений со знаками прихода и ухода. `commute` сравнивает
среднее свежих инжекций со свёрткой средних L,P в относительной норме
Фробениуса с весами колец. Эти измерения не подтверждают разрешение
пиков между узлами и не исправляют результат расчёта.
"""
function linked_modular_phase_power(q,r)
    s = _modular_phase_start_axes(q)
    (;op,line,workers) = q
    (;nz,ne,nk) = op
    !hasproperty(r,:cells) && !hasproperty(r,:radial) && !isnothing(r.window) &&
        keys(r.channels)==op.channels && Tuple(t.channel for t in op.terms)==op.channels &&
        all(x->isfinite(x) && x>0,q.units) ||
        throw(ArgumentError("нужен полный шаг на физических подузлах со всеми каналами"))
    for x in (r.used,r.fresh)
        _modular_validate_state(q,x)
    end
    u,f = _modular_compact(q,r.used),_modular_compact(q,r.fresh)
    for A in (u.n,u.p,f.n,f.p)
        _modular_diagonal_positive(A)
    end
    left_current,field = _modular_phase_left(q,r)
    units = (;q.units.spin,q.units.current_scale,q.units.energy_scale_eV,line.voltage)
    coarse = (;nz,nk,ne=ne÷s,step=s*op.step,en=op.en[(s÷2+1):s:end],op.wk,op.covariance)
    data(L,P) = (;L,P,part=(;n=similar(L),p=similar(P)),total=(;n=zero(L),p=zero(P)))
    raw = data(_modular_cell_node_line(op,r.data.L),_modular_cell_node_line(op,r.data.P))
    avg = data(_modular_phase_average(raw.L,s),_modular_phase_average(raw.P,s))
    au,af = _modular_phase_average_pair(u,s),_modular_phase_average_pair(f,s)
    resolved = _modular_phase_balance(op,raw,u,f,units,field)
    mean = _modular_phase_balance(coarse,avg,au,af,units,field)
    for key in keys(resolved)
        current = key in (:collision_used,:collision_fresh)
        _modular_phase_match(resolved[key],r.metrics[key],current ? 1.e-6 : 1.e-9)
    end
    contrast(x,y,d) = _modular_phase_contrast(op,coarse,units,s,raw,avg,x,y,d)
    used = contrast(u,au,resolved.used-mean.used)
    fresh = contrast(f,af,resolved.fresh-mean.fresh)
    values = map(op.terms) do t
        parent = _modular_phase_coarse_term(op,t,s)
        a = _modular_phase_channel!(op,t,raw,units,workers,r.channels[t.channel])
        b = _modular_phase_channel!(coarse,parent,avg,units,workers,nothing)
        averaged = _modular_phase_average_pair(raw.part,s)
        parts = contrast(raw.part,averaged,a.power-b.power)
        ratios = _modular_phase_ratios(averaged,avg.part,op.wk)
        (;resolved=a,mean=b,parts...,commute=ratios)
    end
    channels = NamedTuple{op.channels}(Tuple(values))
    # Прямая сверка обеих полных линий нужна и при совпадении их сумм.
    _modular_phase_ratios(f,raw.total,op.wk)
    commute = _modular_phase_ratios(af,avg.total,op.wk)
    for (name,row) in ((:resolved,resolved),(:mean,mean))
        _modular_phase_match(row.collision_fresh,sum(c->c[name].collision,channels),1.e-6)
        _modular_phase_match(row.fresh,sum(c->c[name].power,channels),1.e-9)
    end
    return (;factor=s,ne,line.shift,left_current,field,resolved,mean,used,fresh,commute,channels)
end
