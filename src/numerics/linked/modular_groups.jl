export linked_modular_groups

# Нумерация узла (e,k) идёт сначала по кольцу. Храним только лес,
# без списка рёбер и без копии матриц решателя.
function _modular_group_root!(roots,i)
    while roots[i]!=i
        roots[i] = roots[roots[i]]
        i = roots[i]
    end
    return i
end

function _modular_group_link!(roots,n,k,i,j,m)
    for e in 1:n-m
        a = _modular_group_root!(roots,(e-1)*k+i)
        b = _modular_group_root!(roots,(e-1+m)*k+j)
        roots[max(a,b)] = min(a,b)
    end
end

# Для положительной карты tr V(I) отличен от нуля ровно тогда, когда
# карта действует. Физические амплитудные зонды IFR дают сумму ||s||⁴.
function _modular_group_trace(C,probes)
    if !isnothing(probes)
        return C[1,1]*sum(s->sum(abs2,s)^2,eachrow(probes);init=0.)
    end
    return size(C,2)==1 ? sum(C) : tr(C)
end

function _modular_group_support!(roots,op,t,r)
    m = t.shifts[r]
    m>=0 || throw(ArgumentError("отрицательная энергия передачи"))
    em,ab = t.emission[r],t.absorption[r]
    all(x->isfinite(x) && x>=0,(em,ab)) ||
        throw(ArgumentError("неверный вес встречных переходов"))
    # Для нулевого сдвига _modular_apply! использует единичный вес.
    # Направленный процесс со вторым весом нуль тоже связывает узлы
    # в уравнении сохранения, но отмечается как невзаимный.
    within_window = m<op.ne
    enabled = within_window && (iszero(m) || em>0 || ab>0)
    weight = 0.
    ring_pairs = 0
    for j in 1:op.nk, i in 1:op.nk
        pair = _la_pair(t.rings.group[i],t.rings.group[j])
        C = view(t.covariance,:,:,r,pair)
        w = _modular_group_trace(C,t.probes)
        isfinite(w) && w>=0 || throw(ArgumentError("неверная мера ядра $(t.channel)"))
        iszero(w) && continue
        weight += op.wk[i]*op.wk[j]*w
        enabled || continue
        ring_pairs += 1
        # При m>0 начальная энергия нижняя, перестановка колец даёт
        # другое ребро. При m=0 достаточно одной перестановки.
        (m>0 || i<j) && _modular_group_link!(roots,op.ne,op.nk,i,j,m)
    end
    active = ring_pairs>0
    mutual = active && (iszero(m) || (em>0 && ab>0))
    thermal_error = iszero(m) ? 0. : abs(ab-em*exp(-m*op.step/op.kT))
    absorption_weight = active && m>0 ? weight*ab : 0.
    emission_weight = active && m>0 ? weight*em : 0.
    return (;channel=String(t.channel),shift=m,within_window,active,mutual,
        ring_pairs,covariance_weight=weight,absorption_weight,emission_weight,thermal_error)
end

function _modular_group_graph(op,stride,plan)
    (;ne,nk) = op
    -ne<stride<ne || throw(ArgumentError("нет перекрытия поля"))
    roots = collect(1:ne*nk)
    if !iszero(stride)
        for k in 1:nk
            _modular_group_link!(roots,ne,nk,k,k,abs(stride))
        end
    end
    support = [_modular_group_support!(roots,op,t,r) for t in op.terms for r in eachindex(t.shifts)]
    shifts = sort!(unique([a.shift for a in support]))
    active = Bool[any(a->a.shift==m && a.active,support) for m in shifts]
    graph = _field_energy_groups(ne,stride,shifts,active)
    gcd_offset = isempty(graph.offsets) ? 0 : reduce(gcd,graph.offsets)
    plan_matches = plan.n==ne && plan.stride==stride && plan.offsets==graph.offsets &&
        plan.labels==graph.labels && plan.period==graph.period && op.shifts==shifts[active]
    # Родитель имеет меньший номер и уже получил окончательную метку.
    groups = 0
    for x in eachindex(roots)
        if roots[x]==x
            groups += 1
            roots[x] = groups
        else
            roots[x] = roots[roots[x]]
        end
    end
    split = groups!=graph.groups
    rings = (;groups,split,labels=split ? roots : Int[])
    return (;graph...,gcd_offset,planned_groups=plan.groups,plan_matches,rings),support
end

_modular_group_at(g,e) = g.labels[mod1(e,g.period)]

function _modular_group_bins(n)
    return (;sizes=zeros(Int,n),charge=zeros(n),charge_energy_eV=zeros(n),
        collision_used=zeros(n),collision_fresh=zeros(n),used=zeros(n),fresh=zeros(n),
        field=zeros(n),seam_L1=zeros(n),continuity_L1=zeros(n))
end

# Пересчитываем источники непосредственно по n,p,L,P и токи по граням.
# Ошибка шва относится к паре e -> e+stride, в том числе на краях.
@views function _modular_group_direct(q,result,g)
    (;op,line,units) = q
    (;data,used,fresh) = result
    bins = _modular_group_bins(g.groups)
    rings = g.rings.split ? _modular_group_bins(g.rings.groups) : nothing
    rows = zeros(op.ne,4)
    for e in 1:op.ne
        b = _modular_group_at(g,e)
        bins.sizes[b] += 1
        E = op.en[e]*units.energy_scale_eV
        V = line.voltage*units.energy_scale_eV
        for k in 1:op.nk
            L,P = data.L[:,:,e,k],data.P[:,:,e,k]
            w = units.spin*op.wk[k]*op.step/(2π)
            charge = w*real(tr(L))/units.target_dimless
            a = w*units.current_scale
            u = a*real(dot(used.n[:,:,e,k],P)-dot(used.p[:,:,e,k],L))
            f = a*real(dot(fresh.n[:,:,e,k],P)-dot(fresh.p[:,:,e,k],L))
            left,right = a*data.face_current[1,e,k],a*data.face_current[end,e,k]
            rows[e,1] += u
            rows[e,2] += f
            rows[e,3] += left
            rows[e,4] += right
            bins.charge[b] += charge
            bins.charge_energy_eV[b] += E*charge
            if !isnothing(rings)
                i = g.rings.labels[(e-1)*op.nk+k]
                rings.sizes[i] += 1
                rings.charge[i] += charge
                rings.charge_energy_eV[i] += E*charge
                rings.collision_used[i] += u
                rings.collision_fresh[i] += f
                rings.used[i] += (E-V/2)*u
                rings.fresh[i] += (E-V/2)*f
                rings.field[i] += V*left
                rings.continuity_L1[i] += abs(right-left-u)
                j = e+line.shift
                rings.seam_L1[i] += abs(right-(1<=j<=op.ne ? a*data.face_current[1,j,k] : 0.))
                1<=e-line.shift<=op.ne || (rings.seam_L1[i] += abs(left))
            end
        end
        u,f,left,right = rows[e,:]
        bins.collision_used[b] += u
        bins.collision_fresh[b] += f
        bins.used[b] += (E-V/2)*u
        bins.fresh[b] += (E-V/2)*f
        bins.field[b] += V*left
        bins.continuity_L1[b] += abs(right-left-u)
    end
    for e in 1:op.ne
        b,j = _modular_group_at(g,e),e+line.shift
        bins.seam_L1[b] += abs(rows[e,4]-(1<=j<=op.ne ? rows[j,3] : 0.))
        1<=e-line.shift<=op.ne || (bins.seam_L1[b] += abs(rows[e,3]))
    end
    return bins,rows,isnothing(rings) ? g.rings : (;g.rings...,rings...)
end

# Два встречных потока по каждому ребру считаются по L,P и исходному
# ядру. На одном сдвиге храним два числа на энергию, а не все пары колец.
@views function _modular_group_transfer!(tmp,q,data,g,t,r,support,out)
    (;op,units) = q
    m = t.shifts[r]
    scale = units.current_scale*units.spin*op.step/(2π)
    fill!(tmp,0.)
    if support.active
        for i in 1:op.nk, j in 1:op.nk
            C = t.covariance[:,:,r,_la_pair(t.rings.group[i],t.rings.group[j])]
            iszero(_modular_group_trace(C,t.probes)) && continue
            a = scale*op.wk[i]*op.wk[j]
            for low in 1:op.ne-m
                high = low+m
                f = _modular_event(data.L[:,:,low,i],data.P[:,:,high,j],C,t.probes)
                if iszero(m)
                    tmp[low,1] += a*f
                else
                    b = _modular_event(data.L[:,:,high,j],data.P[:,:,low,i],C,t.probes)
                    tmp[low,1] += a*t.absorption[r]*f
                    tmp[low,2] += a*t.emission[r]*b
                end
            end
        end
    end
    elastic = absorption = emission = net_L1 = 0.
    observed_edges = 0
    for low in 1:op.ne-m
        up,down = tmp[low,1],tmp[low,2]
        b = _modular_group_at(g,low)
        if iszero(m)
            out.elastic[b] += up
            elastic += up
            continue
        end
        high = low+m
        out.absorption[b] += up
        out.emission[b] += down
        out.rows[low] += down-up
        out.rows[high] += up-down
        absorption += up
        emission += down
        net_L1 += abs(up-down)
        observed_edges += (!iszero(up) || !iszero(down))
    end
    power = (absorption-emission)*m*op.step*units.energy_scale_eV
    edges = support.active && m>0 ? op.ne-m : 0
    return (;support...,edges,observed_edges,elastic,absorption,emission,net_L1,power)
end

function _modular_group_channels(q,result,g,support)
    (;op,line,units) = q
    transfers = NamedTuple[]
    tmp = zeros(op.ne,2)
    total = zeros(op.ne)
    exchange = zeros(g.groups)
    out = map(op.terms) do t
        a = (;elastic=zeros(g.groups),absorption=zeros(g.groups),emission=zeros(g.groups))
        rows = zeros(op.ne)
        for r in eachindex(t.shifts)
            s = support[length(transfers)+1]
            push!(transfers,_modular_group_transfer!(tmp,q,result.data,g,t,r,s,(;a...,rows)))
        end
        collision,power = zeros(g.groups),zeros(g.groups)
        for e in 1:op.ne
            b = _modular_group_at(g,e)
            collision[b] += rows[e]
            power[b] += (op.en[e]-line.voltage/2)*units.energy_scale_eV*rows[e]
            total[e] += rows[e]
        end
        exchange .+= a.absorption .+ a.emission
        gain = sum(a.elastic)+sum(a.absorption)+sum(a.emission)
        ref = result.channels[t.channel]
        errors = (;gain=gain-ref.gain,loss=gain-ref.loss,
            collision=sum(collision)-ref.collision,power=sum(power)-ref.power)
        (;a...,collision,power,errors)
    end
    return (;channels=NamedTuple{op.channels}(Tuple(out)),transfers,exchange),total
end

function _modular_group_difference(g,a,b)
    L1 = value = 0.
    energy_index = 1
    for i in eachindex(a,b)
        d = a[i]-b[i]
        L1 += abs(d)
        if abs(d)>abs(value)
            value,energy_index = d,i
        end
    end
    return (;L1,value,energy_index,group=_modular_group_at(g,energy_index))
end

@views function _modular_group_errors(result,g,bins,rows,parts,events)
    (;metrics,moments) = result
    sums = (;I=sum(bins.charge),collision_used=sum(bins.collision_used),
        collision_fresh=sum(bins.collision_fresh),used=sum(bins.used),fresh=sum(bins.fresh),
        field=sum(bins.field),seam_L1=sum(bins.seam_L1),continuity_L1=sum(bins.continuity_L1))
    errors = NamedTuple{keys(sums)}(map(k->sums[k]-metrics[k],keys(sums)))
    return (;errors...,field_plus_used=sums.field+sums.used-metrics.field_plus_used,
        field_plus_fresh=sums.field+sums.fresh-metrics.field_plus_fresh,
        pair_power=sums.fresh-sum(c->sum(c.power),parts.channels),
        pair_collision=sums.collision_fresh-sum(events),
        used_rows=_modular_group_difference(g,rows[:,1],moments.collision[:,1]),
        fresh_rows=_modular_group_difference(g,rows[:,2],moments.collision[:,2]),
        pair_rows=_modular_group_difference(g,rows[:,2],events))
end

_modular_group_finite(x::Real) = isfinite(x)
_modular_group_finite(::String) = true
_modular_group_finite(x::Union{NamedTuple,AbstractVector}) = all(_modular_group_finite,x)

"""
    linked_modular_groups(q,result)

Диагностика одного результата `linked_modular_step(q,used)` без изменения
источников. `labels[mod1(e,period)]` даёт номер группы энергии e в рабочем
окне. `gcd_offset` относится к бесконечной сетке (0 при отсутствии сдвигов).
`groups` учитывает края. Если объединение колец скрыло разрыв, `rings.split`
истинно и `rings.labels[(e-1)*nk+k]` задаёт более мелкие классы с отдельным
балансом. В этом балансе модули ошибок шва и непрерывности берутся до
сложения по кольцам. Для основного графа порядок тот же, что в `metrics`.

Векторы `charge` и `charge_energy_eV` содержат доли донорного листа и их
первые моменты на оси E в эВ. `collision_used`, `collision_fresh` в А/см²
пересчитаны непосредственно по источникам, `used`, `fresh`, `field` в Вт/см²
используют ту же конвенцию E−V/2 и знак, что и баланс шага. `errors`
содержит отклонения сумм от метрик, а поля с суффиксом `_rows` дают L1,
наибольшую по модулю подписанную разность, индекс энергии и группу.
`pair_rows` сравнивает прямую свежую инжекцию с независимым подсчётом пар.

В `transfers` каждая строка задаёт канал и сдвиг. `covariance_weight`
суммирует tr V(I) с весами обоих колец до факторов Бозе. Соответствующие
`absorption_weight` и `emission_weight` включают факторы при ненулевом
сдвиге с перекрытием окна. `mutual` означает наличие обоих направлений,
`thermal_error` проверяет их тепловое отношение. Счётчики `edges` и
`observed_edges` относятся к различным энергиям, второй учитывает
фактический поток хотя бы в одном направлении. `net_L1` складывает модули
разностей встречных потоков после суммирования по кольцам. В `channels`
оба потока сохранены по классам. `exchange` в А/см² складывает их без
упругих событий. Эти величины не определяют время релаксации.
"""
function linked_modular_groups(q,result)
    (;op,line,units) = q
    (;data,moments) = result
    (;nz,ne,nk) = op
    keys(result.channels)==op.channels && Tuple(t.channel for t in op.terms)==op.channels ||
        throw(ArgumentError("разные каналы шага и ядер"))
    _modular_validate_state(q,result.used)
    _modular_validate_state(q,result.fresh)
    size(data.L)==size(data.P)==(nz,nz,ne,nk) &&
        size(data.face_current)==(nz+1,ne,nk) && size(moments.collision)==(ne,2) ||
        throw(DimensionMismatch("оси результата не совпадают с задачей"))
    all(x->isfinite(x) && x>0,op.wk) && all(x->isfinite(x) && x>0,units) ||
        throw(ArgumentError("неверная мера шага"))
    # Рабочие массивы и числовые поля результата, без памяти переданных
    # матриц. Резервируем также случай разделённых колец.
    shifts = sum(t->length(t.shifts),op.terms)
    bytes = 8big(ne)*(12nk+22+5length(op.terms))+512big(shifts)
    bytes<=q.max_bytes || throw(ArgumentError("для групп энергий нужно до $bytes байт"))
    g,support = _modular_group_graph(op,line.shift,q.groups)
    bins,rows,rings = _modular_group_direct(q,result,g)
    parts,events = _modular_group_channels(q,result,g,support)
    errors = _modular_group_errors(result,g,bins,rows,parts,events)
    report = (;g...,rings,bins...,parts...,errors)
    _modular_group_finite(report) || throw(ArgumentError("неконечный баланс групп энергий"))
    return report
end
