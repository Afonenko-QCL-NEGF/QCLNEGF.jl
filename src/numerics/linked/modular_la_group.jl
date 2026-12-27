export linked_modular_la_group, linked_modular_la_group_plan

_modular_la_profile(model) = _modular_diagonal_profile(model) && model.la===:inelastic_paired

# Пробный оператор предназначен только для измерения на сохранённых L,P.
# Он никогда не заменяет q.op и не участвует в обновлении Σ, U или числа.
function _modular_la_group_setup(q,p,la_options,workers)
    hasproperty(q,:offgrid) && q.offgrid.factor in (3,5) &&
        _modular_la_profile(q.model) && q.dispersion===:causal && workers>0 ||
        throw(ArgumentError("для контроля LA нужны БДД M5…M8 или S, подузлы 3 или 5 и положительное число работников"))
    (;op,line,units,el,offgrid) = q
    (;grids,scales) = el
    s = offgrid.factor
    _check_linked_period(p,scales,grids,op.nz)
    iszero(p.F_bias) && p.Tᴸ==p.Tᴸᴼ && p.g_s==units.spin &&
        all(x->isfinite(x) && x>0,units) &&
        scales.E₀_eV==units.energy_scale_eV && ustrip(u"A/cm^2",scales.J₀)==units.current_scale &&
        N._scaled_physics(p,scales).Nᴰ²ᴰ==units.target_dimless ||
        throw(ArgumentError("изменены физические параметры, единицы или модель LA"))
    op.ne==offgrid.ne*s==line.N==line.M && op.step==offgrid.step/s==line.step &&
        op.en==grids.ε==line.z && op.x==grids.x && op.widths==grids.wˣ &&
        op.wk==grids.wᵏ && op.radii==grids.κ && line.shift==offgrid.shift*s &&
        line.voltage==line.shift*op.step && q.pad==offgrid.pad*s==abs(line.shift)*line.h ||
        throw(ArgumentError("не совпали грани, оси, шаг или поле подузлов"))
    phonon = q.model.lo===:off ? nothing : N.scaled_value(p.ħωᴸᴼ,scales,:energy)
    _,stride = _modular_spacing(op.en,phonon)
    stride==op.stride || throw(ArgumentError("изменилась передача LO"))
    # Сверяем и унаследованные каналы, включая позицию IFR перед сплавом
    # в M8 и S5. Подмена профиля при той же LA не должна пройти измеритель.
    _modular_phase_transfers(q,s)
    keys_allowed = (:cutoff,:vertex,:order,:nangle,:phase_limit,:workers)
    all(k->k in keys_allowed,keys(la_options)) && get(la_options,:vertex,:cell)===:cell ||
        throw(ArgumentError("ожидались исходные параметры клеточной LA"))
    mode = _modular_modes(op,false,:inelastic_paired,false,false,false,:diagonal,1,1)
    separate = _modular_modes(op,false,:inelastic_paired,false,false,false,:diagonal,1,op.nk)
    options = merge(la_options,(;workers))
    old_axis = (;op.nz,offgrid.ne,offgrid.step)
    rule(axis) = _modular_la_rule(p,scales,grids,axis,mode;options...)
    coarse,fine = rule(old_axis),rule(op)
    coarse.a.kT==op.kT==fine.a.kT || throw(ArgumentError("изменилась температура LA"))
    return (;mode,separate,old_axis,coarse,fine)
end

function _modular_la_group_plan(q,setup,workers)
    (;nz,ne,nk) = q.op
    n = setup.fine.a.shifts+1
    s = q.offgrid.factor
    slots = _matsubara_resolvent_workers(workers,n)
    # Четыре комплексные диагонали L,P,n′,p′. Работа по сдвигам
    # требует по три вектора длины ne на поток и O(s² n) для пар групп.
    lines = 64big(nz)*ne*nk
    scratch = 8big(ne)*(3big(slots)+nk+12)+8big(n)*(3s^2+8)
    pairs = _modular_pairs(big(nk))
    kernels = 8big(nz)*(2big(n)*(1+pairs)+1+nz+256)
    tables = (4096+256pairs)*n+1024big(slots)+2^20
    extra = lines+scratch+kernels+tables
    required = big(q.storage.required_bytes)+extra
    required<=typemax(Int) || throw(ArgumentError("переполнение плана измерения LA"))
    return (;slots,coarse_shifts=setup.coarse.a.shifts,fine_shifts=n-1,
        extra_bytes=Int(extra),required_bytes=Int(required))
end

"""
    linked_modular_la_group_plan(q,p;la_options,workers=q.workers)

Память измерителя межгруппового обмена и число положительных оболочек LA.
`extra_bytes` прибавляется к плану исходной точки на подузлах.
"""
function linked_modular_la_group_plan(q,p;la_options::NamedTuple,workers::Int=q.workers)
    setup = _modular_la_group_setup(q,p,la_options,workers)
    return _modular_la_group_plan(q,setup,workers)
end

function _modular_la_group_terms(q,setup)
    (;op,offgrid) = q
    old = only(t for t in op.terms if t.channel===:acoustic)
    check,opened = _modular_la(setup.old_axis,setup.mode,setup.coarse)
    old.shifts==offgrid.factor .* check.shifts && old.emission==check.emission &&
        old.absorption==check.absorption && old.covariance==check.covariance &&
        old.rings.group==check.rings.group && old.rings.blocks==check.rings.blocks &&
        old.rings.relative==check.rings.relative && isnothing(old.probes) &&
        op.la_opened_pairs==opened ||
        throw(ArgumentError("исходная акустическая мера не воспроизводится по параметрам"))
    fine,open_fine = _modular_la(op,setup.mode,setup.fine)
    raw,open_raw = _modular_la(setup.old_axis,setup.separate,setup.coarse)
    fine_rings,open_rings = _modular_la(op,setup.separate,setup.fine)
    all(iszero,open_raw) && all(iszero,open_rings) ||
        throw(ArgumentError("раздельные кольца не могут открывать запрещённые пары"))
    original_rings = _ModularTerm(raw.channel,raw.rings,offgrid.factor .* raw.shifts,
        raw.emission,raw.absorption,raw.covariance,raw.probes)
    # В упругом контроле складываем ковариации до множителей Бозе.
    # Каждая уже включает свой вес интеграла и общий масштаб kBT.
    elastic = _modular_term(:acoustic,fine.rings,op.nz,true)
    for r in eachindex(fine.shifts)
        @views elastic.covariance[:,:,1,:] .+= fine.covariance[:,:,r,:]
    end
    original_support = _modular_la_group_mask(op,old,original_rings,opened,setup.coarse.a)
    fine_support = _modular_la_group_mask(op,fine,fine_rings,open_fine,setup.fine.a)
    return (;original=old,original_rings,fine,fine_rings,elastic,original_support,fine_support)
end

# Различаем обязательный кинематический нуль и нулевой блок после
# квадратуры. На m-й оболочке непрерывная передача не выше (m+1)h.
# В мерах внедиагональной пары учтены обе перестановки радиусов.
function _modular_la_group_mask(op,grouped,raw,opened,axis)
    raw.shifts==grouped.shifts && raw.emission==grouped.emission &&
        raw.absorption==grouped.absorption ||
        throw(ArgumentError("изменены передачи или тепловые веса при разбиении колец"))
    pairs = [let
        index,w = _modular_weight(grouped.rings,i,j)
        index==1 || throw(ArgumentError("контроль ожидает одну группу LA"))
        (;id=_la_pair(i,j),i,j,weight=w,min_energy=axis.hv*abs(op.radii[i]-op.radii[j]))
    end for j in 1:op.nk for i in 1:j]
    abs(sum(p->p.weight,pairs)-1)<=64eps(Float64)*op.nk ||
        throw(ArgumentError("не нормирована мера пар колец"))
    average = zeros(op.nz)
    rows = map(eachindex(raw.shifts)) do r
        upper = min(axis.cap,r*axis.step)
        zero_pairs,kinematic,other_zeros = Int[],Int[],Int[]
        fill!(average,0.)
        for pair in pairs
            column = view(raw.covariance,:,1,r,pair.id)
            for z in eachindex(average)
                average[z] += pair.weight*column[z]
            end
            if iszero(column)
                push!(zero_pairs,pair.id)
                push!(pair.min_energy>=upper ? kinematic : other_zeros,pair.id)
            elseif pair.min_energy>upper*(1+64eps(Float64))
                throw(ArgumentError("в раздельной LA обнаружена кинематически запрещённая пара"))
            end
        end
        ref = view(grouped.covariance,:,1,r,1)
        isapprox(average,ref;rtol=64eps(Float64)*op.nk) ||
            throw(ArgumentError("не восстановлено среднее по исходным кольцам"))
        opened_ids = iszero(ref) ? Int[] : copy(zero_pairs)
        length(opened_ids)==opened[r] || throw(ArgumentError("изменён счётчик открытых пар LA"))
        weight(ids) = sum(i->pairs[i].weight,ids;init=0.)
        return (;native_shift=r-1,shift=raw.shifts[r],upper,kinematic,other_zeros,
            opened_ids,opened_count=opened[r],opened_weight=weight(opened_ids),
            kinematic_weight=weight(kinematic),zero_weight=weight(zero_pairs))
    end
    return (;pairs,rows)
end

# Граф с пробной LA служит только для подсчёта связности. Разрезы
# до конца измерения задаёт граф исходной задачи, включая полевые швы.
function _modular_la_group_graph(q,la)
    (;op,line) = q
    terms = [t.channel===:acoustic ? la : t for t in op.terms]
    shifts = sort!(unique([t.shifts[r] for t in terms for r in eachindex(t.shifts)
        if !iszero(view(t.covariance,:,:,r,:))]))
    probe = (;op.ne,op.nk,op.step,op.kT,op.wk,terms,shifts)
    plan = _field_energy_groups(op.ne,line.shift,shifts,trues(length(shifts)))
    g,support = _modular_group_graph(probe,line.shift,plan)
    g.plan_matches && all(t->!t.active || t.mutual,support) ||
        throw(ArgumentError("нарушена взаимность переходов по пробному графу"))
    return g,[t for t in support if t.channel=="acoustic"]
end

@views function _modular_la_group_trace(q,g,L,P,source)
    (;op,units) = q
    trace = zeros(g.groups)
    for k in 1:op.nk
        w = units.current_scale*units.spin*op.step*op.wk[k]/(2π)
        for e in 1:op.ne
            gain = real(dot(source.n[:,e,k],P[:,e,k]))
            loss = real(dot(source.p[:,e,k],L[:,e,k]))
            trace[_modular_group_at(g,e)] += w*(gain-loss)
        end
    end
    return trace
end

# Временная строка содержит встречные положительные потоки по каждой
# нижней энергии. Высота в индексе m отвечает одному физическому кванту.
# Внутригрупповые пары исключаем до суммирования через разрез.
function _modular_la_group_pairs(q,g,t,support,L,P,workers)
    (;op,units) = q
    n = length(t.shifts)
    slots = _matsubara_resolvent_workers(workers,n)
    data = (;L=_ModularPairDiagonal(L),P=_ModularPairDiagonal(P))
    events = zeros(n,3)
    flow,net,power = ntuple(_->zeros(g.groups,g.groups,n),3)
    observed = zeros(Int,n)
    N._production_worker_ranges!(n,slots;nested=true) do _,lo,hi
        tmp = zeros(op.ne,2)
        scratch = (;elastic=zeros(g.groups),absorption=zeros(g.groups),
            emission=zeros(g.groups),rows=zeros(op.ne))
        for r in lo:hi
            row = _modular_group_transfer!(tmp,q,data,g,t,r,support[r],scratch)
            events[r,1],events[r,2],events[r,3] = row.elastic,row.absorption,row.emission
            observed[r] = row.observed_edges
            m = t.shifts[r]
            iszero(m) && continue
            u = m*op.step*units.energy_scale_eV
            for low in 1:op.ne-m
                a,b = _modular_group_at(g,low),_modular_group_at(g,low+m)
                a==b && continue
                up,down = tmp[low,1],tmp[low,2]
                flow[a,b,r] += up
                flow[b,a,r] += down
                # Сохраняем разности до редукции по энергиям и сдвигам.
                i,j = minmax(a,b)
                net[i,j,r] += a<b ? down-up : up-down
                power[i,j,r] += u*(up-down)
            end
        end
    end
    return (;events,flow,net,power,observed_edges=sum(observed))
end

function _modular_la_group_ratio(net,activity,threshold)
    resolved = activity>threshold
    sign_resolved = abs(net)>threshold
    return (;relative=resolved ? net/activity : 0.,resolved,sign_resolved)
end

function _modular_la_group_summary(q,g,t,support,graph,L,P,part,workers)
    (;op,units,line) = q
    scales = (;units.current_scale,units.spin,units.energy_scale_eV,line.voltage)
    _modular_cell_node_channel!(part,op,t,L,P,workers)
    direct = _modular_moments(op,_modular_cell_node_column(L),_modular_cell_node_column(P),
        _modular_cell_node_columns(part),scales)
    trace = _modular_la_group_trace(q,g,L,P,part)
    rows = _modular_la_group_pairs(q,g,t,support,L,P,workers)
    totals = _modular_event_totals(rows.events,op,t,scales,direct)
    all(isfinite,direct) && all(isfinite,totals) && all(isfinite,trace) &&
        all(x->isfinite(x) && x>=0,rows.flow) && all(isfinite,rows.net) &&
        all(isfinite,rows.power) || throw(ArgumentError("неверный поток или мощность LA"))
    incoming,outgoing,net = ntuple(_->zeros(g.groups),3)
    pairs = [let
        a_to_b = sum(view(rows.flow,a,b,:))
        b_to_a = sum(view(rows.flow,b,a,:))
        net_to_a = sum(view(rows.net,a,b,:))
        power = sum(view(rows.power,a,b,:))
        incoming[a] += b_to_a
        outgoing[a] += a_to_b
        incoming[b] += a_to_b
        outgoing[b] += b_to_a
        net[a] += net_to_a
        net[b] -= net_to_a
        (;a,b,a_to_b,b_to_a,net_to_a,power,activity=a_to_b+b_to_a)
    end for a in 1:g.groups-1 for b in a+1:g.groups]
    activity = incoming+outgoing
    trace_error = maximum(abs,trace-net)
    sum_error = maximum(abs,net-(incoming-outgoing))
    threshold = max(64eps(Float64)*max(direct.gain,direct.loss),trace_error,sum_error,
        abs(direct.collision),abs(totals.gain_error),abs(totals.loss_error),abs(sum(net)))
    ratios = [_modular_la_group_ratio(net[i],activity[i],threshold) for i in eachindex(net)]
    cuts = [(;p...,_modular_la_group_ratio(p.net_to_a,p.activity,threshold)...) for p in pairs]
    return (;groups=graph.rings.groups,energy_groups=graph.groups,shifts=copy(t.shifts),
        active_shifts=[s.shift for s in support if s.active],
        covariance_weight=sum(s->s.covariance_weight,support),
        thermal_error=maximum(s->s.thermal_error,support),rows.observed_edges,
        incoming,outgoing,net,activity,relative=[r.relative for r in ratios],
        resolved=[r.resolved for r in ratios],sign_resolved=[r.sign_resolved for r in ratios],
        threshold,cuts,trace,trace_error,sum_error,cross_power=sum(p->p.power,pairs),
        direct...,totals.elastic,totals.absorption,totals.emission,
        totals.absorption_power,totals.emission_power,pair_power=totals.power,
        totals.gain_error,totals.loss_error,totals.power_error)
end

"""
    linked_modular_la_group(q,p,L,P; la_options,workers=q.workers,max_bytes=q.max_bytes)

Измерить обмен LA на сохранённых физических L,P формы (z,z,E,k).
`q` — БДД M5…M8 или S после `linked_modular_offgrid` с 3 либо 5 подузлами.
Передайте исходные физические параметры `p` при нуле и те же `la_options`,
что и при сборке точки. Функция проверяет воспроизведение исходной LA.
У `original` сохранены её сдвиги, у `fine` повторная квадратура до той же
отсечки с шагом электронной сетки, у `elastic` все оболочки тонкой меры
объединены до умножения на факторы Бозе. `original_rings` и `fine_rings`
разделяют те же электронные кольца при неизменных мерах передач.
В `original_support` и `fine_support` для каждой оболочки перечислены
идентификаторы кинематических и остальных нулей, открытых пар и их меры.
Мера относится к кольцам до умножения на L,P. G, источники и U не обновляются.

Номер исходной компоненты энергии e равен `labels[mod1(e,period)]`.
Векторы и `cuts` всех трёх измерений относятся к этим компонентам.
Внутреннее `groups` у каждого измерения считает компоненты с его ядром.
Потоки в А/см². Знак `net` положителен при притоке, `net_to_a` равен
`b_to_a−a_to_b`. Встречные потоки сохраняются отдельно. `trace` —
независимая сумма столкновений с собранными инжекциями. `power` в Вт/см²
положительна при нагреве электронов, `cross_power` учитывает только пары
разных исходных групп. В мощности по следу используется (E−eV/2) в эВ.

`threshold` в А/см² — максимум 64 eps от полного потока и наблюдаемых
ошибок парных сумм, следа и сохранения числа. `resolved` означает, что
сумма встречных потоков выше этого порога. Тогда `relative` равна отношению
знаковой разности к сумме, иначе записан 0. `sign_resolved` означает, что
модуль разности выше порога. Это контроль округления на заданных L,P.
Он не оценивает сходимость решения, полноту окна или точность квадратуры.
"""
function linked_modular_la_group(q,p,L,P;la_options::NamedTuple,workers::Int=q.workers,
        max_bytes::Int=q.max_bytes)
    setup = _modular_la_group_setup(q,p,la_options,workers)
    plan = _modular_la_group_plan(q,setup,workers)
    plan.required_bytes<=min(q.max_bytes,max_bytes) ||
        throw(ArgumentError("для измерения LA нужно $(plan.required_bytes) байт"))
    (;op,line,offgrid) = q
    all(A->A isa AbstractArray{ComplexF64,4} && size(A)==(op.nz,op.nz,op.ne,op.nk),(L,P)) ||
        throw(DimensionMismatch("ожидались полные L,P на исходных осях (z,z,E,k)"))
    l,h = _modular_cell_node_line(op,L),_modular_cell_node_line(op,P)
    all(A->all(x->isreal(x) && real(x)>=0,A),(l,h)) ||
        throw(ArgumentError("нужны неотрицательные вещественные диагонали L,P"))
    terms = _modular_la_group_terms(q,setup)
    g,all_support = _modular_group_graph(op,line.shift,q.groups)
    g.plan_matches && !g.rings.split && g.groups==offgrid.factor==q.groups.groups &&
        all(t->!t.active || t.mutual,all_support) ||
        throw(ArgumentError("изменён граф исходных групп или встречная передача"))
    support = [t for t in all_support if t.channel=="acoustic"]
    part = (;n=similar(l),p=similar(h))
    function measure(t)
        graph,rows = t===terms.original ? (g,support) : _modular_la_group_graph(q,t)
        return _modular_la_group_summary(q,g,t,rows,graph,l,h,part,workers)
    end
    original,fine,elastic = measure(terms.original),measure(terms.fine),measure(terms.elastic)
    original_rings,fine_rings = measure(terms.original_rings),measure(terms.fine_rings)
    units = (;step="E₀",upper="E₀",min_energy="E₀",energy="эВ",flux="А/см²",power="Вт/см²",
        net="приток − отток",net_to_a="b_to_a − a_to_b",
        positive_power="нагрев электронов",relative="net/activity при resolved, иначе 0",
        threshold="max(64eps·max(gain,loss), trace_error, sum_error, |collision|, |gain_error|, |loss_error|, |sum(net)|) в А/см²",
        resolved="activity > threshold",sign_resolved="abs(net) > threshold")
    return (;model=String(q.model.id),offgrid.factor,line.shift,op.step,
        parent_step=offgrid.step,q.units.energy_scale_eV,
        cutoff_eV=setup.fine.a.cap*q.units.energy_scale_eV,g.groups,g.period,
        labels=copy(g.labels),units,original,fine,elastic,original_rings,fine_rings,
        terms.original_support,terms.fine_support,plan.extra_bytes)
end
