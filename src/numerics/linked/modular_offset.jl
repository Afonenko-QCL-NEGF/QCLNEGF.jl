export linked_modular_offset

# Два положения считаем последовательно. Кроме обычного шага в памяти
# остаются исходный результат, отдельно перенесённый ответ n,p и малые
# массивы измерений. Активные ядра и рамы при сдвиге не копируются.
function _modular_offset_budget(q,r)
    (;op,line,storage) = q
    (;nz,ne,nk) = op
    line.N==line.M==ne && line.margin==0 && line.z==op.en &&
        line.step==op.step && line.voltage==line.shift*op.step ||
        throw(ArgumentError("не совпадают сетки источников и электронной цепи"))
    r isa NamedTuple && all(s->hasproperty(r,s),(:used,:fresh,:profile,:moments,:metrics,:data)) ||
        throw(ArgumentError("нужен результат одного linked_modular_step"))
    _modular_validate_state(q,r.used)
    _modular_validate_state(q,r.fresh)
    iszero(line.shift)==hasproperty(r.metrics,:kms) && r.used.mu==r.fresh.mu ||
        throw(ArgumentError("смешаны тепловой и полевой шаги или изменён химический потенциал"))
    length(r.profile)==nz && length(r.moments.current)==nz+1 &&
        size(r.data.L)==(nz,nz,ne,nk) && size(r.data.face_current)==(nz+1,ne,nk) ||
        throw(DimensionMismatch("оси исходного шага не совпадают с задачей"))
    extra = big(Base.summarysize(r)) + 2big(storage.matrix) + 8*(6big(ne)+80big(nz+1)+64)
    required = big(storage.required_bytes)+extra
    required<=q.max_bytes ||
        throw(ArgumentError("для смещённого шага нужно $required байт при бюджете $(q.max_bytes)"))
    for A in (r.used.n,r.used.p,r.fresh.n,r.fresh.p)
        _modular_occupation(op,A)
    end
    all(A->all(isfinite,A),(r.profile,r.moments.current,r.data.L,r.data.face_current)) ||
        throw(ArgumentError("неконечные наблюдаемые исходного шага"))
    return Int(required)
end

function _modular_offset_problem(q,offset)
    (;op,line) = q
    en = op.en .+ offset*op.step
    all(isfinite,en) && all(>(0),diff(en)) && all(i->en[i]!=op.en[i],eachindex(en)) ||
        throw(ArgumentError("сдвиг энергетической сетки не представим с заданной точностью"))
    # Передачи LO и LA, веса, классы сдвига, физические торцы и ветвь
    # дополнения дисперсии сохраняются. Меняется только абсолютная энергия.
    moved = LinkedModularKernels((s===:en ? en : getfield(op,s) for s in fieldnames(LinkedModularKernels))...)
    return (;q...,op=moved,line=(;line...,z=en))
end

@views function _modular_offset_state(q,x,offset)
    (;op) = q
    weight = abs(offset)
    side = offset>0 ? 1 : -1
    function transfer(A)
        result = Array{ComplexF64}(undef,size(A))
        for k in 1:op.nk,e in 1:op.ne
            result[:,:,e,k] .= (1-weight) .* A[:,:,e,k]
            j = e+side
            if 1<=j<=op.ne
                result[:,:,e,k] .+= weight .* A[:,:,j,k]
            end
        end
        return result
    end
    n,p = transfer(x.n),transfer(x.p)
    iszero(q.line.shift) && _modular_reoccupy!(op,n,p,x.mu)
    return (;n,p,x.U,x.mu)
end

function _modular_offset_errors(op,computed,carried,rows)
    part(X) = (;n=view(X.n,:,:,rows,:),p=view(X.p,:,:,rows,:))
    return _modular_pair_errors(op,part(computed),part(carried))
end

function _modular_offset_observation(op,profile,current)
    current_mean = dot(op.widths,current[1:end-1]+current[2:end])/(2sum(op.widths))
    return (;I=sum(profile),profile,current,current_mean)
end

function _modular_offset_cell(q,r,e,weight)
    (;op,units) = q
    # Та же мера, что в _modular_charge и _modular_moments, для одной
    # энергии. Срезы включают оба шва и все внутренние связи.
    axis = (;op.nz,op.nk,op.step,op.wk,ne=1)
    profile = _modular_charge((;op=axis,units),view(r.data.L,:,:,e:e,:))
    current = zeros(op.nz+1)
    @views for k in 1:op.nk
        a = units.spin*op.wk[k]*op.step*units.current_scale/(2π)
        current .+= a .* r.data.face_current[:,e,k]
    end
    return _modular_offset_observation(op,weight.*profile,weight.*current)
end

_modular_offset_difference(a,b) = (;dI=a.I-b.I,dprofile=a.profile-b.profile,
    dcurrent=a.current-b.current,dcurrent_mean=a.current_mean-b.current_mean)

function _modular_offset_side(q,r,original,offset)
    moved = _modular_offset_problem(q,offset)
    (;op) = moved
    used = _modular_offset_state(moved,r.used,offset)
    step = linked_modular_step(moved,used;audit=false)
    carried = _modular_offset_state(moved,r.fresh,offset)
    error = _modular_pair_errors(op,step.fresh,carried)
    shifted_residual = (;step.metrics.wn,step.metrics.wp,step.metrics.width)
    result = _modular_offset_observation(op,step.profile,step.moments.current)
    f = abs(offset)
    side = offset>0 ? 1 : -1
    e,lost,inside = side>0 ? (op.ne,1,1:op.ne-1) : (1,op.ne,2:op.ne)
    # Сумма линейно перенесённых старых наблюдаемых теряет ровно f
    # исходной ячейки с противоположной стороны. На новом краю
    # единственному ненулевому соседу принадлежит вес 1−f.
    removed = _modular_offset_cell(q,r,lost,f)
    edge_ref = _modular_offset_cell(q,r,e,1-f)
    edge_obs = _modular_offset_cell(moved,step,e,1.)
    inner_ref = _modular_offset_observation(op,original.profile-removed.profile-edge_ref.profile,
        original.current-removed.current-edge_ref.current)
    inner_obs = _modular_offset_observation(op,result.profile-edge_obs.profile,result.current-edge_obs.current)
    edge = (;index=e,missing_index=e+side,missing_weight=f,removed_index=lost,removed,
        _modular_offset_errors(op,step.fresh,carried,e:e)...,edge_obs...,
        _modular_offset_difference(edge_obs,edge_ref)...)
    interior = (;first_index=first(inside),last_index=last(inside),
        _modular_offset_errors(op,step.fresh,carried,inside)...,inner_obs...,
        _modular_offset_difference(inner_obs,inner_ref)...)
    kms = iszero(q.line.shift) ?
        (;checked=true,value=step.metrics.kms,original=r.metrics.kms) : (;checked=false)
    window = (;first=first(op.en),last=last(op.en),lower=first(op.en)-op.step/2,upper=last(op.en)+op.step/2)
    return (;offset,delta_energy=offset*op.step,window,error...,interior,edge,shifted_residual,
        result...,_modular_offset_difference(result,original)...,step.metrics.jump,kms,step.moments.balance)
end

"""
    linked_modular_offset(q,r; fraction=.25)

Проверить [`linked_modular_step`](@ref) между узлами при двух смещениях
на ±`fraction` шага, от нуля исключительно до половины включительно.
Передайте результат `r` той же задачи `q`. Поле, шаг, радиальная мера,
передачи LO и LA, торцы и потенциал входа сохраняются. Для каждого знака
обе пары исходного шага линейно переносятся с нулевым соседом за окном.
В нуле после переноса ширины заполнения восстанавливаются по KMS при
исходном μ. В поле компоненты n и p переносятся независимо. По перенесённому
входу заново вычисляются дисперсия, G, L, P, рассеяние и баланс.

В `original` поля `wn,wp,width` измеряют невязку исходного шага. В
`minus` и `plus` они сравнивают пересчитанную пару с перенесённой
прежней `fresh`. Поле `shifted_residual` сравнивает ту же новую пару
с перенесённой `used`. Для каждой области используется своя нормировка
с весами колец. Энергии в E₀, профиль и его сумма I нормированы на
целевой лист, токи через все грани даны в А/см².

Для всего окна `dI,dprofile,dcurrent,dcurrent_mean` отсчитываются
от исходных наблюдаемых. В `edge` и `interior` отсчёт ведётся от
линейного переноса исходных наблюдаемых на соответствующую часть окна.
Например, полное dI равно `interior.dI + edge.dI - edge.removed.I`.
Сдвигаются обе границы окна, включая область построения дисперсии.
Исключение одного узла с внешним соседом из `interior` сохраняет
косвенное влияние краёв через дисперсию, рассеяние и общие торцы.
Две пробные сетки дают диагностику чувствительности к положению узлов.
Для оценки сходимости квадратуры нужны отдельные уточнения.
"""
function linked_modular_offset(q,r;fraction=.25)
    fraction isa Real && isfinite(fraction) && 0<fraction<=.5 ||
        throw(ArgumentError("ожидалась доля шага в (0, 1/2]"))
    f = Float64(fraction)
    required_bytes = _modular_offset_budget(q,r)
    interpolation = iszero(q.line.shift) ? "linear_width_kms" : "linear_pair"
    discrepancy = _modular_pair_errors(q.op,r.used,r.fresh)
    values = _modular_offset_observation(q.op,copy(r.profile),copy(r.moments.current))
    original = (;discrepancy...,values...,r.metrics.jump,r.moments.balance)
    minus = _modular_offset_side(q,r,original,-f)
    plus = _modular_offset_side(q,r,original,f)
    return (;fraction=f,required_bytes,interpolation,original,minus,plus)
end
