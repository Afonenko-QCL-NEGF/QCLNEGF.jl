export linked_modular_resolved_la_plan, linked_modular_resolved_la

# Один дополнительный полный шаг. Для LA считаем обе меры, исходные
# пары колец до группировки, снимки сгруппированных ядер и таблицы нулей.
# Квадратуры строятся последовательно. В _modular_la_group_setup у обоих
# правил одна группа, так что одновременно нужны один блок z² и Y[z,256].
function _modular_resolved_cost(axis,old,storage,coarse_shifts,fine_shifts,max_bytes)
    (;nz,ne,nk,step) = axis
    (;matrix,required_bytes) = storage
    s = old.factor
    s isa Int && s in (3,5) && nz>0 && nk>=2 && 2<=old.ne && ne==s*big(old.ne) &&
        0<step==old.step/s<Inf && 0<coarse_shifts<old.ne && coarse_shifts<=fine_shifts<ne &&
        0<matrix==16big(nz)^2*ne*nk==s*big(old.matrix) && required_bytes>=matrix ||
        throw(ArgumentError("не согласованы шаги, число оболочек LA или размер подцентров"))
    z = big(nz)
    pairs = _modular_pairs(big(nk))
    f = big(fine_shifts)+1
    kernels = 8z*(z+256+8*f*(pairs+1))
    tables = (8192+512pairs)*f+128big(ne)+2^21
    extra = 12big(matrix)+kernels+tables
    # Дополнительная опись ядер. Кроме LA у M8 до трёх пар групп LO
    # и по одной диагонали примесей, IFR и сплава. Запись шага отдельно.
    disk = 8z*(f+6)+4096*f+2^20
    total = big(required_bytes)+extra
    total<=min(max_bytes,typemax(Int)) && disk<=typemax(Int) ||
        throw(ArgumentError("для уточнённой LA и дополнительного шага нужно $total байт при лимите $max_bytes"))
    return (;coarse_shifts,fine_shifts,step,extra_bytes=Int(extra),disk_bytes=Int(disk))
end

function _modular_resolved_estimate(axis,old,storage,model,p,scales,options,workers,max_bytes)
    order,nangle,limit = get(options,:order,16),get(options,:nangle,32),get(options,:phase_limit,8.)
    model.id in (:M5,:M8) && model==linked_modular_model(model.id) &&
        iszero(p.F_bias) && p.Tᴸ==p.Tᴸᴼ && workers>0 &&
        all(k->k in (:cutoff,:vertex,:order,:nangle,:phase_limit,:workers),keys(options)) &&
        get(options,:vertex,:cell)===:cell && order isa Int && 2<=order<=128 &&
        nangle isa Int && nangle>0 && limit isa Real && 0<limit<Inf ||
        throw(ArgumentError("нужны M5 или M8, общая температура и клеточная LA с исходной квадратурой"))
    cutoff = get(options,:cutoff,19u"meV")
    coarse = _la_parameters(p,scales,old.step,cutoff)
    fine = _la_parameters(p,scales,axis.step,cutoff)
    return _modular_resolved_cost(axis,old,storage,coarse.shifts,fine.shifts,max_bytes)
end

"""
    linked_modular_resolved_la_plan(plan,model,p,scales,grids;la_options,workers=1,max_bytes)

План поверх `linked_modular_offgrid_plan`. Сетки `grids` относятся к исходным
центрам. `coarse_shifts` и `fine_shifts` считают положительные сдвиги до
округлённой вверх отсечки без нулевой оболочки. `step` дан в E₀.
`extra_bytes` прибавляется к `plan.required_bytes`, `disk_bytes` оценивает
дополнительные ядра и их опись. Запись контрольного шага учитывается отдельно.
"""
function linked_modular_resolved_la_plan(plan,model,p,scales,grids;
        la_options::NamedTuple,workers::Int=1,max_bytes::Int)
    hasproperty(plan,:offgrid) && !hasproperty(plan,:la_sampling) ||
        throw(ArgumentError("нужен исходный план подцентров"))
    old = plan.offgrid
    (;nz,nk,step,shift,periods) = plan
    h,_ = _thermal_spacing(grids.ε,N.scaled_value(p.ħωᴸᴼ,scales,:energy))
    old.ne==length(grids.ε) && nz==length(grids.x) && nk==length(grids.κ)==length(grids.wᵏ) &&
        h==old.step && -old.ne<old.shift<old.ne && shift==big(old.shift)*old.factor &&
        plan.voltage==shift*step && plan.modes==0 && isodd(periods) && periods>=3 &&
        plan.pad==big(old.pad)*old.factor==abs(big(shift))*(periods÷2) &&
        plan.classes==big(old.classes)*old.factor==(iszero(shift) ? plan.ne : abs(shift)) ||
        throw(ArgumentError("план подцентров не совпал с исходной сеткой или полем БДД"))
    _check_linked_period(p,scales,grids,nz)
    return _modular_resolved_estimate(plan,old,plan,model,p,scales,la_options,workers,max_bytes)
end

# Отдельный снимок обеих сгруппированных LA для повторной проверки без
# второй сборки. Группы и все оси проверяются независимо по профилю.
function _modular_resolved_snapshot(op)
    t = only(t for t in op.terms if t.channel===:acoustic)
    return (;t.shifts,t.emission,t.absorption,t.covariance,op.la_opened_pairs)
end

function _modular_resolved_validate(inherited,q)
    !hasproperty(inherited,:la_sampling) && hasproperty(inherited,:offgrid) &&
        get(q,:la_sampling,nothing)===:resolved && hasproperty(q,:la_audit) &&
        hasproperty(q,:la_plan) && q.offgrid==inherited.offgrid && q.model==inherited.model &&
        q.storage==inherited.storage && q.max_bytes==inherited.max_bytes ||
        throw(ArgumentError("нужна пара унаследованной и уточнённой задач одного плана"))
    a,b = inherited.op,q.op
    s = q.offgrid.factor
    c,f = length(a.la_opened_pairs)-1,length(b.la_opened_pairs)-1
    q.la_plan==_modular_resolved_cost(b,q.offgrid,q.storage,c,f,q.max_bytes) ||
        throw(ArgumentError("изменён план уточнённой LA"))
    for name in fieldnames(LinkedModularKernels)
        name in (:terms,:shifts,:la_opened_pairs) && continue
        getfield(a,name)==getfield(b,name) ||
            throw(ArgumentError("при смене LA изменилось поле $name"))
    end
    # Унаследованная LA сохраняет фазу, уточнённая допускает все целые
    # сдвиги. В обоих случаях граф строится по ненулевым ковариациям.
    _modular_phase_transfers(inherited,s)
    _modular_phase_transfers(q,1)
    for (x,y) in zip(a.terms,b.terms)
        if x.channel===:acoustic
            _modular_phase_coarse_term(b,y,1)
        else
            x.shifts==y.shifts && x.emission==y.emission && x.absorption==y.absorption &&
                x.covariance==y.covariance ||
                throw(ArgumentError("при смене LA изменился канал $(x.channel)"))
        end
    end
    isequal(q.la_audit.original,_modular_resolved_snapshot(a)) &&
        isequal(q.la_audit.fine,_modular_resolved_snapshot(b)) ||
        throw(ArgumentError("изменены коэффициенты LA или счётчики открытых пар"))
    return nothing
end

"""
    linked_modular_resolved_la(q,p;la_options)

Собрать неупругую LA на шаге электрона `h/s` для M5 и M8 при `s=3` или `5`.
Входная `q` получена через `linked_modular_offgrid` с передачами LA на `s*m`
ячеек. До замены проверяются исходная мера, физические грани, веса Бозе
и кинематические нули раздельных колец. На новой сетке пересчитываются
ковариации, тепловые веса и граф связности. Энергии в единицах E₀.

Функция возвращает новую задачу с `la_sampling=:resolved` и отдельным
`la_plan`. Ядра остальных каналов и электронная линия общие для чтения.
Для дальнейшего шага используются только инжекции из переданного состояния
и новый оператор. Снимки `la_audit` служат для сверки контрольных шагов.
"""
function linked_modular_resolved_la(q,p;la_options::NamedTuple)
    hasproperty(q,:offgrid) && !hasproperty(q,:la_sampling) &&
        q.line.backend===:band && q.dispersion===:causal ||
        throw(ArgumentError("нужны унаследованные подцентры с полосной БДД и причинным дополнением"))
    a = q.op
    s = q.offgrid.factor
    la_plan = _modular_resolved_estimate(a,q.offgrid,q.storage,q.model,p,q.el.scales,
        la_options,q.workers,q.max_bytes)
    _modular_offgrid_check(view(a.en,s÷2+1:s:a.ne),q.offgrid.step,s,a.en)
    _modular_phase_transfers(q,s)
    for t in a.terms
        _modular_phase_coarse_term(a,t,s)
    end
    # Та же сборка, что в измерителе обмена на фиксированных L,P.
    # Он сверяет исходную LA побитово по значениям и проверяет обе
    # маски до усреднения, включая нули дискретной угловой квадратуры.
    setup = _modular_la_group_setup(q,p,la_options,q.workers)
    trial = _modular_la_group_terms(q,setup)
    for raw in (trial.original_rings,trial.fine_rings)
        all(v->0<=v<Inf,raw.covariance) ||
            throw(ArgumentError("отрицательная или неконечная ковариация раздельных колец LA"))
    end
    opened = [r.opened_count for r in trial.fine_support.rows]
    terms = [t.channel===:acoustic ? trial.fine : t for t in a.terms]
    shifts = sort!(unique([t.shifts[r] for t in terms for r in eachindex(t.shifts)
        if !iszero(view(t.covariance,:,:,r,:))]))
    op = LinkedModularKernels(a.nz,a.ne,a.nk,a.x,a.widths,a.radii,a.en,a.wk,a.kT,a.step,
        a.stride,a.channels,shifts,a.la,a.covariance,a.lo_groups,a.other_groups,opened,terms)
    active = isempty(shifts) ? [0] : shifts
    groups = _field_energy_groups(a.ne,q.line.shift,active,trues(length(active)))
    la_audit = deepcopy((;original=_modular_resolved_snapshot(a),fine=_modular_resolved_snapshot(op)))
    out = (;q...,op,groups,la_sampling=:resolved,la_plan,la_audit)
    _modular_resolved_validate(q,out)
    return out
end
