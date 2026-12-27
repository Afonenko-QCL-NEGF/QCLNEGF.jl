export linked_modular_resolved_la_plan, linked_modular_resolved_la

# Два дополнительных полных шага. Для LA считаем обе меры, исходные
# пары колец до группировки, снимки ядер и таблицы нулей.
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
    # В каждой мере есть ещё нулевая оболочка. Помимо рабочего пика
    # сборки резервируем сами пары, их независимую копию и описи масок.
    shells = big(coarse_shifts)+1+f
    raw = 8z*pairs*shells
    meta = (4096+512pairs)*shells+2^20
    extra = 24big(matrix)+kernels+tables+2*(raw+meta)
    # Дополнительная опись ядер. Кроме LA у M8 до трёх пар групп LO
    # и по одной диагонали примесей, IFR и сплава. Записи шагов отдельно.
    disk = 8z*(f+6)+4096*f+2^20+raw+meta
    total = big(required_bytes)+extra
    total<=min(max_bytes,typemax(Int)) && disk<=typemax(Int) ||
        throw(ArgumentError("для уточнённой LA и двух контрольных шагов нужно $total байт при лимите $max_bytes"))
    return (;coarse_shifts,fine_shifts,step,extra_bytes=Int(extra),disk_bytes=Int(disk),pair_version=1)
end

function _modular_resolved_estimate(axis,old,storage,model,p,scales,options,workers,max_bytes)
    order,nangle,limit = get(options,:order,16),get(options,:nangle,32),get(options,:phase_limit,8.)
    _modular_la_profile(model) && iszero(p.F_bias) && p.Tᴸ==p.Tᴸᴼ && workers>0 &&
        all(k->k in (:cutoff,:vertex,:order,:nangle,:phase_limit,:workers),keys(options)) &&
        get(options,:vertex,:cell)===:cell && order isa Int && 2<=order<=128 &&
        nangle isa Int && nangle>0 && limit isa Real && 0<limit<Inf ||
        throw(ArgumentError("нужны БДД M5…M8 или S, общая температура и клеточная LA с исходной квадратурой"))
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
При `pair_version=1` сохраняются также обе меры до группировки и их маски.
`extra_bytes` прибавляется к `plan.required_bytes`, `disk_bytes` оценивает
дополнительные ядра и их опись. Запись двух контрольных шагов учитывается отдельно.
"""
function linked_modular_resolved_la_plan(plan,model,p,scales,grids;
        la_options::NamedTuple,workers::Int=1,max_bytes::Int)
    hasproperty(plan,:offgrid) && !hasproperty(plan,:la_sampling) && _modular_la_profile(model) ||
        throw(ArgumentError("нужен исходный план подцентров БДД M5…M8 или S"))
    old = plan.offgrid
    (;nz,nk,step,shift,periods) = plan
    phonon = model.lo===:off ? nothing : N.scaled_value(p.ħωᴸᴼ,scales,:energy)
    h,_ = _modular_spacing(grids.ε,phonon)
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

# Проверяем каждую исходную пару. Изменения двух ковариаций могут
# компенсировать друг друга в среднем, поэтому сверяем и независимый снимок.
function _modular_resolved_pairs(op,raw,support,saved,axis,nangle)
    rings = _ModularRings(op.wk,op.nk)
    grouped = only(t for t in op.terms if t.channel===:acoustic)
    raw isa _ModularTerm && raw.channel===:acoustic && isnothing(raw.probes) &&
        raw.rings.blocks==rings.blocks && raw.rings.group==rings.group &&
        raw.rings.relative==rings.relative &&
        size(raw.covariance)==(op.nz,1,length(grouped.shifts),_modular_pairs(op.nk)) &&
        all(v->0<=v<Inf,raw.covariance) && isequal(saved,raw.covariance) ||
        throw(ArgumentError("изменены исходные пары колец или ковариации LA"))
    # Та же сумма по обоим порядкам радиусов, что и у измерителя LA.
    mask = _modular_la_group_mask(op,grouped,raw,op.la_opened_pairs,axis)
    isequal(mask,support) || throw(ArgumentError("изменены маски или веса пар LA"))
    _modular_la_replay_angles(op,mask,raw.covariance,axis,nangle)
    return nothing
end

function _modular_resolved_validate(inherited,q)
    !hasproperty(inherited,:la_sampling) && hasproperty(inherited,:offgrid) &&
        get(q,:la_sampling,nothing)===:resolved && hasproperty(q,:la_audit) &&
        hasproperty(q,:la_pairs) && q.la_pairs isa NamedTuple &&
        keys(q.la_pairs)==(:original_rings,:fine_rings,:original_support,:fine_support,:hv) &&
        hasproperty(q,:la_plan) && q.offgrid==inherited.offgrid &&
        _modular_la_profile(q.model) && q.model==inherited.model &&
        q.storage==inherited.storage && q.max_bytes==inherited.max_bytes ||
        throw(ArgumentError("нужна пара унаследованной и уточнённой задач одного плана"))
    a,b = inherited.op,q.op
    s = q.offgrid.factor
    c,f = length(a.la_opened_pairs)-1,length(b.la_opened_pairs)-1
    hasproperty(q.la_plan,:pair_version) && q.la_plan.pair_version===1 &&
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
    witness,audit = q.la_pairs,q.la_audit
    (;hv,cap,nangle) = audit
    witness.hv===hv && 0<hv<Inf && 0<cap<Inf && nangle>0 ||
        throw(ArgumentError("изменены скорость звука, отсечка или угловая мера LA"))
    _modular_resolved_pairs(a,witness.original_rings,witness.original_support,
        audit.original_rings,(;hv,cap,step=q.offgrid.step),nangle)
    _modular_resolved_pairs(b,witness.fine_rings,witness.fine_support,
        audit.fine_rings,(;hv,cap,step=b.step),nangle)
    return nothing
end

"""
    linked_modular_resolved_la(q,p;la_options)

Собрать неупругую LA на шаге электрона `h/s` для БДД M5…M8 и S при `s=3` или `5`.
Входная `q` получена через `linked_modular_offgrid` с передачами LA на `s*m`
ячеек. До замены проверяются исходная мера, физические грани, веса Бозе
и кинематические нули раздельных колец. На новой сетке пересчитываются
ковариации, тепловые веса и граф связности. Энергии в единицах E₀.

Функция возвращает новую задачу с `la_sampling=:resolved` и отдельным
`la_plan`. Ядра остальных каналов и электронная линия общие для чтения.
Для дальнейшего шага используются только инжекции из переданного состояния
и новый оператор. В `la_pairs` сохранены исходные диагонали по парам
колец `original_rings` и `fine_rings`, их маски `original_support` и
`fine_support` и общий `hv = ħ v_s/(L₀ E₀)`. При умножении на разность
радиусов в единицах 1/L₀ получается минимальная энергия в E₀.
Сдвиги обеих мер заданы в шагах электрона. Номера оболочек `native_shift`
относятся к собственной мере. Снимки `la_audit` служат для повторной сверки.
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
    # Та же сборка, что в измерителе обмена на фиксированных L,P.
    # Он сверяет исходную LA побитово по значениям и проверяет обе
    # маски до усреднения, включая нули дискретной угловой квадратуры.
    setup = _modular_la_group_setup(q,p,la_options,q.workers)
    for t in a.terms
        _modular_phase_coarse_term(a,t,s)
    end
    (;hv,cap,scale) = setup.fine.a
    coarse = setup.coarse.a
    hv==coarse.hv && cap==coarse.cap && scale==coarse.scale ||
        throw(ArgumentError("при смене шага изменилась физическая мера LA"))
    trial = _modular_la_group_terms(q,setup)
    la_pairs = (;trial.original_rings,trial.fine_rings,trial.original_support,trial.fine_support,hv)
    opened = [r.opened_count for r in trial.fine_support.rows]
    terms = [t.channel===:acoustic ? trial.fine : t for t in a.terms]
    shifts = sort!(unique([t.shifts[r] for t in terms for r in eachindex(t.shifts)
        if !iszero(view(t.covariance,:,:,r,:))]))
    op = LinkedModularKernels(a.nz,a.ne,a.nk,a.x,a.widths,a.radii,a.en,a.wk,a.kT,a.step,
        a.stride,a.channels,shifts,a.la,a.covariance,a.lo_groups,a.other_groups,opened,terms)
    active = isempty(shifts) ? [0] : shifts
    groups = _field_energy_groups(a.ne,q.line.shift,active,trues(length(active)))
    la_audit = deepcopy((;original=_modular_resolved_snapshot(a),fine=_modular_resolved_snapshot(op),
        original_rings=trial.original_rings.covariance,fine_rings=trial.fine_rings.covariance,
        hv,cap,nangle=get(la_options,:nangle,32)))
    out = (;q...,op,groups,la_sampling=:resolved,la_plan,la_audit,la_pairs)
    _modular_resolved_validate(q,out)
    return out
end
