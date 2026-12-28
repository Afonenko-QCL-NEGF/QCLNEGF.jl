export linked_modular_resolved_control

# В каждой цепи проверяем все классы с их физическими торцами. При
# смене шага энергии число физических периодов и обе стенки остаются.
function _modular_resolved_axis(q)
    (;op,line,storage,units) = q
    (;nz,ne,nk) = op
    (;grids,profiles) = q.el
    plan = _modular_storage(nz,ne,nk,q.pad,length(op.channels),storage.history)
    extra = hasproperty(q,:offgrid) ? q.offgrid.extra_bytes : 0
    line.backend===:band && q.dispersion===:causal && iszero(line.margin) &&
        line.N==line.M==length(op.en)==ne && line.nz==nz && line.nk==nk &&
        -ne<line.shift<ne && line.d==(iszero(line.shift) ? ne : abs(line.shift)) &&
        line.h>=1 && q.pad==big(line.h)*abs(line.shift) &&
        0<line.step==op.step<Inf && line.voltage==line.shift*op.step && isfinite(line.voltage) &&
        line.counts==unique([fld(ne,line.d),cld(ne,line.d)]) &&
        length(line.counts)==length(line.spaces) &&
        0<storage.matrix==plan.matrix && extra>=0 && q.workers>0 &&
        plan.bytes+storage.kernel_bytes+line.required_bytes+extra<=storage.required_bytes<=q.max_bytes ||
        throw(ArgumentError("неверная линия, торцы или память опоры LA"))
    op.en==grids.ε==line.z && op.x==grids.x && op.widths==grids.wˣ &&
        length(op.x)==length(op.widths)==length(profiles.Nᴰ)==nz &&
        op.wk==grids.wᵏ && op.radii==grids.κ && length(op.wk)==length(op.radii)==nk &&
        length(grids.trusted_energy)==length(grids.wᴱ)==ne && all(w->0<w<Inf,op.widths) &&
        0<op.kT<Inf && all(x->0<x<Inf,units) &&
        isapprox(dot(op.widths,profiles.Nᴰ),units.target_dimless;rtol=128eps(Float64)*nz) ||
        throw(ArgumentError("нарушены оси, температура или мера опоры LA"))
    faces = [0.;cumsum(op.widths)]
    geom = first(line.spaces).geometry
    geom.faces==faces && geom.widths==op.widths && length(geom.x)==nz &&
        size(geom.diagonal)==(nz,nk) && geom.base==q.radial.base &&
        all(i->abs(op.x[i]-faces[i]-op.widths[i]/2)<=64eps(Float64)*last(faces),1:nz) &&
        all(i->abs(geom.x[i]-geom.x[1]-(op.x[i]-op.x[1])/last(faces))<=64eps(Float64),1:nz) &&
        all(a->a.geometry==geom && hasproperty(a,:metric) && iszero(a.plan.modes),line.spaces) ||
        throw(ArgumentError("изменены грани или представление БДД"))
    _bdd_radial_geometry((;q.radial,geom.diagonal),op.radii,op.wk)
    _modular_field_strips(line)
    return nothing
end

function _modular_resolved_control_axes(base,inherited,q)
    !hasproperty(base,:offgrid) && !hasproperty(base,:la_sampling) &&
        hasproperty(inherited,:offgrid) && !hasproperty(inherited,:la_sampling) &&
        hasproperty(q,:la_sampling) && q.la_sampling===:resolved &&
        _modular_la_profile(q.model) && base.model==inherited.model==q.model ||
        throw(ArgumentError("нужны исходная, унаследованная и уточнённая задачи БДД M5…M8 или S"))
    # Для вычисления двух опор по одному G всё, кроме ядра акустики
    # и вытекающего из него графа переходов, должно быть тем же самым.
    all(k->hasproperty(q,k) && q[k]===inherited[k],
        (:line,:el,:units,:storage,:radial,:workers,:pad,:dispersion,:offgrid)) ||
        throw(ArgumentError("смена меры LA затронула электронную задачу"))
    _modular_resolved_validate(inherited,q)
    hasproperty(q,:la_pairs) && get(q.la_plan,:pair_version,nothing)===1 ||
        throw(ArgumentError("для контроля обеих мер на фактическом входе нужен план пар версии 1"))
    d = inherited.offgrid
    s = d.factor
    a,b = base.op,inherited.op
    s in (3,5) && d.ne==a.ne && d.matrix==base.storage.matrix &&
        d.step==a.step && d.pad==base.pad && d.shift==base.line.shift &&
        d.classes==base.line.d && inherited.line.d==s*d.classes &&
        inherited.pad==s*base.pad && inherited.line.shift==s*base.line.shift &&
        inherited.line.h==base.line.h && inherited.line.spaces===base.line.spaces &&
        isapprox(inherited.line.voltage,base.line.voltage;rtol=8eps(Float64)) &&
        base.el.profiles===inherited.el.profiles && base.el.scales===inherited.el.scales &&
        base.el.grids.qᶻ==inherited.el.grids.qᶻ && base.el.grids.wᑫᶻ==inherited.el.grids.wᑫᶻ &&
        base.el.grids.φ==inherited.el.grids.φ &&
        base.radial===inherited.radial && base.units==inherited.units &&
        a.x==b.x && a.widths==b.widths && a.radii==b.radii && a.wk==b.wk &&
        a.kT==b.kT && a.step/s==b.step && a.stride*s==b.stride &&
        a.channels==b.channels && a.la_opened_pairs==b.la_opened_pairs &&
        length(a.terms)==length(b.terms) ||
        throw(ArgumentError("не совпали родительские оси, полевое падение или параметры переноса"))
    _modular_resolved_axis(base)
    _modular_resolved_axis(inherited)
    _modular_phase_transfers(base,1)
    _modular_offgrid_check(a.en,a.step,s,b.en)
    all(==(b.step),inherited.el.grids.wᴱ) &&
        all(e->inherited.el.grids.trusted_energy[e]==base.el.grids.trusted_energy[cld(e,s)],1:b.ne) &&
        all(z->z[1].shifts==s .* z[2].shifts && z[1].covariance===z[2].covariance &&
            z[1].emission===z[2].emission && z[1].absorption===z[2].absorption &&
            z[1].rings===z[2].rings,zip(b.terms,a.terms)) ||
        throw(ArgumentError("в подцентры перенесены другие веса, ядра или партнёры"))
    return s
end

# У результата нет ссылки на ядро. Размеров и check_pairs недостаточно:
# на том же входе первый G у двух операторов совпадает. Сверяем источники
# из сохранённых L,P по диагональным ядрам, без нового обращения.
function _modular_resolved_control_result(q,r)
    r isa NamedTuple && all(k->hasproperty(r,k),
        (:used,:fresh,:data,:profile,:moments,:metrics,:channels,:window,:gauss)) &&
        !hasproperty(r,:cells) && !hasproperty(r,:radial) && !isnothing(r.window) &&
        keys(r.channels)==q.op.channels && all(c->!isnothing(c.pairs),r.channels) ||
        throw(ArgumentError("нужен полный шаг по подцентрам с проверкой пар"))
    (;op) = q
    (;nz,ne,nk) = op
    for x in (r.used,r.fresh)
        _modular_validate_state(q,x)
        Base.require_one_based_indexing(x.n,x.p,x.U)
    end
    r.used.mu==r.fresh.mu && all(isfinite,r.metrics) &&
        hasproperty(r.metrics,:kms)==iszero(q.line.shift) ||
        throw(ArgumentError("изменились μ или режим прямого шага"))
    data = r.data
    all(A->A isa AbstractArray{ComplexF64,4} && size(A)==(nz,nz,ne,nk),(data.G,data.L,data.P)) &&
        size(data.face_current)==(nz+1,ne,nk) && size(data.residual)==(ne,nk) &&
        all(A->!isnothing(A) && size(A)==(nz,ne,nk),(data.collision,data.excluded,data.continuity)) ||
        throw(DimensionMismatch("ожидались полные физические матрицы, токи и локальный баланс"))
    Base.require_one_based_indexing(data.G,data.L,data.P,data.face_current)
    all(A->all(isfinite,A),data) || throw(ArgumentError("неконечный отклик"))
    _modular_s_sources(q,r.fresh;replay=true)
    saved = _modular_compact(q,r.fresh)
    actual,channels = _modular_thermal_phase_sources(q,data.L,data.P;balances=true)
    _modular_phase_ratios(actual,saved,op.wk)
    for name in keys(channels)
        a,b = channels[name],r.channels[name]
        current = max(a.gain,a.loss)
        energy = current*(maximum(abs,op.en)+abs(q.line.voltage)/2)*q.units.energy_scale_eV
        for key in (:collision,:gain,:loss,:collision_L1,:power,:power_L1)
            watts = key in (:power,:power_L1)
            _modular_phase_match(a[key],b[key],watts ? 1.e-9 : 1.e-6,watts ? energy : current)
        end
        for key in keys(a.pairs)
            watts = key in (:power,:absorption_power,:emission_power,:power_error)
            _modular_phase_match(a.pairs[key],b.pairs[key],watts ? 1.e-9 : 1.e-6,watts ? energy : current)
        end
    end
    profile = _modular_charge(q,data.L)
    U,gauss = _field_poisson(q.el,r.used.U,q.units.target_dimless,profile)
    profile==r.profile && sum(profile)==r.metrics.I && U==r.fresh.U && gauss==r.gauss ||
        throw(ArgumentError("не совпали заряд, потенциал или остаток Пуассона"))
    moments = _modular_moments(q,data,r.used,r.fresh)
    moments==r.moments && all(k->r.metrics[k]==moments.balance[k],keys(moments.balance)) ||
        throw(ArgumentError("изменены токи или мощность последнего шага"))
    linear = _modular_linear_check(q,r.used,r.fresh,data)
    all(k->linear[k]==r.metrics[k],keys(linear)) && _modular_window(q,data)==r.window ||
        throw(ArgumentError("изменены спектр или кинетики последнего шага"))
    return nothing
end

# Замена только акустического ядра на одном и том же входе. У обеих
# сборок общие G,L,P, но своя свежая пара, её невязки и мощность.
function _modular_resolved_shared(a,b)
    common = (:I,:rP,:mean,:dU,:jump,:dyson,:current_mean,:window,:continuity_max,:projected_loss)
    a.used===b.used && a.data===b.data && a.profile==b.profile &&
        a.fresh.U==b.fresh.U && a.fresh.mu==b.fresh.mu && a.gauss==b.gauss &&
        a.moments.current==b.moments.current && a.window==b.window &&
        all(k->a.metrics[k]==get(b.metrics,k,nothing),common) &&
        all(c->c===:acoustic || a.channels[c]==b.channels[c],keys(a.channels)) ||
        throw(ArgumentError("замена меры LA изменила общие наблюдаемые или сопутствующие каналы"))
    return nothing
end

"""
    linked_modular_resolved_control(base,inherited,q,result;check_pairs=true)

Сопоставить на БДД M5…M8 и S две меры LA и два входа на подузлах. `base` —
задача на исходных центрах, `inherited` — `linked_modular_offgrid(base,s)`,
`q` — результат `linked_modular_resolved_la(inherited,p;la_options)`.
`result` должен быть полным шагом этой последней задачи.

`integral` сравнивает `centres` с переносом `transfer` на подузлы.
В нуле переносится ширина с разделением на каждой энергии, в поле обе
инжекции из центра. На перенесённом входе Y замена LA измерена в
`exchange` (от `transfer` до `rebuilt`), на фактическом входе X в
`exchange_actual` (от `retained` до `result`). Внутри каждой из этих
пар общие `used` и `data` доступны только для чтения.

Переход от Y к X при уточнённой LA даёт `sources` (от `rebuilt` до
`result`), при унаследованной LA даёт `sources_inherited` (от `transfer`
до `retained`). Для обоих переходов дисперсия меняется одинаково.

Изменение числа имеет знак конца перехода минус начало. Расстояния
и модули изменений, включая `power`, по путям не складывают. Отклонение профиля
берётся по модулю до сложения по кольцам и энергиям, в долях N₀, ток и
мощность — в А/см² и Вт/см², потенциал — в E₀. Влияние новых инжекций
на следующий отклик требует отдельного свободного шага.
"""
function linked_modular_resolved_control(base,inherited,q,result;check_pairs::Bool=true)
    check_pairs || throw(ArgumentError("уточнённая LA требует проверки встречных пар"))
    s = _modular_resolved_control_axes(base,inherited,q)
    _modular_resolved_control_result(q,result)
    x,y = _modular_offgrid_pair(q,result.used)
    centres = linked_modular_step(base,x;check_pairs)
    transfer = linked_modular_step(inherited,y;check_pairs)
    rebuilt = _modular_complete_step(q,y,transfer.data;check_pairs)
    retained = _modular_complete_step(inherited,result.used,result.data;check_pairs)
    _modular_resolved_shared(transfer,rebuilt)
    _modular_resolved_shared(retained,result)
    integral = _modular_offgrid_gap(q,centres,transfer,s)
    exchange = _modular_offgrid_gap(q,transfer,rebuilt,1)
    sources = _modular_offgrid_gap(q,rebuilt,result,1)
    exchange_actual = _modular_offgrid_gap(q,retained,result,1)
    sources_inherited = _modular_offgrid_gap(inherited,transfer,retained,1)
    dispersion = _field_norm_ratio(_modular_offgrid_dispersion(q,y),
        _modular_offgrid_dispersion(q,result.used),q.op.wk)
    all(g->all(isfinite,g),(integral,exchange,sources,exchange_actual,sources_inherited)) &&
        isfinite(dispersion) ||
        error("неконечная ошибка интеграла, обмена или переноса")
    info = (;integral,exchange,sources,dispersion,exchange_actual,sources_inherited)
    return (;centres,transfer,rebuilt,retained,info)
end
