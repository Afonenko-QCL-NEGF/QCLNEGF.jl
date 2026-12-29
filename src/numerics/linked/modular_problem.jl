export linked_modular_model, linked_modular_problem, linked_modular_seed

const _MODULAR_S_II_IDS = (:S3IIAngle,:S3IIArea,:S3IIPairs)
const _MODULAR_M_II_IDS = (:M6IIAngle,:M6IIArea,:M6IIPairs)
const _MODULAR_II_IDS = (_MODULAR_S_II_IDS...,_MODULAR_M_II_IDS...)
const _MODULAR_S_IDS = (:S0,:S1,:S2,:S3,:S4,:S5,_MODULAR_S_II_IDS...)
const _MODULAR_S_WANNIER = (:S0,:S1,:S2,:S3)
const _MODULAR_REPRESENTATIONS = (bdd_coordinates=0,wannier_5=5,wannier_8=8,
    wannier_11=11,wannier_14=14,wannier_17=17)
_modular_representation(rep) = rep isa Symbol && haskey(_MODULAR_REPRESENTATIONS,rep)

function _modular_s_model(name,representation)
    rep = isnothing(representation) ? :bdd_coordinates : representation
    rep===:bdd_coordinates || (name in _MODULAR_S_WANNIER && _modular_representation(rep)) ||
        throw(ArgumentError("недопустимое представление для $name"))
    return (;id=name,representation=rep,lo=name in (:S0,:S2) ? :off : :bulk_single_mode,
        la=:inelastic_paired,impurity=name in (:S2,:S3,:S4,:S5,_MODULAR_S_II_IDS...),alloy=name in (:S4,:S5),
        ifr=name===:S5,covariance=:D,groups=name===:S3IIPairs ? :impurity_rings : :one_per_channel)
end

# Имя и порядок входят в физический паспорт. Нельзя включить правило II
# у другого профиля или совместить угловую и площадную квадратуры.
function _modular_ii_rule(name,angle,pair)
    if name in (:S3IIAngle,:M6IIAngle)
        n = something(angle,64)
        isnothing(pair) && n isa Int && 2<=n<=128 ||
            throw(ArgumentError("для $name нужен только порядок угла 2:128"))
        return (;impurity_radial=:node,impurity_angular_order=n)
    elseif name in _MODULAR_II_IDS
        n = something(pair,24)
        isnothing(angle) && n isa Int && 16<=n<=128 ||
            throw(ArgumentError("для площади II нужен только порядок пар 16:128"))
        return (;impurity_radial=:cell_pair,impurity_pair_order=n)
    end
    isnothing(angle) && isnothing(pair) || throw(ArgumentError("профиль не задаёт уточнения примеси"))
    return (;)
end

_modular_ii_rule(m) = _modular_ii_rule(m.id,get(m,:impurity_angular_order,nothing),
    get(m,:impurity_pair_order,nothing))

# Резерв сборки правила II. Матрицы Гаусса, углы или узлы и веса
# последовательных панелей одной пары, включая удвоение буферов.
# В kernel_bytes Runner также резервирует диск. Для раскрытых пар
# закладываем вторую копию C при сохранении унаследованного оператора LA.
function _modular_ii_budget(model,nz,nk)
    model.id in _MODULAR_II_IDS || return 0
    angle = hasproperty(model,:impurity_angular_order)
    n = angle ? model.impurity_angular_order : model.impurity_pair_order
    copy = model.id in (:S3IIPairs,:M6IIPairs) ? nz*_modular_pairs(big(nk)) : 0
    return 8*(4n^2+(angle ? 64 : 1024)*n+4big(nk)+copy)
end

"""
    linked_modular_model(id; representation=nothing, impurity_angular_order=nothing,
        impurity_pair_order=nothing)

Профили одного метода E0, M1…M10, S0…S5. В упругом контроле E0 можно выбрать
`:wannier_5` (по умолчанию), `:wannier_8`, `:wannier_11`, `:wannier_14`,
`:wannier_17` или `:bdd_coordinates`. Вариант M1 добавляет
LO. Затем последовательно меняются базис, усреднение LO, тип LA, примеси,
сплав, IFR, пространственная ковариация и разрешение пар колец.

В S0…S5 неупругая LA, диагональная пространственная ковариация и одна
радиальная группа на канал. S0 содержит только LA, S1 добавляет LO,
S2 добавляет к S0 примеси, S3 включает оба механизма вместе с LA.
У S4 добавлен сплав, у S5 ещё и IFR. Донорный лист в Пуассоне неизменен.
По умолчанию в S используется БДД. У S0…S3 доступны те же представления,
что у E0. Число функций Ванье на период ограничено числом ячеек периода.

Варианты S3 и M6 на БДД меняют только примесь. `:S3IIAngle` и `:M6IIAngle`
задают Гаусса по φ=πu² на исходных радиусах (порядок 64), `:S3IIArea`
и `:M6IIArea` интегрируют по площадям пар колец (порядок 24) перед свёрткой
в одну группу. `:S3IIPairs` и `:M6IIPairs` оставляют все такие пары.
У LA одна группа. У LO одна группа в S3 и две в M6.
"""
function linked_modular_model(id;representation=nothing,impurity_angular_order=nothing,
        impurity_pair_order=nothing)
    ids = (:E0,:M1,:M2,:M3,:M4,:M5,:M6,:M7,:M8,:M9,:M10)
    id isa Union{String,Symbol} || throw(ArgumentError("неизвестный вариант переноса"))
    name = Symbol(id)
    ii = _modular_ii_rule(name,impurity_angular_order,impurity_pair_order)
    name in _MODULAR_S_IDS && return merge(_modular_s_model(name,representation),ii)
    if name in _MODULAR_M_II_IDS
        base = linked_modular_model(:M6;representation)
        groups = name===:M6IIPairs ? :two_lo_impurity_rings : base.groups
        return merge(base,(;id=name,groups),ii)
    end
    name in ids || throw(ArgumentError("неизвестный вариант переноса"))
    i = findfirst(==(name),ids)-1
    rep = i<2 ? :wannier_5 : i==2 ? :wannier_8 : :bdd_coordinates
    if !isnothing(representation)
        i==0 || throw(ArgumentError("для профилей M представление задано самим профилем"))
        _modular_representation(representation) || throw(ArgumentError("недопустимое представление для E0"))
        rep = representation
    end
    return (;id=name,representation=rep,lo=iszero(i) ? :off : :bulk_single_mode,
        la=i<5 ? :elastic_cutoff : :inelastic_paired,impurity=i>=6,alloy=i>=7,ifr=i>=8,
        covariance=i<9 ? :D : :full,groups=i<4 ? :one_per_channel :
            (i<10 ? :two_lo_one_elsewhere : :all_rings))
end

# Допуск координатных диагностик. У всех этих профилей исходная
# конфигурация БДД, а явные рамы Ванье не проходят сравнение целиком.
_modular_canonical(model,representation) = linked_modular_model(model.id;representation,
    impurity_angular_order=get(model,:impurity_angular_order,nothing),
    impurity_pair_order=get(model,:impurity_pair_order,nothing))

_modular_diagonal_profile(model) = hasproperty(model,:id) &&
    (model.id in (:M3,:M4,:M5,:M6,:M7,:M8,_MODULAR_M_II_IDS...) || model.id in _MODULAR_S_IDS) &&
    model==_modular_canonical(model,nothing)

function _modular_choice(model,nk)
    variable = model.id===:E0 || model.id in _MODULAR_S_IDS
    canonical = _modular_canonical(model,variable ? model.representation : nothing)
    isequal(canonical,model) || throw(ArgumentError("изменён именованный профиль"))
    modes = _MODULAR_REPRESENTATIONS[model.representation]
    two_lo = model.groups in (:two_lo_one_elsewhere,:two_lo_impurity_rings)
    lo_groups = model.groups===:all_rings ? nk : two_lo ? 2 : 1
    other_groups = model.groups===:all_rings ? nk : 1
    covariance = model.covariance===:D ? :diagonal : :full
    options = (;lo=model.lo!==:off,model.la,model.impurity,model.alloy,
        model.ifr,covariance,lo_groups,other_groups)
    model.groups in (:impurity_rings,:two_lo_impurity_rings) && (options=(;options...,impurity_groups=nk))
    return (;modes,options)
end

# Внутри каждой группы сумма по входному кольцу выполняется в одном
# порядке с теми же весами. Для M6II проверяем LO отдельно в двух группах.
# На стартовую пару ограничений здесь нет.
function _modular_group_injections(part,blocks)
    for X in (part.n,part.p), block in blocks
        ref = selectdim(X,4,first(block))
        all(k->isequal(ref,selectdim(X,4,k)),Iterators.drop(block,1)) ||
            throw(ArgumentError("инжекция зависит от выходного кольца внутри одной группы"))
    end
end

function _modular_s_sources(q,terms;replay=false)
    hasproperty(q,:model) && hasproperty(q.model,:id) &&
        (q.model.id in _MODULAR_S_IDS || q.model.id in _MODULAR_M_II_IDS) ||
        return nothing
    modes = _modular_choice(q.model,q.op.nk).modes
    all(space->space.plan.modes==modes,q.line.spaces) ||
        throw(ArgumentError("рама не совпадает с заявленным представлением"))
    (;nz,ne,nk) = q.op
    size(terms.n)==size(terms.p)==(nz,nz,ne,nk) ||
        throw(DimensionMismatch("ожидались полные свежие инжекции на всех кольцах"))
    s = hasproperty(q,:offgrid) && !hasproperty(q,:la_sampling) ? q.offgrid.factor : 1
    _modular_phase_transfers(q,s)
    # При контроле resolved LA сохранена только сумма. Сами вклады
    # в этом случае независимо пересчитываются по L,P в том же контроле.
    if q.model.groups===:impurity_rings || q.model.id in _MODULAR_M_II_IDS
        replay && return nothing
        by = get(terms,:by_channel,nothing)
        by isa NamedTuple && keys(by)==(:LO,:acoustic,:impurity) ||
            throw(ArgumentError("неполный разбор инжекций $(q.model.id) по каналам"))
        for key in (:n,:p)
            X,Y,Z = by.LO[key],by.acoustic[key],by.impurity[key]
            total = terms[key]
            size(X)==size(Y)==size(Z)==size(total) &&
                all(i->(X[i]+Y[i])+Z[i]==total[i],eachindex(total)) ||
                throw(ArgumentError("сумма инжекций $(q.model.id) отличается от суммы каналов"))
        end
        for t in q.op.terms
            _modular_group_injections(by[t.channel],t.rings.blocks)
        end
    else
        _modular_group_injections(terms,(1:nk,))
    end
    return nothing
end

# Проверяем до выделения массивов. В момент измерения могут оставаться
# предыдущие инжекции, Γ, дисперсия, два выхода, каналы, история и шаг
# повторного чтения. Буферы факторизаций учтены в line отдельно.
function _modular_storage(nz,ne,nk,pad,channels,history)
    matrix = 16big(nz)^2*ne*nk
    dispersion = 16big(nz)^2*(ne+2big(pad))*nk
    moments = 8big(ne)*nk*(4nz+32)
    return (;matrix,dispersion,moments,bytes=(15+2channels+4big(history))*matrix+dispersion+moments)
end

"""
    linked_modular_problem(p,n,s,g,profiles,model; shift,periods,max_bytes,
        workers=1,backend=:band,dispersion=:causal,phases=17,tails=nothing,
        history=0,roughness=:exponential,lo_longitudinal=:continuum,
        la_options=(;),projection_tolerance=1e-3)

Собрать пространственную цепь, угловые и радиальные матричные элементы,
оси, сдвиги и шкалы одной точки. `p` задаёт физику при нуле, `shift`
единожды задаёт подписанное падение в шагах электронной сетки.
`:causal` оставляет дисперсию из окна до физических торцов,
`:truncated` обнуляет вне окна всю самоэнергию.
`history` резервирует память под историю ускорения, без запуска итераций.
"""
function linked_modular_problem(p,n,s,g,profiles,model;shift::Int,periods::Int,
        max_bytes::Int,workers::Int=1,backend::Symbol=:band,dispersion::Symbol=:causal,
        phases::Int=17,tails=nothing,history::Int=0,roughness::Symbol=:exponential,
        lo_longitudinal::Symbol=:continuum,la_options::NamedTuple=(;),
        projection_tolerance::Real=1.e-3)
    iszero(p.F_bias) && p.Tᴸ==p.Tᴸᴼ && workers>0 && max_bytes>0 &&
        -length(g.ε)<shift<length(g.ε) && periods>=3 && isodd(periods) &&
        dispersion in (:causal,:truncated) && 0<=history<=24 ||
        throw(ArgumentError("нужны холодный вход, одно поле, общая температура и ограниченная память"))
    axes = _modular_choice(model,length(g.κ))
    nz,ne,nk = length(g.x),length(g.ε),length(g.κ)
    channels = 1+Int(axes.options.lo)+Int(model.impurity)+Int(model.alloy)+Int(model.ifr)
    pad = dispersion===:causal ? Base.checked_mul(periods÷2,abs(shift)) : 0
    sizeplan = _modular_storage(nz,ne,nk,pad,channels,history)
    sizeplan.bytes<max_bytes || throw(ArgumentError("массивы точки требуют $(sizeplan.bytes) байт"))
    available = max_bytes-Int(sizeplan.bytes)
    reference_options = (;roughness,lo_longitudinal=axes.options.lo ? lo_longitudinal : :axis,
        interface=model.ifr ? :local_product : :amplitude,_modular_ii_rule(model)...)
    scratch = _modular_ii_budget(model,nz,nk)
    scratch<available || throw(ArgumentError("не хватает памяти на правило примеси"))
    op = linked_modular_kernels(p,s,g,profiles;axes.options...,max_bytes=available-Int(scratch),
        la_options=merge(la_options,(;workers)),reference_options)
    length(op.channels)==channels || error("неверный набор каналов")
    kernel_bytes = Base.summarysize(op)
    kernel_bytes<available || throw(ArgumentError("ядра не помещаются в бюджет точки"))
    geo,_ = linked_reference_geometry(p,n,s,g,profiles;local_rank=nz,coordinates=true,
        projection_tolerance)
    chain = linked_bdd_chain(p,n,s,g,profiles,geo;periods)
    op.x==g.x && op.widths==chain.spatial.widths && op.wk==chain.radial.weights &&
        op.radii==chain.radial.nodes && op.en==g.ε ||
        throw(ArgumentError("меры рассеяния и электронов различаются"))
    line = linked_modular_line(chain,op.en,op.step,shift;modes=axes.modes,periods,
        phases,tails,workers,backend,max_bytes=available-kernel_bytes)
    storage = (;matrix=Int(sizeplan.matrix),kernel_bytes,history,
        required_bytes=Int(sizeplan.bytes)+kernel_bytes+line.required_bytes)
    units = (;spin=Float64(p.g_s),current_scale=ustrip(u"A/cm^2",s.J₀),energy_scale_eV=s.E₀_eV,
        target_dimless=N._scaled_physics(p,s).Nᴰ²ᴰ)
    all(x->isfinite(x) && x>0,units) &&
        isapprox(dot(g.wˣ,profiles.Nᴰ),units.target_dimless;rtol=128eps(Float64)*nz) ||
        throw(ArgumentError("изменены шкалы или донорный лист"))
    shifts = isempty(op.shifts) ? [0] : op.shifts
    groups = _field_energy_groups(ne,shift,shifts,trues(length(shifts)))
    el = (;profiles,grids=g,scales=s)
    return (;model,op,line,el,units,storage,groups,pad,dispersion,max_bytes,workers,chain.radial)
end

"""
    linked_modular_seed(problem; width, mu=0.0, potential=nothing)

Начальная положительная ширина в E₀ на физических ячейках с тепловым
разделением пары. Параметр входит только в стартовые инжекции.
В оператор Гамильтона дополнительное уширение не вносится.
"""
function linked_modular_seed(problem;width::Real,mu::Real=0.,potential=nothing)
    (;op) = problem
    U = isnothing(potential) ? zeros(op.nz) : Float64.(potential)
    isfinite(width) && width>0 && isfinite(mu) && U isa Vector{Float64} &&
        length(U)==op.nz && all(isfinite,U) ||
        throw(ArgumentError("неверная начальная пара или потенциал"))
    n = zeros(ComplexF64,op.nz,op.nz,op.ne,op.nk)
    p = similar(n)
    fill!(p,0.)
    for e in 1:op.ne
        f,b = _thermal_pair(op.en[e],mu,op.kT)
        for k in 1:op.nk, i in 1:op.nz
            n[i,i,e,k] = width*f
            p[i,i,e,k] = width*b
        end
    end
    return (;n,p,U,mu=Float64(mu))
end

export linked_modular_plan

# Та же оценка при проверке сохранённой описи без повторной сборки ядер.
_modular_plan_overhead(nz,basis,qz) = 16big(nz)^2*(2big(basis)+1)^2*12 + 64big(nz)*qz + 2^20

"""
    linked_modular_plan(p,n,s,g,model; shift,periods,max_bytes, ...)

Проверить размеры и оценить хранение численных массивов до сборки
матричных элементов. Оценка не включает JIT, размеры входных файлов,
диагностические журналы и отложенные освобождения Julia.
"""
function linked_modular_plan(p,n,s,g,model;shift::Int,periods::Int,
        max_bytes::Int,workers::Int=1,backend::Symbol=:band,dispersion::Symbol=:causal,
        phases::Int=17,tails=nothing,history::Int=0,roughness::Symbol=:exponential,
        lo_longitudinal::Symbol=:continuum,la_options::NamedTuple=(;),
        projection_tolerance::Real=1.e-3)
    nz,ne,nk = length(g.x),length(g.ε),length(g.κ)
    iszero(p.F_bias) && p.Tᴸ==p.Tᴸᴼ && workers>0 && max_bytes>0 &&
        -ne<shift<ne && periods>=3 && isodd(periods) && 0<=history<=24 &&
        dispersion in (:causal,:truncated) && roughness in (:gaussian,:exponential) &&
        lo_longitudinal in (:axis,:continuum) && 0<=projection_tolerance<1 ||
        throw(ArgumentError("неверный план модульной точки"))
    options = _modular_choice(model,nk)
    (;lo,la,impurity,alloy,ifr,covariance,lo_groups,other_groups) = options.options
    kT = ustrip(u"J",CODATA.kᴮ*p.Tᴸ)/s.E₀_J
    phonon = lo ? N.scaled_value(p.ħωᴸᴼ,s,:energy) : nothing
    axes = _modular_axes(g.x,g.wˣ,g.κ,g.ε,g.wᵏ,kT,phonon)
    choices = _modular_modes(axes,lo,la,impurity,alloy,ifr,covariance,lo_groups,other_groups,
        get(options.options,:impurity_groups,other_groups))
    channels = 1+Int(lo)+Int(impurity)+Int(alloy)+Int(ifr)
    pad = dispersion===:causal ? Base.checked_mul(periods÷2,abs(shift)) : 0
    sizeplan = _modular_storage(nz,ne,nk,pad,channels,history)
    a = _la_parameters(p,s,axes.step,get(la_options,:cutoff,19u"meV"))
    kernel = _modular_budget(axes,choices,a.shifts+1,workers,max_bytes)+_modular_ii_budget(model,nz,nk)
    dims = (;diagonal=reshape(1:Base.checked_mul(nz,nk),nz,nk),periods)
    layout,_ = _modular_line_layout(dims,g.ε,axes.step,shift;modes=options.modes,periods,
        phases,tails,workers,backend,max_bytes)
    bytes = sizeplan.bytes+layout.required_bytes+kernel+_modular_plan_overhead(nz,n.P_basis,length(g.qᶻ))
    bytes<=max_bytes || throw(ArgumentError("для основных массивов точки нужно $bytes байт"))
    return (;nz,nk,ne,shift,voltage=layout.voltage,step=axes.step,periods,modes=options.modes,
        matrix=Int(sizeplan.matrix),chain_bytes=layout.required_bytes,classes=layout.d,
        lengths=layout.counts,kernel_bytes=Int(kernel),history,pad,required_bytes=Int(bytes))
end
