export linked_modular_thermal_phase

# У нулевого поля по одному наблюдаемому периоду на класс. В частности,
# дополнения Σ за окном нет. Все фононные передачи должны сохранять фазу.
function _modular_thermal_phase_axes(q)
    (;op,line,storage,units) = q
    (;nz,ne,nk) = op
    hasproperty(q,:offgrid) && _modular_diagonal_profile(q.model) &&
        q.dispersion===:causal && line.backend===:band &&
        line.shift==line.voltage==line.margin==q.pad==0 && line.h>=1 &&
        line.N==line.M==line.d==ne && line.nz==nz && line.nk==nk &&
        line.counts==[1] && length(line.spaces)==1 ||
        throw(ArgumentError("нужны подцентры M3…M8 или S при нуле поля на полосной БДД"))
    a = q.offgrid
    s = a.factor
    s isa Int && s in 3:2:15 && a.shift==a.pad==0 && a.ne==a.classes==ne÷s &&
        0<op.step==line.step==a.step/s<Inf && 0<op.kT<Inf ||
        throw(ArgumentError("неверный шаг, температура или родительская сетка"))
    plan = linked_modular_phase_plan(nz,ne,nk,s)
    required = big(storage.required_bytes)+plan.extra_bytes
    sizeplan = _modular_storage(nz,ne,nk,0,length(op.channels),storage.history)
    0<storage.matrix==sizeplan.matrix==s*big(a.matrix) && q.workers>0 &&
        storage.required_bytes>=sizeplan.bytes+storage.kernel_bytes+line.required_bytes+a.extra_bytes &&
        required<=q.max_bytes ||
        throw(ArgumentError("для точки и тепловой проверки требуется $required байт"))
    (;grids,profiles) = q.el
    space = only(line.spaces)
    g = space.geometry
    hasproperty(space,:metric) && iszero(space.plan.modes) &&
        length(op.x)==length(op.widths)==length(profiles.Nᴰ)==nz &&
        length(op.radii)==length(op.wk)==nk && size(g.diagonal)==(nz,nk) &&
        op.x==grids.x && op.widths==grids.wˣ==g.widths &&
        op.radii==grids.κ && op.wk==grids.wᵏ &&
        op.en==grids.ε==line.z && length(op.en)==length(grids.wᴱ)==length(grids.trusted_energy)==ne &&
        all(==(op.step),grids.wᴱ) &&
        all(e->grids.trusted_energy[e]==grids.trusted_energy[(cld(e,s)-1)*s+1],1:ne) &&
        all(v->0<v<Inf,units) && all(v->0<v<Inf,op.widths) &&
        isapprox(dot(op.widths,profiles.Nᴰ),units.target_dimless;rtol=128eps(Float64)*nz) ||
        throw(ArgumentError("изменены грани, мера заряда или оси энергии и колец"))
    faces = [0.;cumsum(op.widths)]
    g.faces==faces && all(i->abs(op.x[i]-op.widths[i]/2-faces[i])<=64eps(Float64)*last(faces),1:nz) ||
        throw(ArgumentError("физические ячейки не соответствуют БДД"))
    _bdd_radial_geometry((;q.radial,g.diagonal),op.radii,op.wk)
    _modular_offgrid_check(view(op.en,s÷2+1:s:ne),a.step,s,op.en)
    _modular_field_strips(line)
    _modular_phase_transfers(q,s)
    for t in op.terms
        _modular_phase_coarse_term(op,t,s)  # в том числе проверка встречных весов
    end
    return s
end

function _modular_thermal_phase_input(q,r)
    r isa NamedTuple && all(k->hasproperty(r,k),(:used,:fresh,:data)) &&
        !hasproperty(r,:cells) && !hasproperty(r,:radial) ||
        throw(ArgumentError("нужен полный шаг по подцентрам без дополнительной квадратуры"))
    for x in (r.used,r.fresh)
        _modular_validate_state(q,x)
        Base.require_one_based_indexing(x.U)
    end
    r.used.mu==r.fresh.mu || throw(ArgumentError("изменился химический потенциал между входом и выходом"))
    (;nz,ne,nk) = q.op
    for key in (:G,:L,:P)
        hasproperty(r.data,key) || throw(ArgumentError("нет матрицы $key"))
        A = r.data[key]
        A isa AbstractArray{ComplexF64,4} && size(A)==(nz,nz,ne,nk) ||
            throw(DimensionMismatch("ожидались полные физические матрицы $key на осях (z,z,E,k)"))
        Base.require_one_based_indexing(A)
        all(isfinite,A) || throw(ArgumentError("неконечная матрица $key"))
    end
    u,v = _modular_compact(q,r.used),_modular_compact(q,r.fresh)
    for A in (u.n,u.p,v.n,v.p)
        _modular_diagonal_positive(A)
    end
    return u,v
end

# Обе ветви вычисляются через _thermal_pair. Вычитание из единицы
# потеряло бы малое число дырок на низких энергиях.
function _modular_thermal_phase_factors(op,mu,s)
    index(e) = (cld(e,s)-1)*s+s÷2+1
    make(rows) = begin
        pairs = [_thermal_pair(op.en[e],mu,op.kT) for e in rows]
        (;centre=1:op.ne,f=first.(pairs),fb=last.(pairs))
    end
    actual = make(1:op.ne)
    centre = make(index.(1:op.ne))
    df_max = maximum(e->max(abs(actual.f[e]-centre.f[e]),abs(actual.fb[e]-centre.fb[e])),1:op.ne)
    return (;actual,centre,df_max)
end

# Сначала записываем T, затем в те же две матрицы F. Разность берём
# до затирания, с полной нормой Фробениуса, включая недиагональные пары.
function _modular_thermal_phase_split!(X,G,occupation,wk,compare)
    a = b = d = 0.
    for k in axes(G,4),e in axes(G,3),j in axes(G,2),i in axes(G,1)
        value = occupation[e]*(im*(G[i,j,e,k]-conj(G[j,i,e,k])))
        if compare
            old = X[i,j,e,k]
            a += wk[k]*abs2(old)
            b += wk[k]*abs2(value)
            d += wk[k]*abs2(old-value)
        end
        X[i,j,e,k] = value
    end
    all(isfinite,(a,b,d)) || throw(ArgumentError("переполнение нормы кинетики"))
    return sqrt(d/max(a,b,floatmin(Float64)))
end

# Для БДД M3…M8 и S при диагональных ядрах нужны только диагональные элементы
# проверенных полных кинетик. Каналы складываются в том же порядке, что
# и в обычном шаге. Для LO и LA дополнительно считаем встречные потоки
# по исходным парам, до вычитания почти одинаковых чисел.
function _modular_thermal_phase_sources(q,A,B;balances)
    (;op,workers) = q
    L = _modular_cell_node_line(op,A)
    P = _modular_cell_node_line(op,B)
    total = (;n=zero(L),p=zero(P))
    part = (;n=similar(L),p=similar(P))
    units = (;q.units.spin,q.units.current_scale,q.units.energy_scale_eV,q.line.voltage)
    function add!(t)
        _modular_cell_node_channel!(part,op,t,L,P,workers)
        total.n .+= part.n
        total.p .+= part.p
        balances && t.channel in (:LO,:acoustic) || return nothing
        direct = _modular_phase_product(op,(;L,P),part,units)
        pairs = _modular_events_diagonal(op,t,L,P,units,direct,workers)
        all(isfinite,pairs) || throw(ArgumentError("неконечный обмен по парам $(t.channel)"))
        return (;direct...,pairs)
    end
    LO = acoustic = nothing
    for t in op.terms
        record = add!(t)
        t.channel===:LO && (LO=record)
        t.channel===:acoustic && (acoustic=record)
    end
    all(isfinite,total.n) && all(isfinite,total.p) ||
        throw(ArgumentError("неконечное рассеяние в контроле фаз"))
    channels = :LO in op.channels ? (;LO,acoustic) : (;acoustic)
    return total,channels
end

# KMS использует тот же масштаб max(1,‖Γ‖) на каждом (E,k), что
# _field_energy_defect. Дополнительно измеряем относительное нарушение
# даже при малой ширине. Для идеального детального равновесия в фазе
# с её собственным μ остаток при общем μ равен (f_фазы−f_E)Γ.
function _modular_thermal_phase_kms(src,weights,chosen)
    n,p = src.n,src.p
    w,v = weights.actual,weights.centre
    kms = flat = relative = predicted = 0.
    for k in axes(n,3),e in axes(n,2)
        l,r = view(n,:,e,k),view(p,:,e,k)
        width = l+r
        scale = norm(width)
        den = max(1.,scale)
        d = max(norm(l-w.f[e]*width),norm(r-w.fb[e]*width))
        d0 = max(norm(l-v.f[e]*width),norm(r-v.fb[e]*width))
        factor = max(abs(chosen.f[e]-w.f[e]),abs(chosen.fb[e]-w.fb[e]))
        kms = max(kms,d/den)
        flat = max(flat,d0/den)
        relative = max(relative,d/max(scale,floatmin(Float64)))
        predicted = max(predicted,factor*scale/den)
    end
    all(isfinite,(kms,flat,relative,predicted)) || throw(ArgumentError("непредставимый дефект KMS"))
    return (;kms_fresh=kms,kms_fresh_centre=flat,
        kms_fresh_relative=relative,kms_fresh_predicted=predicted)
end

function _modular_thermal_phase_measure(q,G,L,P,weights,chosen)
    src,channels = _modular_thermal_phase_sources(q,L,P;balances=true)
    profile = _modular_charge(q,L)
    I = sum(profile)
    kms_kinetic = _field_energy_defect(L,P,weights.actual,G).kms
    fresh = _modular_thermal_phase_kms(src,weights,chosen)
    isfinite(I) && isfinite(kms_kinetic) || throw(ArgumentError("неконечный заряд или KMS"))
    return src,(;I,profile,kms_kinetic,fresh...,channels)
end

function _modular_thermal_phase_gap(a,b,wk)
    col = _modular_cell_node_column
    d(x,y) = _field_norm_ratio(col(x),col(y),wk)
    out = (;n=d(a.n,b.n),p=d(a.p,b.p),width=d(a.n+a.p,b.n+b.p))
    all(isfinite,out) || throw(ArgumentError("неконечная норма свежих инжекций"))
    return out
end

"""
    linked_modular_thermal_phase(q,r)

Контроль KMS при нуле поля для `linked_modular_offgrid` на БДД M3…M8 и S.
Достаточно `r=(;used,fresh,data=(;G,L,P))` от одного полного шага.
Читающая сторона сверяет родителя, оси, Γ, U и происхождение G.
Здесь нет нового решения Дайсона, Пуассона или уравнения на μ.

Для одного A = i(G−G†) сравниваются `actual` с f(E) каждого подузла
и `centre` с f исходного центра. В обоих случаях L = fA, P = (1−f)A.
Заново считаются обе свежие инжекции из этих кинетик, число и профиль
в долях N₀, баланс активных LO и LA в А/см² и Вт/см². Знак `difference`
для числа и профиля — actual минус centre. Для L,P и свежих n,p,n+p
возвращаются относительные нормы Фробениуса с весами колец.
`check` сопоставляет actual с сохранённым шагом и показывает его
исходные дефекты спектрального тождества и KMS.

В обеих ветвях `kms_kinetic` и `kms_fresh` относятся к фактической
энергии и общему μ. `kms_fresh_centre` проверяет f центра.
`kms_fresh_relative` использует масштаб ‖Γ′‖ без единичной отсечки.
`kms_fresh_predicted` предполагает точное тепловое разделение
свежей ширины при выбранном f. Пока все сдвиги кратны числу фаз,
по отдельным группам возможен баланс при разных μ. Его выполнение
не подтверждает KMS на общей оси или разрешение спектральных пиков.
"""
function linked_modular_thermal_phase(q,r)
    s = _modular_thermal_phase_axes(q)
    u,v = _modular_thermal_phase_input(q,r)
    (;op) = q
    (;wk,ne,kT) = op
    mu = r.used.mu
    weights = _modular_thermal_phase_factors(op,mu,s)
    w = weights.actual
    G = r.data.G
    kin = _field_energy_defect(r.data.L,r.data.P,w,G)
    kin.jump<=1.e-10 || throw(ArgumentError("не выполнено спектральное тождество сохранённого шага"))
    col = _modular_cell_node_column
    kms(x) = _field_energy_defect(col(x.n),col(x.p),w).kms
    kms_used,kms_fresh = kms(u),kms(v)
    # Отдельно воспроизвести сохранённую пару из сохранённых L,P.
    # Так ошибка архива не приписывается замене теплового множителя.
    replay,_ = _modular_thermal_phase_sources(q,r.data.L,r.data.P;balances=false)
    _modular_phase_ratios(replay,v,wk)
    minimum(_field_positivity((r.data.L,r.data.P),q.workers))>=-1.e-10 ||
        throw(ArgumentError("отрицательная кинетика сохранённого шага"))
    original = _modular_charge(q,r.data.L)
    L = Array{ComplexF64}(undef,size(G))
    P = similar(L)
    _modular_thermal_phase_split!(L,G,w.f,wk,false)
    _modular_thermal_phase_split!(P,G,w.fb,wk,false)
    a,actual = _modular_thermal_phase_measure(q,G,L,P,weights,w)
    check = (;kin.jump,kms_used,kms_kinetic=kin.kms,kms_fresh,
        L=_field_norm_ratio(L,r.data.L,wk),P=_field_norm_ratio(P,r.data.P,wk),
        _modular_thermal_phase_gap(a,v,wk)...,
        number=actual.I-sum(original),profile_l1=sum(abs,actual.profile-original))
    all(isfinite,check) || throw(ArgumentError("непредставимые ошибки сохранённого шага"))

    c = weights.centre
    dL = _modular_thermal_phase_split!(L,G,c.f,wk,true)
    dP = _modular_thermal_phase_split!(P,G,c.fb,wk,true)
    b,centre = _modular_thermal_phase_measure(q,G,L,P,weights,c)
    profile = actual.profile-centre.profile
    number = actual.I-centre.I
    profile_l1 = sum(abs,profile)
    all(isfinite,(number,profile_l1)) || throw(ArgumentError("переполнение разности профилей"))
    difference = (;number,profile,profile_l1,L=dL,P=dP,_modular_thermal_phase_gap(a,b,wk)...)
    return (;factor=s,ne,q.line.shift,mu,kT,weights.df_max,actual,centre,difference,check)
end
