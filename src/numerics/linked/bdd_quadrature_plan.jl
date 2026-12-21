export linked_bdd_quadrature_plan, linked_bdd_quadrature

const _BDD_QUADRATURE_AXES = (:lo_angle,:lo_qz,:la_angle,:la_qz,:impurity,:ifr)

function _bdd_rule(name,requested,n,method,control,atol,rtol,max_depth,cap;minimum=2)
    settings = get(requested,name,(;))
    settings isa NamedTuple &&
        all(k->k in (:initial,:maximum,:atol,:rtol,:max_depth),keys(settings)) ||
        throw(ArgumentError("неизвестный параметр квадратуры $name"))
    if method===:analytic
        !haskey(requested,name) ||
            throw(ArgumentError("у аналитического интеграла LO нет конечной оси q_z"))
        return (;method,control,initial=0,maximum=0,atol=0.,rtol=0.,max_depth=0)
    end
    initial = get(settings,:initial,n)
    initial isa Int && minimum<=initial<=cap &&
        (name in (:lo_angle,:ifr) || initial==n) ||
        throw(ArgumentError("начальный порядок $name вне области или противоречит входу"))
    depth = get(settings,:max_depth,max_depth)
    a,r = get(settings,:atol,atol),get(settings,:rtol,rtol)
    depth isa Int && 0<=depth<=12 && a isa Real && r isa Real &&
        isfinite(a) && a>=0 && 0<=r<1 && max(a,r)>0 ||
        throw(ArgumentError("неверный допуск или глубина для $name"))
    limit = name===:lo_qz ? 1+(initial-1)*2^depth : initial*2^depth
    last = get(settings,:maximum,min(cap,limit))
    last isa Int && initial<=last<=cap ||
        throw(ArgumentError("предел порядка $name меньше начального или больше $cap"))
    return (;method,control,initial,maximum=last,atol=Float64(a),rtol=Float64(r),
        max_depth=depth)
end

function _bdd_quadrature_bytes(nz,r,nk,ne,groups,workers,grid,rules,interfaces)
    z,b,k,g = big.((nz,r,nk,groups))
    pairs = k*(k+1)÷2
    # Основные массивы на построение и контроль, сверх входной геометрии.
    # Четыре сборки пространственных ковариаций, фазы LO и рабочие матрицы.
    q = rules.lo_qz.maximum
    angles = maximum(c.maximum for c in rules if c.method!==:trapezoid)
    static = 4*(24z^2*k^2+8k^2+16interfaces*b)+64z*q+256z^2+64big(angles)^2
    la = la_storage(nz,r,nk,ne,groups-1,min(workers,nk))
    # Копия ядра при замене порядка и ковариация всех групп на мнимой оси.
    acoustic = la.peak+la.kernel+8z^2*(g+2)*pairs
    basis = _matsubara_grid(grid,false)
    n,m = length(basis.indices),length(basis.x)
    imaginary = 16big(n)^2*(g+1)+8big(n)*(32m+16_384+8n)+
        64b^2*k+32z^2*k+64z*b+32interfaces*k
    bytes = static+acoustic+imaginary
    bytes<=typemax(Int) || throw(ArgumentError("переполнение бюджета операторов БДД"))
    return (;static=Int(static),acoustic=Int(acoustic),imaginary=Int(imaginary),
        required_bytes=Int(bytes))
end

"""
    linked_bdd_quadrature_plan(p,s,g,base; rank,max_bytes=typemax(Int),
        cutoff=19u"meV",vertex=:cell,nangle=32,order=16,phase_limit=8.,
        workers=1,roughness=:gaussian,lo_longitudinal=:axis,impurity_radial=:node,
        ifr_vertex=:amplitude,impurity_model=:single_2d,
        grid=:standard,atol=1e-12,rtol=1e-6,max_depth=2,impurity_order=24,controls=(;))

Подготовить неизменяемый план пяти каналов без построения ковариаций.
`ifr_vertex=:local_product` интерполирует произведение огибающих на
каждой границе. По умолчанию `:amplitude` интерполирует каждую из них
отдельно. `roughness` задаёт спектр в плоскости для обоих вариантов.
`impurity_model=:periodic_debye` включает все периоды с объёмным
экранированием для обеих мер `impurity_radial`. Обратная длина в нм⁻¹
входит в `axes.impurity_debye_nm_inv`. Для `:single_2d` метка отсутствует.
`base` включает LO, примеси, шероховатость и сплав, место упругой акустики
занимает неупругая LA. `controls` задаёт отдельные пределы интегралов
`lo_angle,lo_qz,la_angle,la_qz,impurity,ifr` через поля `initial,maximum,
atol,rtol,max_depth`. Для аналитического LO настройка `lo_qz` запрещена.
`required_bytes` относится к основным массивам операторов и проверки
без геометрии, итераций и памяти библиотек.
"""
function linked_bdd_quadrature_plan(p,s,g,base;rank,max_bytes=typemax(Int),
        cutoff=19u"meV",vertex=:cell,nangle=32,order=16,phase_limit=8.,
        workers=1,roughness=:gaussian,lo_longitudinal=:axis,impurity_radial=:node,
        ifr_vertex=:amplitude,impurity_model=:single_2d,
        grid=:standard,atol=1.e-12,rtol=1.e-6,max_depth=2,impurity_order=24,controls=(;))
    base.LO && !base.acoustic && base.impurity && base.IFR && base.alloy ||
        throw(ArgumentError("нужны четыре канала и свободное место неупругой LA"))
    nz,nk,ne = length(g.x),length(g.κ),length(g.ε)
    _check_linked_period(p,s,g,nz)
    screening = _impurity_screening(p,impurity_model)
    rank isa Int && 1<=rank<=nz && workers isa Int && workers>0 &&
        max_bytes isa Integer && 0<=max_bytes<=typemax(Int) &&
        max_depth isa Int && 0<=max_depth<=12 && isfinite(atol) && atol>=0 &&
        0<=rtol<1 && max(atol,rtol)>0 && isfinite(phase_limit) && phase_limit>0 &&
        ifr_vertex in (:amplitude,:local_product) && vertex in (:cell,:point) && roughness in (:gaussian,:exponential) &&
        lo_longitudinal in (:axis,:continuum) && impurity_radial in (:node,:cell_pair) &&
        controls isa NamedTuple && all(k->k in _BDD_QUADRATURE_AXES,keys(controls)) ||
        throw(ArgumentError("неверные настройки пяти каналов БДД"))
    _annular_faces(g)
    length(g.φ)>=2 && g.φ==_bdd_uniform_angle(length(g.φ)).nodes ||
        throw(ArgumentError("ожидались исходные равномерные углы БДД"))
    Ω = N.scaled_value(p.ħωᴸᴼ,s,:energy)
    step,stride = _thermal_spacing(g.ε,Ω)
    a = _la_parameters(p,s,step,cutoff)
    a.shifts<ne || throw(ArgumentError("сдвиг LA превышает энергетическую ось"))
    continuum = lo_longitudinal===:continuum
    paired = impurity_radial===:cell_pair
    if !continuum
        axis = _bdd_lo_axis(last(g.qᶻ),length(g.qᶻ))
        axis.nodes==g.qᶻ && axis.weights==g.wᑫᶻ ||
            throw(ArgumentError("ожидалась симметричная равномерная ось LO"))
    end
    rule(key,n,method,test,cap;minimum=2) =
        _bdd_rule(key,controls,n,method,test,atol,rtol,max_depth,cap;minimum)
    rules = (;
        lo_angle=rule(:lo_angle,length(g.φ),:uniform,:gauss_squared,1024),
        lo_qz=rule(:lo_qz,length(g.qᶻ),continuum ? :analytic : :trapezoid,
            continuum ? :analytic : :midpoint,131073;minimum=3),
        la_angle=rule(:la_angle,nangle,:midpoint,:gauss,1024;minimum=1),
        la_qz=rule(:la_qz,order,:gauss,:bisected_gauss,128),
        impurity=rule(:impurity,impurity_order,paired ? :cell_pair : :gauss_squared,
            paired ? :pair_moments : :gauss_cubic,128;minimum=paired ? 24 : 2),
        ifr=rule(:ifr,length(g.φ),:uniform,:gauss_squared,1024))
    bytes = _bdd_quadrature_bytes(nz,rank,nk,ne,a.shifts+1,workers,grid,rules,length(p.interfaces))
    cutoff_meV = Float64(ustrip(u"meV",cutoff))
    options = (;rank,max_bytes=Int(max_bytes),vertex,nangle,order,phase_limit=Float64(phase_limit),
        workers,roughness,lo_longitudinal,impurity_radial,grid,atol=Float64(atol),rtol=Float64(rtol),
        max_depth,impurity_order,controls)
    # Архивные планы без ключа сохраняют прежнюю вершину и прежнюю форму.
    if ifr_vertex===:local_product
        options = (;options...,ifr_vertex)
        extra = 8*(4big(nz)*length(p.interfaces)+8big(nz)^2+4big(rank)^2)
        total = bytes.required_bytes + extra
        total<=typemax(Int) || throw(ArgumentError("переполнение бюджета IFR"))
        bytes = (;bytes...,static=Int(bytes.static+extra),required_bytes=Int(total))
    end
    # Хэш исходных численных осей исключает перенос плана на сетку того же размера.
    digest(x) = bytes2hex(sha256(reinterpret(UInt8,collect(Float64,x))))
    axes = (;energy=digest(g.ε),radial=digest(g.κ),weights=digest(g.wᵏ),
        positions=digest(g.x),widths=digest(g.wˣ),qmax=continuum ? 0. : last(g.qᶻ))
    if !isnothing(screening)
        options = (;options...,impurity_model)
        axes = (;axes...,impurity_debye_nm_inv=screening)
        # Два дополнительных столбца матрицы Грама и данные всех доноров.
        extra = 8big(nz)*5
        total = bytes.required_bytes + extra
        total<=typemax(Int) || throw(ArgumentError("переполнение бюджета примесей"))
        bytes = (;bytes...,static=Int(bytes.static+extra),required_bytes=Int(total))
    end
    la = (;a.kT,a.hv,a.cap,a.qmax,a.scale)
    return (;options,controls=rules,axes,la,rank,nz,nk,ne,step,stride,cutoff_meV,
        groups=a.shifts+1,bytes,bytes.required_bytes,max_bytes=Int(max_bytes),
        fits=bytes.required_bytes<=max_bytes)
end
