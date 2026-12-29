# Прототип этапа II. Этот файл загружается явно в LinkedTransport
# после проверки исходного Solver. Он не подключён к итерации.
include("modular_fixed_rules.jl")
include("modular_fixed_sigma.jl")
include("modular_fixed_problem.jl")

# Одна свёртка для диагоналей узла и для их средних. Сохраняем
# раздельные направленные потоки до суммирования мощности.
function _fixed_products(q,fields)
    (;op,line,units,workers) = q
    L,P = complex.(fields.L),complex.(fields.P)
    pair() = (;n=zero(L),p=zero(P))
    total,part = pair(),pair()
    scales = (;units.spin,units.current_scale,units.energy_scale_eV,line.voltage)
    powers = Float64[]
    pair_error = 0.
    for t in op.terms
        grouped = t.channel===:acoustic && op.other_groups==1
        row = _modular_phase_channel!(op,t,(;L,P,part,total),scales,workers,nothing;grouped)
        push!(powers,row.power)
        pair_error = max(pair_error,abs(row.pair_power-row.power))
    end
    isreal(total.n) && isreal(total.p) || error("невещественная свёртка")
    fresh = (;n=real.(total.n),p=real.(total.p))
    _modular_diagonal_positive(fresh.n)
    _modular_diagonal_positive(fresh.p)
    data = (;L=_modular_cell_node_column(fields.L),P=_modular_cell_node_column(fields.P),
        fields.face_current,collision=nothing)
    moments = _modular_moments(q,data,_modular_cell_node_columns(fields),
        _modular_cell_node_columns(fresh))
    all(isfinite,moments.balance) || error("нечисловая мощность")
    return (;fresh,moments.current,moments.balance,
        powers=NamedTuple{op.channels}(Tuple(powers)),pair_error)
end

function _fixed_buffer(op)
    line() = zeros(op.nz,op.ne,op.nk)
    return (;L=line(),P=line(),n=line(),p=line(),fresh_n=line(),fresh_p=line(),
        face_current=zeros(op.nz+1,op.ne,op.nk),mass=zeros(ComplexF64,op.nz,op.nz,op.nk))
end

function _fixed_one(q,x,sigma,j)
    phase = x.nodes[j]
    u = _modular_phase_slice(x,j)
    data = _modular_cell_diagonal_green(q,u,phase;sigma=selectdim(sigma,4,j))
    # В диагональной БДД произведениям нужны только диагональные L,P.
    # G до сокращения участвует во всей матрице оконной массы.
    diag(A) = real.(_modular_cell_node_line(q.op,A))
    fields = (;u.n,u.p,L=diag(data.L),P=diag(data.P),data.face_current)
    products = _fixed_products(_modular_cell_problem(q,phase),fields)
    (;fresh,balance,powers,pair_error) = products
    mass = _modular_phase_mass(q.op,data.G)
    values = (;fields...,fresh_n=fresh.n,fresh_p=fresh.p,mass)
    return (;values,balance,powers,pair_error,dyson=maximum(data.residual))
end

function _fixed_window(A)
    return [norm(view(A,:,:,k)-I)/sqrt(size(A,1)) for k in axes(A,3)]
end

function _fixed_point(q,x,δ;filling=nothing,observe=identity)
    v = _fixed_sources(q,x,δ;filling)
    fields = _fixed_buffer(q.op)
    rows = NamedTuple[]
    min_pair = min_kinetic = min_fresh = Inf
    for (j,weight) in enumerate(x.weights)
        u = _fixed_one(q,v.x,v.sigma,j)
        f = u.values
        min_pair = min(min_pair,minimum(f.n),minimum(f.p))
        min_kinetic = min(min_kinetic,minimum(f.L),minimum(f.P))
        min_fresh = min(min_fresh,minimum(f.fresh_n),minimum(f.fresh_p))
        _modular_cell_add!(fields,f,weight)
        push!(rows,(;weight,u.balance,u.powers,u.pair_error,u.dyson))
        if iszero(δ)
            band = q.pad+1:q.pad+q.op.ne
            observe((;kind=:direct,j,f,sigma=view(v.sigma,:,band,:,j)))
        end
    end
    min(min_pair,min_kinetic,min_fresh)>=0 || error("отрицательная диагональ")
    energy = _modular_cell_energy(rows,q.op.channels)
    return (;fields,energy,v.limited,v.gap,min_pair,min_kinetic,min_fresh,
        dyson=maximum(r.dyson for r in rows))
end

function _fixed_delta(q,a,b)
    ratio(x,y) = _field_norm_ratio(_modular_cell_node_column(x),
        _modular_cell_node_column(y),q.op.wk)
    return (;number=a.I-b.I,profile_L1=sum(abs,a.profile-b.profile),
        faces_max=maximum(abs,a.current-b.current),mean=a.current_mean-b.current_mean,
        mass=_fixed_window_difference(a.fields.mass,b.fields.mass),
        L=ratio(a.fields.L,b.fields.L),P=ratio(a.fields.P,b.fields.P),
        n=ratio(a.fields.n,b.fields.n),p=ratio(a.fields.p,b.fields.p),
        fresh_n=ratio(a.fields.fresh_n,b.fields.fresh_n),
        fresh_p=ratio(a.fields.fresh_p,b.fields.fresh_p),
        B0=a.B0-b.B0,Bphi=a.Bphi-b.Bphi)
end

function _fixed_window_difference(A,B)
    return [norm(view(A,:,:,k)-view(B,:,:,k))/sqrt(size(A,1)) for k in axes(A,3)]
end

function _fixed_finish(q,fields,rows)
    energy = _modular_cell_energy(rows,q.op.channels)
    product = _fixed_products(q,fields)
    fresh = (;n=fields.fresh_n,p=fields.fresh_p)
    linear = _modular_phase_ratios(fresh,product.fresh,q.op.wk)
    profile = _modular_charge(q,fields.L)
    obs = _modular_offset_observation(q.op,profile,product.current)
    return (;obs...,fields,linear,B0=product.balance.field_plus_fresh,
        Bphi=energy.balance.field_plus_fresh,mean_products=product.balance,
        phase_products=energy.balance,channels0=product.powers,channels_phi=energy.powers,
        pair_error=max(product.pair_error,energy.pair_error),energy.channel_gap,
        limited=maximum(r.limited for r in rows),gap=maximum(r.gap for r in rows),
        dyson=maximum(r.dyson for r in rows),min_pair=minimum(r.min_pair for r in rows),
        min_kinetic=minimum(r.min_kinetic for r in rows),min_fresh=minimum(r.min_fresh for r in rows))
end

# Интегрируем компоненты на общей мере. Индикатор строится до модуля
# по зарядовым и токовым профилям, полной массе и мощности каждой фазы
# после суммы по энергии. Масштабы задаёт испытатель, они не участвуют
# в решении о приёмке. Сходимость источников проверяется отдельно.
function _fixed_indicator(q,z,scale)
    f = z.fields
    profile = _modular_charge(q,f.L)
    a = q.units.spin*q.op.step*q.units.current_scale/(2π)
    current = zeros(q.op.nz+1)
    for k in 1:q.op.nk, e in 1:q.op.ne
        @views current .+= (a*q.op.wk[k]) .* f.face_current[:,e,k]
    end
    return [sum(profile)/scale.number;profile./scale.number;current./scale.current;
        vec(real(f.mass))./scale.mass;vec(imag(f.mass))./scale.mass;
        z.energy.balance.field_plus_fresh/scale.power;collect(z.energy.powers)./scale.power]
end

function _fixed_integrate(q,rule,point)
    _modular_cell_rule(rule.nodes,rule.weights)
    total = _fixed_buffer(q.op)
    rows = NamedTuple[]
    for (δ,weight) in zip(rule.nodes,rule.weights)
        z = point(δ)
        _modular_cell_add!(total,z.fields,weight)
        push!(rows,(;weight,z.energy.balance,z.energy.powers,z.energy.pair_error,
            z.limited,z.gap,z.dyson,z.min_pair,z.min_kinetic,z.min_fresh))
    end
    return _fixed_finish(q,total,rows)
end

function _fixed_summary(q,rule,z,direct,previous)
    return (;offsets=rule.nodes,rule.weights,number=z.I,mean=z.current_mean,
        z.profile,faces=z.current,mass=_fixed_window(z.fields.mass),
        z.B0,z.Bphi,LO0=z.channels0.LO,LOphi=z.channels_phi.LO,
        LA0=z.channels0.acoustic,LAphi=z.channels_phi.acoustic,
        z.channels0,z.channels_phi,z.mean_products,z.phase_products,
        z.limited,z.gap,z.dyson,z.min_pair,z.min_fresh,z.min_kinetic,
        linear_n=z.linear.n,linear_p=z.linear.p,z.pair_error,z.channel_gap,
        direct=_fixed_delta(q,z,direct),previous=_fixed_delta(q,z,previous))
end

"""
    linked_modular_fixed_quadrature(q,x; scale,budget,observe=identity)

Только диагностика поля БДД с равномерным хранением Γ7 и согласованной
передачей LA на целые шаги. Для каждого δ решается вся цепочка
при Eᵢ+(φⱼ+δ/a)ΔE. Хранение обеих инжекций сохраняется. Обозначение
«свежие» относится к результату рассеяния до проекции. Нет обновления U,
нет второго Дайсона. Профиль в N₀, токи в А/см², мощности в Вт/см².
`scale` содержит положительные масштабы индикатора number,current,mass,power.
`budget` ограничивает число проб выбора сетки. Счётчик calls включает
все реально выполненные оценки δ, в том числе повтор итоговой сетки.
"""
function linked_modular_fixed_quadrature(q,x;scale,budget::Int,observe=identity)
    _modular_phase_input(q,x;history=0)
    get(x,:degree,0)==7 && !iszero(q.line.shift) && :LO in q.op.channels &&
        :acoustic in q.op.channels && 12<=budget<=192 &&
        all(k->0<get(scale,k,0.)<Inf,(:number,:current,:mass,:power)) ||
        throw(ArgumentError("неверный вход контроля Γ7"))
    calls = 0
    probes = Dict{Float64,Vector{Float64}}()
    function point(δ)
        calls += 1
        z = _fixed_point(q,x,δ;observe)
        probes[δ] = _fixed_indicator(q,z,scale)
        return z
    end
    function probe(δ)
        haskey(probes,δ) || point(δ)
        return probes[δ]
    end
    trials = Dict{Symbol,Any}()
    direct = previous = gl4 = nothing
    for (key,rule) in ((:direct,_fixed_gauss(1;cuts=[-.5,.5])),
            (:shifted,_fixed_gauss(1)),(:whole4,_fixed_gauss(4;cuts=[-.5,.5])),
            (:gl2,_fixed_gauss(2)),(:gl4,_fixed_gauss(4)))
        z = _fixed_integrate(q,rule,point)
        key===:direct && (direct=previous=z)
        key===:gl4 && (gl4=z)
        trials[key] = _fixed_summary(q,rule,z,direct,previous)
        observe((;kind=:rule,key,calls,summary=trials[key],mass=z.fields.mass))
        previous = z
    end
    selection = _fixed_adapt(probe;budget)
    rule = selection.rule
    reused = rule==_fixed_gauss(4)
    adaptive = reused ? gl4 : _fixed_integrate(q,rule,point)
    trials[:adaptive] = _fixed_summary(q,rule,adaptive,direct,gl4)
    observe((;kind=:rule,key=:adaptive,calls,summary=trials[:adaptive],mass=adaptive.fields.mass))
    return (;trials,selection,calls,reused,sweeps=calls*length(x.nodes),distinct=length(probes),
        coverage_verified=false)
end
