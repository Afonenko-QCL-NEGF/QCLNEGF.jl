# Среднее функции Грина по площади кольца при одной матричной Σ
# внутри ячейки. Матрицы переходов между кольцами остаются исходными.
# Положительная формула действует на всю цепь до взятия наблюдаемых.
function _field_annular_rule(chain,κ,wk,order)
    order isa Int && 0<=order<=128 || throw(ArgumentError("неверный порядок кольца"))
    (;radial,err) = _bdd_radial_geometry(chain,κ,wk)
    t = radial.faces
    faces = sqrt.(t)
    rule = _bdd_panel_rule(max(order,1))
    weights = rule.weights./2
    all(>(0),weights) && abs(sum(weights)-1)<=64eps(Float64) ||
        throw(ArgumentError("нарушена нормировка квадратуры кольца"))
    nodes = [(t[1:end-1] .+ .5*(u+1).*diff(t)) for u in rule.nodes]
    if iszero(order)
        nodes[1] = κ.^2
    end
    blocks = map(nodes) do x
        iszero(order) && return chain
        diagonal = radial.base .+ radial.slope .* transpose(x)
        (;chain...,diagonal,radial=(;radial...,nodes=sqrt.(x)))
    end
    return (;order,nodes,weights,blocks,faces,radial,err)
end

function _field_add_ring!(acc,part,weight)
    isnothing(part.tap) && isnothing(acc.tap) &&
        length(acc.kinetics)==length(part.kinetics) ||
        throw(ArgumentError("требуется общий набор кинетик без окна"))
    function add!(x,y)
        isnothing(x) && isnothing(y) && return
        if x===y
            x .*= weight
        else
            x .+= weight .* y
        end
    end
    add!(acc.green,part.green)
    add!(acc.diagonal,part.diagonal)
    add!(acc.anti,part.anti)
    for (a,b) in zip(acc.kinetics,part.kinetics)
        add!(a.green,b.green)
        add!(a.density,b.density)
        add!(a.flow,b.flow)
    end
    return acc
end

function _field_ring_pair(ctx,rule,X;observe=nothing,fit=false,upper=X.h,complete_upper=false)
    (;basis,w,workers) = ctx
    S = _field_full_sigma(X)
    sources = _field_sources(X,w)
    shared_contacts = _field_shared(ctx)
    function sample(index)
        c = rule.blocks[index]
        # Не захватывать переменные аккумулятора из внешнего блока.
        lnode = _field_chain(c,basis,w.lower,S,X.U,w.step,w.stride,workers;sources,fit,shared_contacts)
        hnode = _field_chain(c,basis,w.upper,upper,X.U,w.step,w.stride,workers;
            shared_contacts,complete_upper)
        isnothing(observe) || observe(index,lnode,hnode)
        return lnode,hnode
    end
    lo,hi = sample(1)
    if length(rule.weights)>1
        _field_add_ring!(lo,lo,first(rule.weights))
        _field_add_ring!(hi,hi,first(rule.weights))
        for i in 2:length(rule.weights)
            l,h = sample(i)
            _field_add_ring!(lo,l,rule.weights[i])
            _field_add_ring!(hi,h,rule.weights[i])
        end
    end
    return (;lo,hi)
end

# Одна прямая подстановка при неизменных U и μ. Фиксированная тепловая
# опора и старые вершины означают, что это ещё не новая точка ВАХ.
function _field_ring_step(ctx,rule,X;observe=nothing)
    (;p,w,chain) = ctx
    (;lo,hi) = _field_ring_pair(ctx,rule,X;observe)
    charge = _field_density(p,w,lo,hi)
    new,jump_error,boundary = _field_fresh(ctx,lo,hi)
    fresh = (;new...,U=X.U)
    currents = _field_moments(p,w,chain,lo,hi,X,fresh)
    data = _field_data(ctx,X,lo,hi)
    errors = _field_stationary(ctx,X,fresh,data,nothing)
    minimum_psd = _field_positivity((fresh.n,fresh.p),ctx.workers)
    return (;charge,fresh,currents,errors,jump_error,boundary,minimum_psd,
        physical_validation=:pending)
end

function _field_ring_plan(ctx,grids,order)
    order isa Int && 0<=order<=128 || throw(ArgumentError("неверный порядок интегрирования по площади"))
    iszero(order) && return nothing
    ctx.p.wk==ctx.op.wk==grids.wᵏ || throw(ArgumentError("разные меры вершин и кинетик"))
    return _field_annular_rule(ctx.chain,grids.κ,grids.wᵏ,order)
end

function _field_ring_model(ctx,state,radial)
    # Усредняем производную после распределения отклика по периодам.
    # Доля контакта и его чувствительность зависят от одного радиуса.
    # В каждом слагаемом полные L,P и свежие инжекции уже усреднены.
    # Поэтому диагональная часть den одинакова на всех радиусах.
    function model(chain)
        localctx = (;ctx...,chain)
        t = _field_transfer(localctx,state.used)
        return _field_kinetic_matrix(localctx,state,t)
    end
    total = model(first(radial.blocks))
    total.A .*= first(radial.weights)
    total.mass .*= first(radial.weights)
    for i in 2:radial.order
        v = model(radial.blocks[i])
        total.A .+= radial.weights[i] .* v.A
        total.mass .+= radial.weights[i] .* v.mass
    end
    return total
end

# В задаче подготовки не создаём вторую полную полосу при переходе
# к следующему радиусу. Старый предиктор далее использовать нельзя.
function _field_ring_band(ctx,state,radial,previous)
    n = length(ctx.w.centre)*ctx.p.nk
    width = maximum(ctx.scatter.shifts)+(ctx.chain.periods÷2)*abs(ctx.w.stride)
    b = min(n-1,(width+1)*ctx.p.nk-1)
    packed = isnothing(previous) ? _FieldBand(n,b) : previous.A
    mass = zeros(n)
    den = zeros(n)
    for i in 1:radial.order
        localctx = (;ctx...,chain=radial.blocks[i])
        weight = radial.weights[i]
        t = _field_transfer(localctx,state.used)
        m = _field_kinetic_matrix(localctx,state,t;packed,weight,add=i>1)
        if i==1
            den .= m.den
            mass .= weight .* m.mass
        else
            mass .+= weight .* m.mass
        end
    end
    return (;A=packed,den,mass,band=b)
end

_radial_signature(r) = (;r.order,r.nodes,r.weights,r.faces)

"""
    linked_bdd_radial_rule(chain, κ, wk, order)

Проверить геометрию БДД и вернуть меру радиальной подстановки. Грани
`faces` в κ, векторы `nodes` в κ², `weights` нормированы внутри каждого
кольца. Площадь кольца уже содержится в `wk`. При нуле остаются узлы κ.
"""
function linked_bdd_radial_rule(chain,κ,wk,order)
    return _radial_signature(_field_annular_rule(chain,κ,wk,order))
end

function _bdd_radial_context(ctx,op,order,restart=nothing)
    radial = _field_ring_plan((;ctx...,op),ctx.el.grids,order)
    if !isnothing(restart) && hasproperty(restart,:get)
        expected = isnothing(radial) ? nothing : _radial_signature(radial)
        isequal(get(restart,:radial,nothing),expected) ||
            throw(ArgumentError("изменена радиальная мера теплового состояния"))
    end
    return isnothing(radial) ? ctx : (;ctx...,radial)
end

function _bdd_radial_result(ctx,result)
    radial = get(ctx,:radial,nothing)
    return isnothing(radial) ? result : (;result...,radial=_radial_signature(radial))
end

# Накопители источников разделены по радиусам. Сохраняем порядок
# суммирования энергий при переходе от полного шага к полосам.
function _bdd_cell_buffers(ctx,slots)
    radial = get(ctx,:radial,nothing)
    count = isnothing(radial) ? 1 : radial.order
    return [zeros(ctx.p.nz,ctx.p.nk,slots) for _ in 1:count]
end

function _bdd_mean_cells(ctx,buffers)
    radial = get(ctx,:radial,nothing)
    isnothing(radial) && return only(buffers)
    total = first(buffers)
    total .*= first(radial.weights)
    for i in 2:radial.order
        total .+= radial.weights[i] .* buffers[i]
    end
    return total
end

# Входные Σ и U общие для кольца. Решаем обе кинетики с контактами
# на каждом радиусе до усреднения, в том числе в оптической проверке.
function _bdd_ring_line(sample,ctx)
    radial = get(ctx,:radial,nothing)
    isnothing(radial) && return sample(ctx.chain,1)
    out = sample(first(radial.blocks),1)
    _field_add_ring!(out,out,first(radial.weights))
    for i in 2:radial.order
        _field_add_ring!(out,sample(radial.blocks[i],i),radial.weights[i])
    end
    return out
end
