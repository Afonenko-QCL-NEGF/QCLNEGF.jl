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

function _field_ring_pair(ctx,rule,X;observe=nothing,fit=false)
    (;basis,w,workers) = ctx
    S = _field_full_sigma(X)
    sources = _field_sources(X,w)
    function sample(index)
        c = rule.blocks[index]
        # Не захватывать переменные аккумулятора из внешнего блока.
        lnode = _field_chain(c,basis,w.lower,S,X.U,w.step,w.stride,workers;sources,fit)
        hnode = _field_chain(c,basis,w.upper,X.h,X.U,w.step,w.stride,workers)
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
