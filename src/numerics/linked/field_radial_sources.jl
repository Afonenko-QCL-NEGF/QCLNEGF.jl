# Границы заданы в t=(k L₀)². Единственный радиальный вес — Δt/(4π).
# Границу родителя нельзя пересекать даже при верной сумме площадей.
function _field_children(parent,faces)
    for a in (parent,faces)
        a isa AbstractVector{<:Real} && length(a)>=2 && iszero(first(a)) &&
            all(isfinite,a) && all(>(0),diff(a)) ||
            throw(ArgumentError("нужны возрастающие границы от нуля в k²"))
    end
    last(parent)==last(faces) && all(in(faces),parent) ||
        throw(ArgumentError("разбиение не покрывает родителей точно"))
    id = [searchsortedlast(parent,x) for x in faces[1:end-1]]
    wk = diff(Float64.(faces))./(4π)
    coarse = diff(Float64.(parent))./(4π)
    all(x->isfinite(x) && x>0,wk) || throw(ArgumentError("вырожденная площадь"))
    return (;id,wk,coarse)
end

function _field_radial_transfer(a,plan,fold)
    (;id,wk,coarse) = plan
    ndims(a)==4 && size(a,4)==(fold ? length(wk) : length(coarse)) ||
        throw(DimensionMismatch("ось радиусов источника"))
    all(isfinite,a) || throw(ArgumentError("неконечный источник"))
    fold || return a[:,:,:,id]
    b = zeros(eltype(a),size(a,1),size(a,2),size(a,3),length(coarse))
    @views for k in eachindex(wk)
        b[:,:,:,id[k]] .+= (wk[k]/coarse[id[k]]) .* a[:,:,:,k]
    end
    return b
end

"""
    linked_radial_sources(X, parent, faces; fold=false)

Передать интенсивные r,n,p,h между вложенными разбиениями по (k L₀)².
По умолчанию копирует родителя на каждый дочерний интервал. При
`fold=true` возвращает одно среднее по площади на каждого родителя.
На обеих сетках нужны одна рама, одинаковые энергии и порядок периодов.
Потенциал U копируется без изменения. Нулевые опоры и оператор рассеяния
должны быть заданы отдельно. Операция не решает задачу равновесия.
"""
function linked_radial_sources(X,parent,faces;fold::Bool=false)
    plan = _field_children(parent,faces)
    size(X.r)==size(X.n)==size(X.p)==size(X.h) && size(X.r,1)==size(X.r,2) ||
        throw(DimensionMismatch("размеры четырёх источников"))
    all(isfinite,X.U) || throw(ArgumentError("неконечный потенциал"))
    transfer(a) = _field_radial_transfer(a,plan,fold)
    return (;r=transfer(X.r),n=transfer(X.n),p=transfer(X.p),h=transfer(X.h),U=copy(X.U))
end

"""
    linked_radial_step(ctx, X, electrostatics, parent, faces; average=false,
                       average_input=false, products=false, measure=nothing, radial_order=0)

Диагностическая свободная подстановка на мелкой узловой мере. Вход X
уже задан на мелкой сетке. При `average=true` перед обращением обеих
линий усредняет только четыре источника по родителю и копирует обратно.
Использует те же узлы, площади, тепловые опоры и U. Возвращает `used`,
новый `fresh`, заряд, токи и невязки обычного шага. Перенос заселённостей
отключён, повторного решения нуля и физической приёмки нет.

При `radial_order=1:128` обе линии, кинетики, потоки и заряд интегрируются
внутри каждого дочернего участка по площади при его собственных r,n,p,h.
Вершины фиксированы на заданных радиусах детей. `radial_order=0` сохраняет
прежнюю узловую подстановку.

При `products=true` в `radial.products` возвращаются вклады столкновений
`Re tr(nP-pL)` по энергии и родителю в А/см² и их мощность в Вт/см²
для `used` и `fresh`. Поля `joint`, `separate` и `covariance` дают интеграл
произведения, произведение средних и интеграл произведения отклонений.
Флаг `average_input=true` заменяет только аргументы ядер на их средние
по родителю после расчёта обеих линий и дисперсии. Этот контроль меняет
свежие источники, сохраняя разрешённые по узлам кинетики для измерений.
"""
function linked_radial_step(ctx,X,electrostatics,parent,faces;average::Bool=false,
        average_input::Bool=false,products::Bool=false,measure=nothing,radial_order=0)
    plan = _field_children(parent,faces)
    wk = plan.wk
    g = electrostatics.grids
    tol = 64eps(Float64)*max(1.,last(faces))
    ctx.p.wk==ctx.op.wk==g.wᵏ && length(wk)==length(g.wᵏ) &&
        all(>(0),g.wᵏ) && maximum(abs,wk-g.wᵏ)<=tol/(4π) ||
        throw(ArgumentError("несогласованная площадь колец"))
    length(g.κ)==length(wk) && first(g.κ)>=0 && all(>(0),diff(g.κ)) &&
        all(k->faces[k]-tol<=g.κ[k]^2<=faces[k+1]+tol,eachindex(wk)) ||
        throw(ArgumentError("узел вне своего интервала"))
    _bdd_check_geometry(ctx.chain,g)
    _field_check_input(ctx,X)
    used = if average
        coarse = linked_radial_sources(X,parent,faces;fold=true)
        linked_radial_sources(coarse,parent,faces)
    else
        X
    end
    grouped(a) = _field_radial_transfer(_field_radial_transfer(a,plan,true),plan,false)
    integrand = average_input ? grouped : identity
    rule = _field_ring_plan(ctx,g,radial_order)
    y = _field_map(ctx,used,electrostatics;fit=false,audit=false,measure,integrand,radial=rule)
    moments(src) = _field_radial_products(ctx.p,ctx.w,plan,src,y.data)
    values = products ? (;used=moments(y.used),fresh=moments(y.fresh)) : nothing
    radial = (;average,average_input,products=values,faces=copy(faces),parent=copy(parent))
    isnothing(rule) || (radial = (;radial...,order=rule.order))
    return (;y...,radial,physical_validation=:pending)
end

# Считаем ковариацию независимо от разности двух почти равных интегралов.
# Измеряем произведение внутри каждой энергетической ячейки до суммирования.
function _field_radial_products(p,w,plan,src,data)
    (;wk,coarse,id) = plan
    n = length(w.centre)
    all(a->size(a)==(p.r,p.r,n,length(wk)),(src.n,src.p,data.L,data.P)) ||
        throw(DimensionMismatch("оси произведения инжекций и кинетик"))
    joint,separate,covariance = ntuple(_->zeros(n,length(coarse)),3)
    scale = p.spin_degeneracy*w.step*p.current_scale/(2π)
    for k in eachindex(coarse)
        children = searchsorted(id,k)
        for j in 1:n
            a = b = c = 0.
            for u in 1:p.r, v in 1:p.r
                mn = mp = ml = mh = 0.0im
                for i in children
                    f = wk[i]/coarse[k]
                    x,y = src.n[v,u,j,i],src.p[v,u,j,i]
                    l,h = data.L[v,u,j,i],data.P[v,u,j,i]
                    a += wk[i]*real(conj(x)*h-conj(y)*l)
                    mn += f*x
                    mp += f*y
                    ml += f*l
                    mh += f*h
                end
                b += coarse[k]*real(conj(mn)*mh-conj(mp)*ml)
                for i in children
                    x,y = src.n[v,u,j,i]-mn,src.p[v,u,j,i]-mp
                    l,h = data.L[v,u,j,i]-ml,data.P[v,u,j,i]-mh
                    c += wk[i]*real(conj(x)*h-conj(y)*l)
                end
            end
            joint[j,k],separate[j,k],covariance[j,k] = scale*a,scale*b,scale*c
        end
    end
    energy = (real.(w.lower[w.centre]) .- w.voltage/2) .* p.energy_scale_eV
    return map(x->(;collision=x,power=energy .* x),(;joint,separate,covariance))
end
