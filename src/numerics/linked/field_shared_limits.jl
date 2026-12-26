# Направление (Γx,−Γx) допустимо между двумя обобщёнными собственными
# значениями. Вычисляем их независимо, без вычитания из единицы на хвостах.
# Для вырожденной ширины оставляем обе исходные инжекции ячейки.
function _field_shared_interval(n,p)
    G = Hermitian(n+p)
    isposdef(G) || return (0.,0.,false)
    a = first(eigvals(Hermitian(n),G))
    b = first(eigvals(Hermitian(p),G))
    isfinite(a) && isfinite(b) || throw(ArgumentError("нечисловая граница заполнения"))
    # Оставляем запас округления. Проверка самих матриц после переноса
    # остаётся обязательной даже при попадании в этот отрезок.
    safe = 1-sqrt(eps(Float64))
    return (-safe*max(a,0.),safe*max(b,0.),true)
end

function _field_shared_limits(ctx,X,model)
    units = get(model,:units,nothing)
    metric = _field_shared_metric(ctx,X,units)
    nk = ctx.p.nk
    lo,hi = similar(metric),similar(metric)
    frozen = 0
    for i in eachindex(lo,hi)
        j,k = cld(i,nk),mod1(i,nk)
        n,p = view(X.n,:,:,j,k),view(X.p,:,:,j,k)
        c = isnothing(units) ? 1. : units.right[i]
        a,b,ok = isone(c) ? _field_shared_interval(n,p) : _field_shared_interval(c.*n,c.*p)
        lo[i],hi[i] = a/c,b/c
        frozen += !ok
    end
    return (;lo,hi,metric,mass=model.mass[model.layout.position],frozen,units)
end

# Когда простое уменьшение шага упирается в пустой хвост, отдельно
# измеряем ближайшую допустимую пробу с тем же общим откликом числа.
# Задача выпуклая с одной строкой. Её множитель не является множителем
# окаймления. Срезание может испортить кинетику, которую измеряют заново.
function _field_shared_clip(box,x,fraction)
    (;lo,hi,mass,metric) = box
    axes(lo)==axes(hi)==axes(metric)==axes(mass)==axes(x) &&
        all(isfinite,x) && all(isfinite,mass) && all(isfinite,metric) ||
        throw(ArgumentError("неверные данные отклика числа"))
    slope = zero(mass)
    free = 1.
    minimum_charge = maximum_charge = 0.
    v = fraction.*x
    for i in eachindex(x)
        -Inf<lo[i]<=0<=hi[i]<Inf && metric[i]>=0 ||
            throw(ArgumentError("неверные границы переноса"))
        if lo[i]!=hi[i]
            metric[i]>0 || throw(ArgumentError("пустая метрика"))
            slope[i] = mass[i]/metric[i]
            isfinite(slope[i]) || throw(ArgumentError("нечисловой отклик на ограничение"))
        end
        a,b = mass[i]*lo[i],mass[i]*hi[i]
        minimum_charge += min(a,b)
        maximum_charge += max(a,b)
        v[i]<lo[i] && (free=min(free,lo[i]/v[i]))
        v[i]>hi[i] && (free=min(free,hi[i]/v[i]))
    end
    return (;box,slope,v,free,minimum_charge,maximum_charge)
end

@inline function _field_shared_clipped(part,i,alpha)
    return clamp(muladd(alpha,part.slope[i],part.v[i]),part.box.lo[i],part.box.hi[i])
end

function _field_shared_bisect(charge,target)
    initial = charge(0.)
    abs(initial-target)<=32eps(Float64)*max(1.,abs(target)) && return 0.
    sign = initial<target ? 1. : -1.
    # Порядок битов положительных Float64 совпадает с числовым.
    # Весь диапазон масштабов, в том числе слабые хвосты, за 63 деления.
    lo,hi = UInt64(0),reinterpret(UInt64,floatmax(Float64))
    while hi-lo>1
        mid = lo+((hi-lo)>>1)
        if sign*(charge(sign*reinterpret(Float64,mid))-target)<0
            lo = mid
        else
            hi = mid
        end
    end
    a,b = sign*reinterpret(Float64,lo),sign*reinterpret(Float64,hi)
    return abs(charge(a)-target)<abs(charge(b)-target) ? a : b
end

function _field_shared_bounded(boxes,weights,answer;fraction=1.)
    answer.ok || throw(ArgumentError("несовместимые группы кинетики"))
    length(boxes)==length(weights)==length(answer.result)>0 &&
        all(>(0),weights) && abs(sum(weights)-1)<=64eps(Float64) &&
        0<fraction<=1 && isfinite(answer.target) ||
        throw(ArgumentError("мера или доля шага с ограничениями"))
    target = fraction*answer.target
    parts = map((b,r)->_field_shared_clip(b,get(r,:coordinate,r.x),fraction),boxes,answer.result)
    total(f) = sum(θ*f(s) for (s,θ) in zip(parts,weights))
    lower = total(s->s.minimum_charge)
    upper = total(s->s.maximum_charge)
    free = minimum(s->s.free,parts)
    if !(lower<=target<=upper)
        return (;ok=false,lower,upper,free,target,fraction,result=nothing)
    end
    charge(t) = total(s->sum(s.box.mass[i]*_field_shared_clipped(s,i,t) for i in eachindex(s.v)))
    alpha = _field_shared_bisect(charge,target)
    result = map(parts) do s
        x = [_field_shared_clipped(s,i,alpha) for i in eachindex(s.v)]
        distance = dot(s.box.metric,abs2.(x.-s.v))
        active = count(i->x[i]==s.box.lo[i] || x[i]==s.box.hi[i],eachindex(x))
        return (;x=_field_shared_physical(get(s.box,:units,nothing),x),coordinate=x,
            distance,active,direct=dot(s.box.mass,x))
    end
    direct = sum(θ*s.direct for (s,θ) in zip(result,weights))
    distance = sum(θ*s.distance for (s,θ) in zip(result,weights))
    ok = isfinite(distance) && abs(direct-target)<=1e-10 && all(s->all(isfinite,s.x),result)
    return (;ok,lower,upper,free,target,fraction,result,direct,distance,alpha)
end
