# При нескольких несвязанных классах одна физическая строка
# не определяет все заполнения. Сначала измеряем два отклика каждого
# связного блока. Не назначаем блокам отдельных целевых зарядов.
struct _FieldBandPart
    band::_FieldBand
    rows::UnitRange{Int}
end

function _field_check_band(a::_FieldBandPart,n,b)
    length(a.rows)==n && 0<b<=a.band.band && first(a.rows)>=1 &&
        last(a.rows)<=length(a.band.offsets) || throw(DimensionMismatch("часть полосы"))
    return nothing
end

@inline function _field_coefficient(a::_FieldBandPart,i,j,b)
    k = first(a.rows)-1
    return _field_coefficient(a.band,i+k,j+k,b)
end

# Норма δn по исходным весам равна сумме Dᵢ xᵢ². При δp=−δn
# добавление второй нормы удваивает функционал, сохраняя минимум.
function _field_shared_metric(ctx,X,units=nothing)
    nk,n = ctx.p.nk,length(ctx.w.centre)
    D = zeros(nk,n)
    for k in 1:nk, j in 1:n
        a,b = view(X.n,:,:,j,k),view(X.p,:,:,j,k)
        c = isnothing(units) ? 1. : units.right[k+(j-1)*nk]
        D[k,j] = ctx.p.wk[k]*sum(abs2(c*(a[i]+b[i])) for i in eachindex(a,b))
    end
    return vec(D)
end

function _field_shared_pair(ctx,model,rows)
    n = length(rows)
    band = min(n-1,model.band)
    A = _FieldBandPart(model.A,rows)
    mass,den,border_column,rhs = map(key->model[key][rows],(:mass,:den,:border_column,:rhs))
    if n==1
        only(mass)>0 && only(border_column)>0 ||
            throw(ArgumentError("неизмеримый одиночный класс"))
        x,z = [0.],[inv(only(mass))]
        a,b = only(rhs)/only(border_column),-_field_coefficient(A,1,1,0)*only(z)/only(border_column)
    else
        B = _field_factor(ctx,(;A,band,mass,den,border_column))
        isempty(B.empty_rows) || throw(ArgumentError("пустые строки связного блока"))
        x,u = _field_solve(B,rhs,0.)
        z,v = _field_solve(B,zero(rhs),1.)
        a,b = u.scale,v.scale
    end
    # Полные невязки измеряем без вычитания cλ. Проверка нужна
    # и для однородного направления, и для частного решения.
    rx,rz = -rhs,zero(rhs)
    units = get(model,:units,nothing)
    order = model.layout.order
    defect = 0.
    for j in 1:n
        column = 0.
        for i in max(1,j-band):min(n,j+band)
            v = _field_coefficient(A,i,j,band)
            rx[i] += v*x[j]
            rz[i] += v*z[j]
            column += isnothing(units) ? v : v/units.left[order[rows[i]]]
        end
        if !isnothing(units)
            id = order[rows[j]]
            column /= units.right[id]
        end
        defect = max(defect,abs(column))
    end
    if !isnothing(units)
        factors = units.left[order[rows]]
        rx ./= factors
        rz ./= factors
    end
    return (;x,z,rx,rz,a,b,defect,charge_x=dot(x,mass),charge_z=dot(z,mass))
end

function _field_shared_family(ctx,state,model)
    units = get(model,:units,nothing)
    metric = _field_shared_metric(ctx,state.used,units)
    order = model.layout.order
    length(order)==length(metric) || throw(DimensionMismatch("метрика заполнения"))
    pieces = map(model.layout.components) do rows
        indices = order[rows]
        D = metric[indices]
        q = _field_shared_pair(ctx,model,rows)
        cost = dot(D,abs2.(q.z))
        isfinite(cost) && cost>0 && isfinite(inv(cost)) ||
            throw(ArgumentError("нулевой вес отклика на единичный заряд"))
        shift = -dot(D,q.x.*q.z)/cost
        b = view(model.rhs,rows)
        rhs = isnothing(units) ? norm(b) : norm(b./units.left[indices])
        return (;indices,q...,D,cost,shift,rhs)
    end
    return (;size=length(order),pieces,units)
end

# Каждый блок имеет семейство x(t)=x₀+t z, mᵀx(t)=t.
# Минимизируем сумму θ‖x(t)‖²_D при единственном условии ∑ θ t = target.
# Две величины λ у блока — множители исходных уравнений. Множитель
# оптимизации при выборе представителя семейства от них независим.
function _field_shared_minimum(families,weights,target)
    length(families)==length(weights)>0 && all(>(0),weights) &&
        abs(sum(weights)-1)<=64eps(Float64) && isfinite(target) ||
        throw(ArgumentError("неверная мера или отклик числа"))
    base = sum(θ*sum(p.shift for p in f.pieces) for (f,θ) in zip(families,weights))
    scale = sum(θ*sum(inv(p.cost) for p in f.pieces) for (f,θ) in zip(families,weights))
    isfinite(scale) && scale>0 || throw(ArgumentError("неизмеримая строка прямого числа"))
    multiplier = (target-base)/scale
    result = map(families) do f
        x = zeros(f.size)
        units = get(f,:units,nothing)
        groups = map(f.pieces) do p
            t = p.shift+multiplier/p.cost
            y = p.x+t*p.z
            x[p.indices] .= y
            original = norm(p.rx+t*p.rz)
            lambda = p.a+t*p.b
            direct = p.charge_x+t*p.charge_z
            norm2 = dot(p.D,abs2.(y))
            gradient = dot(p.D,y.*p.z)
            z = isnothing(units) ? p.z : units.right[p.indices].*p.z
            # Именно суммарный отклик, а не величина выбранного сдвига,
            # проверяется после решения. Не скрываем ошибку пустых хвостов.
            ok = max(abs(p.charge_x),abs(p.charge_z-1),abs(direct-t),abs(lambda),
                abs(p.a),abs(p.b))<=1e-10 && max(norm(p.rx),norm(p.rz),original,p.defect)<=1e-6
            return (;t,direct,norm2,gradient,original,lambda,ok,p.defect,p.rhs,
                lambda_x=p.a,lambda_z=p.b,raw_x=norm(p.rx),raw_z=norm(p.rz),
                gain=inv(norm(z)))
        end
        # Храним координаты y для проекции в метрике C²D. Вне этой
        # проекции x всегда означает исходную долю заполнения.
        return (;x=_field_shared_physical(units,x),coordinate=x,groups,
            direct=sum(g.direct for g in groups),norm2=sum(g.norm2 for g in groups))
    end
    direct = sum(θ*s.direct for (s,θ) in zip(result,weights))
    norm2 = sum(θ*s.norm2 for (s,θ) in zip(result,weights))
    ok = isfinite(norm2) && abs(direct-target)<=1e-10 && all(s->all(isfinite,s.x),result) &&
        all(s->all(g->g.ok,s.groups),result)
    return (;result,multiplier,direct,target,norm2,ok)
end
