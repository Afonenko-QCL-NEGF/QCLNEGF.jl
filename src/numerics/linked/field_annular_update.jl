# Независимое чтение одного выходного блока карты рассеяния. Нужны
# только энергии выбранной ячейки и её сдвинутых соседей в цепи.
@views function _annular_injection(ctx,G,k,j,sign)
    (;op,w,scatter) = ctx
    (;Q,P,shifts,t) = scatter
    ng = length(shifts)
    nz,r = size(Q)
    n = length(w.centre)
    depth = min(maximum(shifts),(ctx.chain.periods÷2)*abs(w.stride))
    C = ntuple(_->zeros(ComplexF64,nz,nz),4)
    ifr = zeros(ComplexF64,r,r)
    local_ifr = get(op,:interface_covariance,nothing)
    for a in eachindex(op.wk)
        pair = _la_pair(k,a)
        function lift(e)
            x = G[:,:,w.centre[j]+e-j,a]
            return op.wk[a]*(Q*((x+x')/2)*transpose(Q))
        end
        B = lift(j)
        C[2] .+= op.covariance[:,:,1,pair].*B
        C[3] .+= op.covariance[:,:,ng+1,pair].*B
        for z in 1:nz
            C[4][z,z] += op.alloy[z]*B[z,z]
        end
        if !isnothing(local_ifr)
            ifr .+= op.interfaces[a,k].*(transpose(Q)*(local_ifr.*B)*Q)
        elseif !isempty(P)
            y = P*G[:,:,w.centre[j],a]*transpose(P)
            ifr .+= (op.wk[a]*op.interfaces[a,k]).*(transpose(P)*Diagonal(real.(diag(y)))*P)
        end
        for g in 2:ng, d in (-1,1)
            e = j+d*shifts[g]
            # Внешние фононные переходы убраны попарно в _field_pair!.
            1-depth<=e<=n+depth && !(1<=e<=n) && continue
            weight = .5*(1+sign*d*t[g])
            M = lift(e)
            C[g==ng ? 1 : 2] .+= weight.*op.covariance[:,:,g,pair].*M
        end
    end
    lo,la,impurity,alloy = map(x->transpose(Q)*x*Q,C)
    return (;LO=lo,acoustic=la,impurity,IFR=ifr,alloy)
end

function _annular_channels(ctx,lo,total,k,j)
    m = length(total.rates)
    error = 0.
    rates = map(1:m) do row
        e = j+(row-m÷2-1)*ctx.w.stride
        if !(1<=e<=length(ctx.w.centre))
            return map(_->total.rates[row],COLLISION_CHANNELS)
        end
        x = ntuple(2) do c
            a = _annular_injection(ctx,lo.kinetics[c].green,k,e,c==1 ? 1 : -1)
            ref = total.rates[row][c]
            # При компенсации масштаб определяют вклады до их сложения.
            scale = max(norm(ref),sum(norm,values(a)),floatmin(Float64))
            error = max(error,norm(sum(values(a))-ref)/scale)
            return a
        end
        return map(chan->(x[1][chan],x[2][chan]),COLLISION_CHANNELS)
    end
    error<=1e-10 || throw(ArgumentError("не замкнулись пять источников БДД"))
    return rates,error
end

"""
    linked_annular_update(ctx, state, lo, k, j; κ, axis=:k2, kwargs...)

Из наблюдателя полного шага БДД сравнить прямой узел и выбранную
квадратуру на входе, затем ту же квадратуру на выходе. Единицы и оси
совпадают с `linked_annular_resolution`. Бюджет узлов задан отдельно
для каждого из семи интегралов. Уточнение не изменяет состояние.

В `injections` даны вклады пяти инжекций обновлённого состояния при
общей запаздывающей матрице. Энергетическое слагаемое измеряет вклад
инжекции в полную мощность. Для старого суммарного источника разложения
нет. Погрешность матричного тождества учитывается целиком в каждом вкладе.
"""
function linked_annular_update(ctx,state,lo,k,j;κ,axis=:k2,kwargs...)
    a = _annular_cell(ctx,state.used,k,j,κ,axis)
    b = _annular_cell(ctx,state.fresh,k,j,κ,axis)
    rates,source_error = _annular_channels(ctx,lo,b,k,j)
    t = axis===:k2 ? κ[k]^2 : a.top-a.energy
    weight = axis===:k2 ? 2π*ctx.p.wk[k] : ctx.w.step
    original = _resonance_scale(_annular_sample(a,t),weight)
    used = _annular_integrate(ctx,a,k,j;kwargs...)
    updated = _annular_integrate(ctx,b,k,j;kwargs...)
    injections = map(eachindex(COLLISION_CHANNELS)) do i
        cell = (;b...,total=b,rates=map(row->row[i],rates))
        _annular_integrate(ctx,cell,k,j;kwargs...)
    end
    measurement_change = isnothing(used.value) ? nothing : _resonance_sub(used.value,original)
    solution_change = isnothing(used.value) || isnothing(updated.value) ? nothing :
        _resonance_sub(updated.value,used.value)
    changes = (;k,j,axis,original,measurement_change,solution_change,source_error)
    return (;used,updated,injections,changes)
end
