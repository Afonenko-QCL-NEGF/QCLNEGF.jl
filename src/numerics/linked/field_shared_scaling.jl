# Смена единиц перед произведениями. На слабом источнике Γ и L ещё
# представимы, когда Γ⋅L и вес ‖Γ‖² уже округлились до нуля. Сдвиг
# порядка не меняет мантиссу. Нулевые блоки остаются нулевыми.
function _field_shared_power(a)
    isfinite(a) && a>=0 || throw(ArgumentError("неверный масштаб источника поля"))
    return iszero(a) ? 1. : ldexp(1.,max(0,-64-exponent(a)))
end

# Решаем (R A C)y + (R c)λ = R u, (C m)ᵀy = t, x = C y.
# R действует на функции Грина в следе и на второй член производной.
# C действует на источник касательной. В резольвенту и Пуассон
# подставляются исключительно исходные матрицы.
function _field_shared_scaling(ctx,state)
    (;used,fresh,data) = state
    nk,n = ctx.p.nk,length(ctx.w.centre)
    left = ones(nk*n)
    right = similar(left)
    for j in 1:n,k in 1:nk
        i = k+(j-1)*nk
        peak(a) = maximum(abs,view(a,:,:,j,k))
        s = max(peak(used.n),peak(used.p))
        right[i] = _field_shared_power(s)
        left[i] = _field_shared_power(max(s,peak(data.L),peak(data.P),
            peak(fresh.n),peak(fresh.p)))
    end
    return (;left,right)
end

function _field_shared_rescale(a,f)
    r,s,n,nk = size(a)
    length(f)==n*nk || throw(DimensionMismatch("единицы полевой производной"))
    b = similar(a)
    for j in 1:n,k in 1:nk
        i = k+(j-1)*nk
        @views b[:,:,j,k] .= f[i].*a[:,:,j,k]
    end
    return b
end

function _field_shared_transform(state,units)
    isnothing(units) && return state,state.used
    (;left,right) = units
    (;used,data) = state
    L = _field_shared_rescale(data.L,left)
    P = _field_shared_rescale(data.P,left)
    n = _field_shared_rescale(used.n,right)
    p = _field_shared_rescale(used.p,right)
    return (;state...,data=(;L,P)),(;n,p)
end

_field_shared_scaled(model) = !isnothing(get(model,:units,nothing))
_field_shared_physical(units,y) = isnothing(units) ? y : units.right.*y
_field_shared_rows(model) = _field_shared_scaled(model) ?
    model.units.left[model.layout.order] : nothing
