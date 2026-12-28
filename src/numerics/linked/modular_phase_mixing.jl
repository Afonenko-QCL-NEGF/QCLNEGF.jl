# В БДД с диагональными линиями все четыре величины метрики
# вещественны. Γ участвует в невязке, но после пробного смешивания
# берётся заново как n+p. Хранить её пробу в каждом столбце не нужно.
mutable struct _ModularPhaseHistory
    residual::Vector{Vector{Float64}}
    trial::Vector{Vector{Float64}}
    gram::Matrix{Float64}
    scale::NTuple{5,Float64}
end

struct _ModularPhaseMix{T}
    state::T
    workers::Int
    number::Union{Nothing,Float64}
end

function _field_history(X::_ModularPhaseMix)
    x = X.state
    scale = (max(1e-22,norm(x.n+x.p)),max(1e-22,norm(x.n)),
        max(1e-22,norm(x.p)),1e-22,.01sqrt(length(x.U)))
    return _ModularPhaseHistory(Vector{Float64}[],Vector{Float64}[],zeros(0,0),scale)
end

function _field_mix_input(X::_ModularPhaseMix,Y::_ModularPhaseMix,scale,blend;buffers=nothing)
    x,y = X.state,Y.state
    m,h = length(x.n),length(x.U)
    size(x.n)==size(y.n)==size(x.p)==size(y.p) && length(y.U)==h ||
        throw(DimensionMismatch("оси вещественной истории фаз"))
    # При переносе dN берётся до общей нормировки. Дополнительная
    # компонента входит только в Грам, вектор проб остаётся тем же.
    include_number = !isnothing(X.number)
    count = 3m+h+include_number
    d,v = isnothing(buffers) ?
        (Vector{Float64}(undef,count),Vector{Float64}(undef,2m+h)) : buffers
    length(d)==count && length(v)==2m+h && d!==v ||
        throw(DimensionMismatch("буферы вещественной истории фаз"))
    a,b,c = inv(scale[1]),inv(scale[2]),inv(scale[3])
    N._production_worker_ranges!(m,min(m,X.workers);nested=true) do _,lo,hi
        @inbounds @simd for i in lo:hi
            dn = y.n[i]-x.n[i]
            dp = y.p[i]-x.p[i]
            d[i] = ((y.n[i]+y.p[i])-(x.n[i]+x.p[i]))*a
            d[m+i] = dn*b
            d[2m+i] = dp*c
            v[i] = x.n[i]+blend*dn
            v[m+i] = x.p[i]+blend*dp
        end
    end
    for i in 1:h
        delta = y.U[i]-x.U[i]
        d[3m+i] = delta/scale[5]
        v[2m+i] = x.U[i]+blend*delta
    end
    include_number && (d[end]=X.number)
    return d,v
end

function _field_unpack(v::Vector{Float64},X::_ModularPhaseMix)
    x = X.state
    m,h = length(x.n),length(x.U)
    length(v)==2m+h || throw(DimensionMismatch("вещественная проба фаз"))
    n,p,U = similar(x.n),similar(x.p),similar(x.U)
    copyto!(n,1,v,1,m)
    copyto!(p,1,v,m+1,m)
    copyto!(U,1,v,2m+1,h)
    return (;n,p,U)
end

function _modular_phase_real_trial(q,x,y,history,blend,depth,regularize,number=nothing)
    X,Y = _ModularPhaseMix(x,q.workers,number),_ModularPhaseMix(y,q.workers,nothing)
    isnothing(history) && (history=_field_history(X))
    trial,info = _field_trial!(history,X,Y,q.workers;depth,blend,regularize,
        clip! = (t,w)->_modular_clip_diagonal!(t,q.op.nz))
    if !isnothing(number)
        predicted = sum(c*d[end] for (c,d) in zip(info.coeff,history.residual))
        isfinite(predicted) || error("нечисловая оценка остатка заряда")
        info = (;info...,number_prediction=predicted)
    end
    return (;x...,trial...,y.mu),history,info
end

# В полной истории попеременно вытесняем начало недавней половины
# и самый старый столбец. Свежие записи идут подряд, старые через одну.
# Переносим вытесняемый столбец на первое место перед обычным popfirst!.
# Сами большие векторы не копируются. Номера нужны для проверки прогноза
# числа, в том числе если ему предшествовали шаги баланса потоков.
function _modular_phase_window!(h,steps,depth,step,flux)
    if length(steps)==depth
        j = isodd(step-flux-depth) ? fld(depth,2)+1 : 1
        if j>1
            for v in (h.trial,h.residual)
                pushfirst!(v,popat!(v,j))
            end
            order = [j; 1:j-1; j+1:depth]
            h.gram = h.gram[order,order]
        end
        deleteat!(steps,j)
    end
    push!(steps,step)
    return copy(steps)
end
