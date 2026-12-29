# Одни вещественные коэффициенты Андерсона для обеих кинетик,
# обеих линий энергии и потенциала. Для эрмитовых компонентов второй
# треугольник входит в скалярное произведение с весом два.
mutable struct _FieldMix
    residual::Vector{Vector{ComplexF64}}
    trial::Vector{Vector{ComplexF64}}
    gram::Matrix{Float64}
    scale::NTuple{5,Float64}
end

function _field_history(X)
    scale = (max(1e-22,norm(X.r)),max(1e-22,norm(X.n)),
        max(1e-22,norm(X.p)),max(1e-22,norm(X.h)),.01sqrt(length(X.U)))
    return _FieldMix(Vector{ComplexF64}[],Vector{ComplexF64}[],zeros(0,0),scale)
end

function _field_mix_input(X,Y,scale,blend;buffers=nothing)
    r,_,n,nk = size(X.r)
    a = 3n*nk*(r*(r+1)÷2)
    m = a+length(X.h)+length(X.U)
    d,v = isnothing(buffers) ? ntuple(_->Vector{ComplexF64}(undef,m),2) : buffers
    length(d)==length(v)==m && d!==v || throw(DimensionMismatch("буферы истории поля"))
    t = 0
    for (m,(x,y)) in enumerate(((X.r,Y.r),(X.n,Y.n),(X.p,Y.p)))
        for k in 1:nk, q in 1:n, j in 1:r, i in 1:j
            t += 1
            base = x[i,j,q,k]
            delta = y[i,j,q,k]-base
            d[t] = delta*((i==j ? 1. : sqrt(2.))/scale[m])
            v[t] = base+blend*delta
        end
    end
    for i in eachindex(X.h,Y.h)
        t += 1
        delta = Y.h[i]-X.h[i]
        d[t] = delta/scale[4]
        v[t] = X.h[i]+blend*delta
    end
    for i in eachindex(X.U,Y.U)
        t += 1
        delta = Y.U[i]-X.U[i]
        d[t] = delta/scale[5]
        v[t] = X.U[i]+blend*delta
    end
    return d,v
end

function _field_unpack(v,X)
    r,_,n,nk = size(X.r)
    y = map(similar,X)
    t = 0
    for x in (y.r,y.n,y.p)
        for k in 1:nk, q in 1:n, j in 1:r, i in 1:j
            t += 1
            a = i==j ? real(v[t]) : v[t]
            x[i,j,q,k] = a
            x[j,i,q,k] = conj(a)
        end
    end
    copyto!(y.h,1,v,t+1,length(y.h))
    t += length(y.h)
    for i in eachindex(y.U)
        t += 1
        y.U[i] = real(v[t])
    end
    return y
end

# Только при подготовке. Матрицы свободных шагов не исправляются.
function _field_clip!(X,workers)
    n,nk = size(X.n,3),size(X.n,4)
    total = 2n*nk
    slots = _matsubara_resolvent_workers(workers,total)
    clipped = zeros(Int,slots)
    amount = zeros(slots)
    N._production_worker_ranges!(total,slots;nested=true) do slot,lo,hi
        for i in lo:hi
            q,k = mod1(i,n),mod1(cld(i,n),nk)
            M = view(i<=n*nk ? X.n : X.p,:,:,q,k)
            # Успешная факторизация сразу удостоверяет положительность.
            isposdef(Hermitian(M)) && continue
            d,V = eigen(Hermitian(M))
            if first(d)<0
                clipped[slot] += 1
                amount[slot] += sum(x->abs2(min(0.,x)),d)
                M .= Hermitian(V*Diagonal(max.(0.,d))*V')
            end
        end
    end
    return (;clipped=sum(clipped),amount=sqrt(sum(amount)))
end

# Первая попытка повторяет штатное решение в том же порядке действий.
# Конечный пик свыше 50 по-прежнему возвращает последнюю пробу и
# исходный пик. Это ограничение экстраполяции, без повторного решения.
function _field_anderson_attempt(G,ridge)
    a = G+ridge*I
    all(isfinite,a) || return nothing
    coeff = try
        a\ones(size(G,1))
    catch e
        _field_singular(e) || rethrow()
        return nothing
    end
    total = sum(coeff)
    isfinite(total) && !iszero(total) || return nothing
    coeff ./= total
    peak = maximum(abs,coeff)
    isfinite(peak) || return nothing
    if peak>50.
        fill!(coeff,0.)
        coeff[end] = 1.
    end
    return (;peak,coeff,ridge,failure=false)
end

# В окне (v,v,0) нижняя граница 10⁻⁴² может исчезнуть при сложении
# с ‖v‖². Только после численного отказа повторяем решение с поправкой
# по старшей норме. Совместная метрика и повторное чтение используют
# ту же последовательность попыток, включая последний прямой шаг.
function _field_anderson_solution(G)
    m = size(G,1)
    m==size(G,2)>0 || throw(DimensionMismatch("нужна непустая квадратная матрица Грама"))
    all(isfinite,G) || throw(ArgumentError("нечисловая метрика Андерсона"))
    ridge = max(1e-42,minimum(diag(G))*1e-12)
    result = _field_anderson_attempt(G,ridge)
    isnothing(result) || return result
    ridge = max(ridge,maximum(abs,G)*1e-12)
    result = _field_anderson_attempt(G,ridge)
    isnothing(result) || return result
    coeff = zeros(m)
    coeff[end] = 1.
    return (;peak=1.,coeff,ridge,failure=true)
end

# При почти параллельных остатках пики экстраполяции могут удерживать
# всё окно на последнем столбце. На том же G ищем более устойчивую
# комбинацию. Порог 50 и последний прямой шаг оставляем без изменения.
function _field_regularized_solution(G)
    raw = _field_anderson_solution(G)
    info = (;raw_peak=raw.peak,regularized=false)
    raw.peak<=50 && return (;raw...,info...)
    scale = maximum(diag(G))
    ridge = max(raw.ridge,eps()*scale)
    for _ in 1:18
        ridge *= 10
        isfinite(ridge) || break
        trial = _field_anderson_attempt(G,ridge)
        isnothing(trial) && continue
        c = trial.coeff
        trial.peak<=50 && abs(sum(c)-1.)<=1e-12 || continue
        # Ограничиваем невязку в исходной, нерегуляризованной метрике.
        score = dot(c,G*c)
        if isfinite(score) && score<=G[end,end] && score>=-64eps()*scale*sum(abs,c)^2
            return (;trial...,raw_peak=raw.peak,regularized=true)
        end
    end
    return (;raw...,info...)
end

function _field_trial!(history,X,Y,workers;depth=10,blend=.75,clip! = _field_clip!,
        regularize=false)
    a = history.gram
    buffers = nothing
    if length(history.trial)>=depth
        buffers = (popfirst!(history.residual),popfirst!(history.trial))
        a = a[2:end,2:end]
    end
    d,v = _field_mix_input(X,Y,history.scale,blend;buffers)
    push!(history.trial,v)
    push!(history.residual,d)
    n = length(history.trial)
    b = Matrix{Float64}(undef,n,n)
    b[1:n-1,1:n-1] .= a
    N._production_worker_ranges!(n,min(workers,n);nested=true) do _,lo,hi
        for j in lo:hi
            b[j,n] = b[n,j] = real(dot(history.residual[j],d))
        end
    end
    history.gram = b
    solution = regularize ? _field_regularized_solution(b) : _field_anderson_solution(b)
    (;peak,coeff,failure) = solution
    trial = _field_combination(history,coeff,X,workers)
    repair = clip!(trial,workers)
    report = (;peak,coeff,repair...)
    if regularize
        report = (;report...,solution.ridge,solution.raw_peak,solution.regularized)
    end
    failure && (report=(;report...,failure))
    return trial,report
end

# Применять ограниченную и обычную комбинации в одном порядке.
function _field_combination(history,coeff,X,workers)
    n = length(history.trial)
    length(coeff)==n || throw(DimensionMismatch("коэффициенты истории"))
    v = last(history.trial)
    out = similar(v)
    N._production_worker_ranges!(length(v),min(workers,length(v));nested=true) do _,lo,hi
        for i in lo:1024:hi
            rows = i:min(hi,i+1023)
            fill!(view(out,rows),0.)
            for j in 1:n
                old = history.trial[j]
                @inbounds @simd for h in rows
                    out[h] += coeff[j]*old[h]
                end
            end
        end
    end
    return _field_unpack(out,X)
end
