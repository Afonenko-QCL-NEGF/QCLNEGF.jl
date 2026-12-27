# Совместная метрика для одной линии энергии. Невязки Γ,n,p
# берутся у самого отображения, до смешивания и до ограничения знака.
# В компактной подготовке _modular_blocks объединяет z и E в третью
# ось. Граница каждого кольца и его вес при этом сохраняются.
function _modular_anderson_input(q,X,Y,history,blend,metric,d)
    (;nz,ne,nk,wk,kT) = q.op
    depth = q.storage.history
    2<=depth<=24 && q.workers>=1 && 0<blend<=1 && metric in (:joint,:joint_floor) ||
        throw(ArgumentError("неверная история, метрика или смешивание Андерсона"))
    shape = size(X.r)
    nz>0 && ne>0 && nk>0 && length(wk)==nk &&
        (shape==(nz,nz,ne,nk) || shape==(1,1,big(nz)*ne,nk)) ||
        throw(DimensionMismatch("оси кинетик совместной истории"))
    for s in (X,Y)
        Base.require_one_based_indexing(s.r,s.n,s.p,s.h,s.U)
        size(s.r)==size(s.n)==size(s.p)==shape && isempty(s.h) &&
            s.U isa AbstractVector{<:Real} && length(s.U)==nz ||
            throw(DimensionMismatch("ожидались Γ,n,p одной линии и потенциал по z"))
    end
    d isa NamedTuple && all(s->hasproperty(d,s),(:dU,:profile,:number)) ||
        throw(ArgumentError("для совместной истории нужны три поправки"))
    d.dU isa AbstractVector{<:Real} && d.profile isa AbstractVector{<:Real} &&
        length(d.dU)==length(d.profile)==nz && d.number isa Real ||
        throw(DimensionMismatch("оси поправок потенциала, профиля и числа"))
    Base.require_one_based_indexing(wk,d.dU,d.profile)
    0<kT<Inf && all(w->0<w<Inf,wk) && all(isfinite,d.profile) && isfinite(d.number) &&
        all(i->isfinite(d.dU[i]) && d.dU[i]==Y.U[i]-X.U[i],1:nz) ||
        throw(ArgumentError("неверные веса или невязки совместной истории"))
    if !isnothing(history)
        history.metric===metric && history.shape==shape && history.nz==nz &&
            history.wk==wk && history.kT==kT && size(history.raw)==(depth,depth,6) ||
            throw(ArgumentError("для изменённой меры, метрики или глубины нужна новая история"))
    end
    # Снимки малых векторов нужны и после перезаписи входных буферов.
    return (;dU=Vector{Float64}(d.dU),profile=Vector{Float64}(d.profile),number=Float64(d.number))
end

function _modular_anderson_history(q,X,metric,defect)
    (;nz,wk,kT) = q.op
    depth = q.storage.history
    r,_,n,nk = size(X.r)
    ring = n*(r*(r+1)÷2)
    out = Vector{ComplexF64}(undef,3ring*nk+nz)
    return (;metric,nz,shape=size(X.r),wk=copy(wk),kT,ring,
        residual=Vector{ComplexF64}[],trial=Vector{ComplexF64}[],defects=typeof(defect)[],
        raw=zeros(depth,depth,6),gram=zeros(depth,depth),out)
end

# Обе длинные строки переиспользуем при выталкивании. Пересчитывать
# попарные произведения оставшихся столбцов при смене масштабов не нужно.
function _modular_anderson_push!(history,X,Y,blend,defect,workers)
    (;residual,trial,defects,raw,wk,ring) = history
    depth = size(raw,1)
    buffers = nothing
    if length(trial)==depth
        buffers = (popfirst!(residual),popfirst!(trial))
        popfirst!(defects)
        for group in 1:6, j in 1:depth-1, i in 1:depth-1
            raw[i,j,group] = raw[i+1,j+1,group]
        end
    end
    # Штатная упаковка даёт √2 для недиагональных элементов невязки.
    # В пробе X+blend·(Y−X) все элементы остаются в физических единицах.
    delta,v = _field_mix_input(X,Y,(1.,1.,1.,1.,1.),blend;buffers)
    push!(trial,v)
    push!(residual,delta)
    push!(defects,defect)
    m = length(trial)
    N._production_worker_ranges!(m,min(workers,m);nested=true) do _,lo,hi
        for j in lo:hi
            old = residual[j]
            offset = 0
            for group in 1:3
                value = 0.
                for w in wk
                    rows = offset+1:offset+ring
                    value += w*real(dot(view(old,rows),view(delta,rows)))
                    offset += ring
                end
                raw[j,m,group] = raw[m,j,group] = value
            end
            earlier = defects[j]
            raw[j,m,4] = raw[m,j,4] = dot(earlier.dU,defect.dU)
            raw[j,m,5] = raw[m,j,5] = dot(earlier.profile,defect.profile)
            raw[j,m,6] = raw[m,j,6] = earlier.number*defect.number
        end
    end
    return m
end

# Для каждой группы максимальный квадрат нормы ищется заново после
# выталкивания старшей строки. Группы с нулевым весом ничего не вносят.
# U в E₀, профиль и число в долях N₀. Общие множители энергетической
# меры сокращаются в каждом из первых трёх нормированных слагаемых.
function _modular_anderson_gram!(history,m)
    (;metric,kT,nz,raw,gram) = history
    metric in (:joint,:joint_floor) || throw(ArgumentError("неизвестная совместная метрика"))
    1<=m<=size(raw,1)==size(raw,2) && ndims(raw)==3 && size(raw,3)==6 &&
        ndims(gram)==2 && m<=size(gram,1)==size(gram,2) ||
        throw(DimensionMismatch("для окна нужны шесть квадратных блоков и рабочая матрица"))
    floors = metric===:joint_floor ?
        map(abs2,Tuple(linked_bdd_width_limits(kT,nz))) : (0.,0.,0.)
    denominators = Vector{Float64}(undef,6)
    limited = Vector{Bool}(undef,3)
    G = view(gram,1:m,1:m)
    fill!(G,0.)
    for g in 1:6
        block = view(raw,1:m,1:m,g)
        all(isfinite,block) && issymmetric(block) && all(i->block[i,i]>=0,1:m) ||
            throw(ArgumentError("неверный блок $g матрицы Грама Андерсона"))
        s = maximum(raw[i,i,g] for i in 1:m)
        if g>3
            limited[g-3] = floors[g-3]>s
            s = max(s,floors[g-3])
        end
        denominators[g] = s
        iszero(s) || (G .+= block./s)
    end
    return G,denominators,limited
end

# Для повторного чтения достаточно восстановленного короткого Грама.
# Регуляризация и порог возврата к последней пробе как в _field_trial!.
function _modular_anderson_weights(G)
    m = size(G,1)
    m==size(G,2)>0 || throw(DimensionMismatch("нужна непустая квадратная матрица Грама"))
    all(isfinite,G) || throw(ArgumentError("нечисловая метрика Андерсона"))
    ridge = max(1e-42,minimum(diag(G))*1e-12)
    coeff = (G+ridge*I)\ones(m)
    coeff ./= sum(coeff)
    peak = maximum(abs,coeff)
    if !isfinite(peak) || peak>50.
        fill!(coeff,0.)
        coeff[end] = 1.
    end
    return peak,coeff,ridge
end

# Блочное суммирование как в _field_trial!. Никакого масштабирования
# самих проб по нормам Грама здесь нет.
function _modular_anderson_combine!(history,G,workers)
    (;trial,out) = history
    m = length(trial)
    peak,coeff,ridge = _modular_anderson_weights(G)
    N._production_worker_ranges!(length(out),min(workers,length(out));nested=true) do _,lo,hi
        for i in lo:1024:hi
            rows = i:min(hi,i+1023)
            fill!(view(out,rows),0.)
            for j in 1:m
                old = trial[j]
                @inbounds @simd for h in rows
                    out[h] += coeff[j]*old[h]
                end
            end
        end
    end
    return peak,coeff,ridge
end

"""
    _modular_anderson!(q,X,Y,history,blend,metric,d,clip!)

Одна общая комбинация Γ,n,p,U из состояний _modular_mix_state.
Для новой истории передать nothing. В d передаются Y.U−X.U, невязка
профиля и невязка числа до подбора μ. В :joint_floor ограничен вес
последних трёх невязок. В :joint все шесть блоков нормируются только
по текущему окну. Результат содержит пробу после clip!, обновлённую
историю и независимый снимок последнего столбца для проверки метрики.
Восстановление исходных осей и теплового заполнения остаётся у вызывающего.
"""
function _modular_anderson!(q,X,Y,history,blend,metric,d,clip!)
    defect = _modular_anderson_input(q,X,Y,history,blend,metric,d)
    isnothing(history) && (history=_modular_anderson_history(q,X,metric,defect))
    m = _modular_anderson_push!(history,X,Y,blend,defect,q.workers)
    G,denominators,limited = _modular_anderson_gram!(history,m)
    peak,coeff,ridge = _modular_anderson_combine!(history,G,q.workers)
    trial = _field_unpack(history.out,X)
    repair = clip!(trial,q.workers)
    column(g) = history.raw[1:m,m,g]
    joint = (;width=column(1),n=column(2),p=column(3),
        dU=copy(defect.dU),profile=copy(defect.profile),defect.number,denominators,ridge,limited)
    return trial,history,(;peak,coeff,repair...,joint)
end
