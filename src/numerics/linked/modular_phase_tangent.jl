export linked_modular_phase_tangent, linked_modular_phase_directions

function _modular_phase_direction(q,x,v)
    _modular_phase_input(q,x)
    v isa NamedTuple && all(s->hasproperty(v,s),(:n,:p,:U)) ||
        throw(ArgumentError("нужны вариации n, p и U"))
    _modular_metric_axes(size(x.n),v)
    all(a->eltype(a)===Float64 && all(isfinite,a),(v.n,v.p,v.U)) ||
        throw(ArgumentError("нужно конечное направление Float64"))
    for k in (:nodes,:weights,:bounds,:degree)
        hasproperty(v,k) && v[k]!=get(x,k,0) &&
            throw(ArgumentError("вариация меняет фазовую меру"))
    end
    return nothing
end

"""
    linked_modular_phase_directions(q,x,v)

Разложить вещественное направление v=(n,p,U) на изменение заполнения
инжекции при фиксированной Γ, ширины при фиксированном n/Γ и общего
потенциала. Сумма трёх направлений воспроизводит v до округления.
При Γ=0 разделение не определено, кроме нулевой вариации обеих линий.
"""
function linked_modular_phase_directions(q,x,v)
    _modular_phase_direction(q,x,v)
    f = similar(x.n)
    wn,wp = similar(x.n),similar(x.p)
    for i in eachindex(f)
        g = x.n[i]+x.p[i]
        if iszero(g)
            iszero(v.n[i]) && iszero(v.p[i]) ||
                throw(ArgumentError("не определено заполнение при нулевой ширине"))
            f[i] = wn[i] = wp[i] = 0.
        else
            a,b = x.n[i]/g,x.p[i]/g
            dg = v.n[i]+v.p[i]
            f[i] = b*v.n[i]-a*v.p[i]
            wn[i],wp[i] = a*dg,b*dg
        end
    end
    all(a->all(isfinite,a),(f,wn,wp)) || throw(ArgumentError("переполнение вариации"))
    filling = (;n=f,p=-f,U=zero(x.U))
    width = (;n=wn,p=wp,U=zero(x.U))
    potential = (;n=zero(x.n),p=zero(x.p),U=copy(v.U))
    return (;filling,width,potential)
end

function _modular_phase_tangent_budget(q,x,overlap)
    (;nz,ne,nk) = q.op
    a = length(x.nodes)
    !isnothing(overlap) && _modular_overlap_admit(q,x,overlap,0,false)
    cost = linked_modular_phase_budget(nz,ne,nk,q.pad,q.workers,a;degree=get(x,:degree,0))
    # Сверх прямого пути — вторая дисперсия с внешними периодами,
    # вариации, лента производной и буфер активной ветви на работника.
    need = big(q.storage.required_bytes)+cost.extra_bytes+cost.sigma_bytes+
        5big(cost.state_bytes)+_modular_diagonal_tangent_bytes(q)+
        8big(ne)*a*min(q.workers,nz*nk)+24big(nz)*nk
    isnothing(overlap) || (need += overlap.plan.extra_bytes)
    need<=q.max_bytes || throw(ArgumentError("для вариации фазового шага нужно $need байт"))
    return Int(need)
end

"""
    linked_modular_phase_tangent(q,x,v;overlap=nothing)

Действие производной свободной подстановки с передачей `:resolved`.
Сетки, μ, напряжение, каналы, узлы и ветвь ограничителя фиксированы.
Вход v содержит подписанные n,p,U в E₀. Выход n,p,U — вариации ответа,
L,P — вариации кинетик, sigma — вариация Σ с внешними периодами.
Профиль и число I выражены в долях донорного листа. Для перекрытия LA
передайте тот же overlap, что для прямого шага. Линеаризация подготовки,
коррекция числа и вычитание v не входят в результат.
"""
function linked_modular_phase_tangent(q,x,v;overlap=nothing)
    response = _modular_phase_response_tangent(q,x,v,overlap)
    (;L,P) = response
    n,p = similar(x.n),similar(x.p)
    if isnothing(overlap)
        for j in eachindex(x.nodes)
            src = _modular_diagonal_scatter(q.op,selectdim(L,4,j),selectdim(P,4,j);workers=q.workers)
            copyto!(selectdim(n,4,j),src.n)
            copyto!(selectdim(p,4,j),src.p)
        end
    else
        flat = _modular_overlap_data((;L,P))
        src = _modular_diagonal_scatter(overlap.op,flat.L,flat.P;workers=q.workers)
        for j in eachindex(x.nodes)
            copyto!(selectdim(n,4,j),_modular_overlap_slice(src.n,length(x.nodes),j))
            copyto!(selectdim(p,4,j),_modular_overlap_slice(src.p,length(x.nodes),j))
        end
    end
    all(isfinite,n) && all(isfinite,p) || error("нечисловая вариация рассеяния")
    return (;n,p,response...)
end

# DI и вариация выхода Пуассона определены до свёртки. Для разбора
# сохранённого перехода можно закончить здесь, без вычисления F заново.
function _modular_phase_response_tangent(q,x,v,overlap=nothing)
    _modular_phase_direction(q,x,v)
    required_bytes = _modular_phase_tangent_budget(q,x,overlap)
    fft = _modular_phase_fft(q,x)
    (;sigma,delta,limiter) = _modular_phase_sigma_tangent(q,x,v,fft)
    L,P = similar(x.n),similar(x.p)
    for j in eachindex(x.nodes)
        part(A) = selectdim(A,4,j)
        shifted = _modular_cell_problem(q,x.nodes[j])
        dv = (;n=part(v.n),p=part(v.p),v.U)
        response = _modular_diagonal_tangent_chain(shifted,_modular_phase_slice(x,j),dv,
            part(sigma),part(delta))
        copyto!(part(L),response.L)
        copyto!(part(P),response.P)
    end
    profile = _modular_phase_profile(q,L,x.weights)
    I = sum(profile)
    U = _modular_tangent_poisson(q,profile)
    isfinite(I) && all(a->all(isfinite,a),(U,profile)) ||
        error("нечисловая вариация фазовой подстановки")
    return (;U,L,P,sigma=delta,profile,I,limiter,required_bytes)
end
