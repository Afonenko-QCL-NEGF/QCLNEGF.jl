export linked_modular_phase_control, linked_modular_phase_step, linked_modular_phase_capabilities

"""Версия контракта фазового шага для проверки совместимости до расчёта."""
linked_modular_phase_capabilities() =
    (;version=1,coupling=(:aligned,:overlap),number_balance=true,weighted_metric=true,
        drift_krylov=true,drift_plan=_MODULAR_DRIFT_PLAN)

# Норма прямого приращения в метрике Ньютона. Без упаковки двух больших
# состояний, линеаризации или ограничения числа на отдельных фазах.
function _modular_phase_audit(q,x,F)
    metric = _modular_newton_metric(q,x,F)
    function component(a,b,weights,block)
        s = 0.
        for k in eachindex(weights)
            d = 0.
            for i in (k-1)*block+1:k*block
                d += abs2(a[i]-b[i])
            end
            s += d*weights[k]^2
        end
        return sqrt(s)
    end
    block = q.op.nz*q.op.ne
    n = component(x.n,F.n,metric.n,block)
    p = component(x.p,F.p,metric.p,block)
    U = component(x.U,F.U,metric.U,1)
    residual = hypot(n,p,U)
    isfinite(residual) || throw(ArgumentError("нечисловая невязка фазового шага"))
    return (;n,p,U,residual)
end

function _modular_phase_mean(x)
    mean = (;n=zeros(size(x.n)[1:3]),p=zeros(size(x.p)[1:3]))
    for (a,w) in enumerate(x.weights)
        _modular_cell_add!(mean,_modular_phase_slice(x,a),w)
    end
    return (;mean...,x.U,x.mu)
end

# Среднее заполнение при сохранении Γ. Малую долю считаем по
# собственному числителю. При пустой опоре оставляем обе линии нулевыми.
function _modular_phase_fixed!(x,mean)
    for a in eachindex(x.nodes)
        u = _modular_phase_slice(x,a)
        for i in eachindex(mean.n,mean.p)
            l,r = mean.n[i],mean.p[i]
            w = u.n[i]+u.p[i]
            iszero(w) && continue
            l+r>0 || error("непредставимый интеграл ширины")
            small = w*(min(l,r)/(l+r))
            large = w-small
            # Если w-small ровно на границе округления, обратная
            # сумма может округлиться к соседу w. Достаточно сдвинуть
            # малую долю на один её шаг к w-large. Само вычитание
            # w-large потеряло бы значимые цифры слабой линии.
            total = small+large
            if total!=w
                small = total>w ? prevfloat(small) : nextfloat(small)
            end
            small+large==w && min(small,large)>=0 ||
                error("не воспроизведена ширина на фазе")
            u.n[i],u.p[i] = l<r ? (small,large) : (large,small)
        end
    end
    other = _modular_phase_mean(x)
    for (A,B) in ((mean.n,other.n),(mean.p,other.p))
        all(i->abs(A[i]-B[i])<=64length(x.nodes)*eps(Float64)*
            max(A[i],B[i],floatmin(Float64)),eachindex(A,B)) ||
            error("изменился интеграл инжекции при фиксированной ширине")
    end
    return x
end

"""
    linked_modular_phase_control(q,x;transfer=:fixed_width)

Независимая копия одной и той же пары. `:resolved` оставляет её
без изменений, `:mean` повторяет средние инжекции, `:fixed_width`
оставляет Γ каждого узла и усредняет только заполнение с весом Γ.
В последнем случае оба интеграла в каждой ячейке сохраняются.
Потенциал U и μ общие и не корректируются.
"""
function linked_modular_phase_control(q,x;transfer::Symbol=:fixed_width)
    transfer in (:resolved,:mean,:fixed_width) || throw(ArgumentError("неизвестная передача фаз"))
    _modular_phase_input(q,x)
    result = deepcopy(x)
    transfer===:resolved && return result
    mean = _modular_phase_mean(x)
    transfer===:fixed_width && return _modular_phase_fixed!(result,mean)
    result.n .= mean.n
    result.p .= mean.p
    return result
end

function _modular_phase_mass(op,G)
    mass = zeros(ComplexF64,op.nz,op.nz,op.nk)
    for k in 1:op.nk, e in 1:op.ne
        g = view(G,:,:,e,k)
        @views mass[:,:,k] .+= (im*op.step/(2π)) .* (g .- g')
    end
    return mass
end

function _modular_phase_row(q,x,out,data,a,check_pairs;grouped_la=false)
    phase,weight = x.nodes[a],x.weights[a]
    u,v = _modular_phase_slice(x,a),_modular_phase_slice(out,a)
    row = _modular_cell_diagonal_node(q,u,data,phase,weight,check_pairs;
        capture=v,grouped_la,channel_collisions=true)
    _modular_diagonal_positive(v.n)
    _modular_diagonal_positive(v.p)
    err = _modular_pair_errors(q.op,u,v)
    # Для диагональных источников в норме Фробениуса достаточно
    # одного столбца. Кинетики сравниваются как полные матрицы.
    columns(z) = (;_modular_cell_node_columns(z)...,z.mu)
    check = _modular_linear_check(_modular_cell_problem(q,phase),columns(u),columns(v),data)
    psd = _modular_minimum((data.L,data.P),q.workers)
    all(isfinite,err) && all(isfinite,check) && all(isfinite,psd) ||
        error("нечисловая проверка внутри ячейки")
    return (;row...,err...,check...,psd...)
end

function _modular_phase_sweep(q,x,sigma,check_pairs;defer=false,grouped_la=false)
    (;nz,ne,nk) = q.op
    out = (;x...,n=similar(x.n),p=similar(x.p))
    L,P = similar(x.n),similar(x.p)
    face_current = Array{Float64}(undef,nz+1,ne,nk,length(x.nodes))
    rows = NamedTuple[]
    total = nothing
    for (a,phase) in enumerate(x.nodes)
        u = _modular_phase_slice(x,a)
        data = _modular_cell_diagonal_green(q,u,phase;sigma=selectdim(sigma,4,a))
        row = defer ? _modular_overlap_observation(q,x,u,data,a) :
            _modular_phase_row(q,x,out,data,a,check_pairs;grouped_la)
        push!(rows,row)
        isnothing(total) && (total=map(zero,data))
        _modular_cell_add!(total,data,row.weight)
        copyto!(selectdim(face_current,4,a),data.face_current)
        @inbounds for k in 1:nk, e in 1:ne, i in 1:nz
            L[i,e,k,a] = real(data.L[i,i,e,k])
            P[i,e,k,a] = real(data.P[i,i,e,k])
        end
    end
    band = q.pad+1:q.pad+ne
    kinetics = (;L,P,face_current,sigma=sigma[:,band,:,:])
    return (;out,total,rows,kinetics)
end

function _modular_phase_checks(q,m,rows,energy)
    # У среднего в нуле нет единого скалярного множителя Ферми.
    # Его КМС в центре нельзя использовать как проверку этой постановки.
    worst(k) = maximum(r->r[k],rows)
    thermal = iszero(q.line.shift) ? (;kms=worst(:kms)) : NamedTuple()
    metrics = (;m...,jump=max(m.jump,worst(:jump)),thermal...,
        psd=min(m.psd,minimum(r->r.psd,rows)),
        psd_relative=min(m.psd_relative,minimum(r->r.psd_relative,rows)))
    failures = linked_modular_failures(metrics,q.line.shift)
    for k in (:wn,:wp,:width)
        worst(k)<=1e-8 || push!(failures,Symbol(:phase_,k))
    end
    append!(failures,_modular_cell_balance_failures(energy))
    return (;metrics,failures,jump_mixed=metrics.jump,phase_audit_metric=:ring_phase_weighted)
end

"""
    linked_modular_phase_step(q,x;transfer=:resolved,check_pairs=false,overlap=nothing,grouped_la=false)

Свободная подстановка при неизменном μ на одной положительной мере.
На каждой фазе решается цепь с общей дисперсией. Обе инжекции
пересобираются до усреднения. Один U из интегрального профиля.
Варианты `:mean` и `:fixed_width` меняют только передаваемую пару
`fresh`, оставляя измерения на текущем шаге общими.

`data` хранит средние матрицы, `mass` — интеграл i(G−G†) dE/(2π)
в окне по кольцам. Для независимого чтения `kinetics` содержит диагонали
L,P в 1/E₀ и Σᴿ в E₀ на исходной полосе (z,E,k,фаза), а также токи
на всех гранях до умножения на меру и шкалу. Мощности по средним
в `moments.balance` и `channels`, по произведениям до усреднения
в `energy.balance` и `energy.powers`, в Вт/см². В `metrics` нормы
инжекций для средних, в `rows` на отдельных фазах. `failures` учитывает
обе проверки. Внешняя масса, точность меры и рестарт проверяются отдельно.
`jump_mixed` (также `metrics.jump`) берёт худшую невязку со знаменателем
max(‖A‖,1) как по средним, так и по отдельным фазам. Контроль `phase_audit`
использует веса колец и фаз (`phase_audit_metric=:ring_phase_weighted`).
Для `overlap` из [`linked_modular_phase_overlap`](@ref) обязателен
`check_pairs=true`. Сравниваются мощности по произведениям до и после
усреднения. Парный контроль проверяет реальный обмен между интервалами.
При `grouped_la=true` одинаковое ядро LA выносится за сумму по кольцам
как в двух инжекциях, так и в независимых встречных потоках.
При `grouped_la=false` сохраняется прямой перебор пар.
"""
function linked_modular_phase_step(q,x;transfer::Symbol=:resolved,check_pairs::Bool=false,overlap=nothing,grouped_la::Bool=false)
    transfer in (:resolved,:mean,:fixed_width) || throw(ArgumentError("неизвестная передача фаз"))
    grouped_la && (!check_pairs || q.op.other_groups!=1) &&
        throw(ArgumentError("сумма по кольцам LA требует одну группу и контроль пар"))
    if !isnothing(overlap)
        transfer===:resolved && check_pairs ||
            throw(ArgumentError("перекрытие LA требует обе линии и контроль пар"))
        return _modular_overlap_step(q,x,overlap;grouped_la)
    end
    sigma = linked_modular_phase_sigma(q,x)
    (;out,total,rows,kinetics) = _modular_phase_sweep(q,x,sigma,check_pairs;grouped_la)
    energy = _modular_cell_energy(rows,q.op.channels)
    mean = _modular_expand(_modular_phase_mean(x))
    result = _modular_complete_step(q,mean,total;audit=true,check_pairs)
    # Независимый контроль K⟨L,P⟩=⟨K(L,P)⟩ на тех же весах и сдвигах.
    linear = _modular_phase_ratios(_modular_phase_mean(out),_modular_compact(q,result.fresh),q.op.wk)
    resolved = (;out...,U=result.fresh.U,nodes=copy(x.nodes),weights=copy(x.weights),
        bounds=copy(x.bounds))
    fresh = transfer===:resolved ? resolved : linked_modular_phase_control(q,resolved;transfer)
    checks = _modular_phase_checks(q,result.metrics,rows,energy)
    mass = _modular_phase_mass(q.op,total.G)
    phase_audit = _modular_phase_audit(q,x,fresh)
    return (;result...,used=x,fresh,rows,energy,linear,checks...,kinetics,mass,transfer,phase_audit)
end
