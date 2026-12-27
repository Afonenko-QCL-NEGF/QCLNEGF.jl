export linked_modular_iterate, linked_modular_failures

function _modular_reoccupy!(op,n,p,mu)
    for e in 1:op.ne
        f,b = _thermal_pair(op.en[e],mu,op.kT)
        for k in 1:op.nk, j in 1:op.nz, i in 1:op.nz
            w = n[i,j,e,k]+p[i,j,e,k]
            n[i,j,e,k],p[i,j,e,k] = f*w,b*w
        end
    end
    return nothing
end

# На тепловой подготовке отклик на μ измеряется при фиксированной Γ.
# L+P после двух независимых обращений положительна даже там, где
# сложение G и −G† приводит к потере значащих цифр.
function _modular_thermal(q,x)
    iszero(q.line.shift) || throw(ArgumentError("тепловой корень допустим только при нуле"))
    (;op,units,el,workers) = q
    (;L,P) = _modular_response(q,x)
    spectrum = zeros(op.ne)
    for k in 1:op.nk
        factor = units.spin*op.wk[k]*op.step/(2π)
        for e in 1:op.ne, j in 1:op.nz
            spectrum[e] += factor*real(L[j,j,e,k]+P[j,j,e,k])
        end
    end
    mu,_ = _thermal_number(op.en,spectrum,op.kT,units.target_dimless)
    _modular_reoccupy!(op,L,P,mu)
    profile = _modular_charge(q,L)
    abs(sum(profile)-1.)<=1e-10 || error("не воспроизведено тепловое число")
    U,g = _field_poisson(el,x.U,units.target_dimless,profile)
    src = linked_modular_scatter(op,L,P;workers,channels=false)
    fresh = (;src.n,src.p,U,mu)
    err = _modular_pair_errors(op,x,fresh)
    m = (;I=sum(profile),err...,rP=g.r_P,dU=g.delta_U,mean=g.mean,dmu=abs(mu-x.mu))
    return fresh,m
end

# Полевое приготовление работает без подбора μ. Для коррекции числа
# переносим долю одной кинетики в другую с сохранением ширины на каждом
# узле. Убывающий хвост для дефицита определяется Ферми-функцией из нуля.
# Ответ на это направление вычисляется на той же замороженной Γ.
function _modular_charge_trial(q,x;extend=false)
    (;op,line,units,el,workers) = q
    iszero(line.shift) && throw(ArgumentError("полевой перенос задан при нуле"))
    _modular_validate_state(q,x)
    sigma = linked_modular_sigma(x.n,x.p;pad=q.pad,workers,max_bytes=q.max_bytes)
    data = linked_modular_green(line,x.U,sigma,x.n,x.p)
    before = sum(_modular_charge(q,data.L))
    amount,extension = 0.,0.
    if abs(before-1.)>1e-14
        if before>1.
            amount = (before-1.)/before
            data.P .+= amount .* data.L
            data.L ./= before
        else
            n,p = similar(x.n),copy(x.p)
            for e in 1:op.ne
                f,b = _thermal_pair(op.en[e],x.mu,op.kT)
                @views n[:,:,e,:] .= f .* p[:,:,e,:]
                @views p[:,:,e,:] .*= b
            end
            # Один и тот же Gᴿ. Первое решение даёт только направление
            # добавления, второе сохраняет малую незаполненную долю.
            full = linked_modular_green(line,x.U,sigma,n,p)
            response = sum(_modular_charge(q,full.L))
            if response>0 && 1. - before<=response*(1+1e-12)
                amount = -min(1.,(1. - before)/response)
                data.L .+= (-amount) .* full.L
                data.P .= (1+amount) .* data.P .+ (-amount) .* full.P
            else
                extend || throw(ArgumentError("теплового направления недостаточно для заряда"))
                # Полностью занять f p, затем долю оставшегося (1−f)p.
                # Это направление сохраняет Γ и использует обе уже
                # вычисленные кинетики. Приёмка всегда без переноса.
                capacity = sum(_modular_charge(q,full.P))
                shortage = 1. - before - response
                capacity>0 && 0<shortage<=capacity*(1+1e-12) ||
                    throw(ArgumentError("полного спектра недостаточно для заряда"))
                amount,extension = -1.,min(1.,shortage/capacity)
                data.L .+= full.L .+ extension .* full.P
                data.P .= (1-extension) .* full.P
            end
        end
    end
    profile = _modular_charge(q,data.L)
    abs(sum(profile)-1.)<=1e-10 || error("не воспроизведена проба коррекции числа")
    U,g = _field_poisson(el,x.U,units.target_dimless,profile)
    src = linked_modular_scatter(op,data.L,data.P;workers,channels=false)
    fresh = (;src.n,src.p,U,x.mu)
    err = _modular_pair_errors(op,x,fresh)
    return fresh,(;I=before,after=sum(profile),amount,extension,err...,rP=g.r_P,dU=g.delta_U,mean=g.mean)
end

# В метрике Андерсона участвуют Γ и обе инжекции. Дополнительная
# независимая верхняя линия здесь отсутствует. Γ в следующем шаге
# всегда заново берётся из фактически выбранных n и p.
_modular_mix_state(x) = (;r=x.n+x.p,x.n,x.p,h=ComplexF64[],x.U)

function _modular_trial(q,x,y,history,blend,thermal)
    depth = q.storage.history
    if depth<2
        mix(a,b) = (1-blend).*a.+blend.*b
        z = (;n=mix(x.n,y.n),p=mix(x.p,y.p),U=mix(x.U,y.U),y.mu)
        info = (;peak=1.,coeff=[1.],clipped=0,amount=0.)
    else
        X,Y = _modular_mix_state(x),_modular_mix_state(y)
        isnothing(history) && (history=_field_history(X))
        trial,info = _field_trial!(history,X,Y,q.workers;depth,blend)
        z = (;trial.n,trial.p,trial.U,y.mu)
    end
    thermal && _modular_reoccupy!(q.op,z.n,z.p,z.mu)
    return z,history,info
end

"""
    linked_modular_failures(metrics, shift)

Нарушения в измеренном свободном шаге. Отдельно проверяются число, пара,
уравнение Пуассона, знак спектра, тепловая связь при нуле, шов, локальный
баланс, мощность и отклонение спектра на окне. Пустой список сам по себе
не гарантирует сходимости сеток, полноты спектра или повторяемости точки.
"""
function linked_modular_failures(m,shift)
    failed = Symbol[]
    function check(name,x,limit)
        isfinite(x) && x<=limit || push!(failed,name)
    end
    check(:direct_number,abs(m.I-1.),1.e-10)
    check(:poisson,m.rP,1.e-9)
    check(:mean,abs(m.mean),1.e-10)
    check(:dU,m.dU,1.e-7)
    for key in (:wn,:wp,:width,:dyson)
        check(key,m[key],1.e-8)
    end
    check(:psd,-m.psd_relative,1.e-10)
    check(:jump,m.jump,1.e-10)
    iszero(shift) && check(:kms,m.kms,1.e-10)
    for key in (:spread,:seam_L1,:continuity_L1,:collision_used,:collision_fresh,:continuity_max)
        check(key,abs(m[key]),.05)
    end
    for key in (:field_plus_used,:field_plus_fresh,:energy_continuity,:seam_power)
        check(key,abs(m[key]),5.e-5)
    end
    check(:window,m.window,1.e-3)
    return failed
end

function _modular_preready(m)
    return max(m.wn,m.wp,m.width,m.dU,m.rP,abs(m.I-1),get(m,:dmu,0.))<=1.e-11
end

"""
    linked_modular_iterate(q,start; prepare=:none,steps=0,free=1,blend=0.5,
        check_pairs=false,observe=identity,save_step=nothing)

Подготовка с последующими полностью свободными подстановками.
`:thermal` находит μ только при нуле. `:damped` смешивает два выхода
и потенциал. `:charge` в поле проверяет перенос заполнения при фиксированной
ширине. `:transfer` при нехватке теплового направления дополнительно
переносит долю остальных незанятых источников. Параметр `extension`
показывает эту долю даже при неудачном начальном приближении.
Все полевые стратегии сохраняют μ. При заданной глубине истории
от двух шагов применяется метод Андерсона с регистрацией коррекции знака.
`:none` требует нуля подготовительных шагов. `save_step(i,result)` получает
каждый свободный шаг до перехода к следующему. Данные не должны изменяться
обработчиком. Число шагов и все поправки видны в истории.
"""
function linked_modular_iterate(q,start;prepare::Symbol=:none,steps::Int=0,free::Int=1,
        blend::Float64=.5,check_pairs::Bool=false,observe=identity,save_step=nothing)
    prepare in (:none,:thermal,:damped,:charge,:transfer) && (prepare===:none)==iszero(steps) &&
        0<=steps<=1049 && 1<=free<=1050-steps && 0<blend<=1 &&
        (prepare!==:thermal || iszero(q.line.shift)) &&
        (!(prepare in (:charge,:transfer)) || !iszero(q.line.shift)) ||
        throw(ArgumentError("неверный план подготовки или свободной серии"))
    _modular_validate_state(q,start)
    records,checks = NamedTuple[],NamedTuple[]
    x,history = start,nothing
    for i in 1:steps
        if prepare===:thermal
            y,m = _modular_thermal(q,x)
        elseif prepare in (:charge,:transfer)
            y,m = _modular_charge_trial(q,x;extend=prepare===:transfer)
        else
            step = linked_modular_step(q,x;audit=false)
            y,m = step.fresh,step.metrics
        end
        x,history,info = _modular_trial(q,x,y,history,blend,prepare===:thermal)
        row = (;step=i,mode=prepare,metrics=m,mu=x.mu,mixing=info)
        push!(records,row)
        observe(row)
        _modular_preready(m) && break
    end
    history = nothing
    result = nothing
    tail = 0
    for i in 1:free
        result = linked_modular_step(q,x;check_pairs)
        failures = linked_modular_failures(result.metrics,q.line.shift)
        tail = isempty(failures) ? tail+1 : 0
        row = (;step=length(records)+i,mode=:free,metrics=result.metrics,
            mu=x.mu,failures,tail,current=copy(result.moments.current),profile=copy(result.profile))
        push!(checks,row)
        observe(row)
        isnothing(save_step) || save_step(i,result)
        x = result.fresh
    end
    return (;result,preparation=records,checks,tail,steps=length(records)+free)
end
