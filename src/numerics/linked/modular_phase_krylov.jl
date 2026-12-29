# Прямой отклик на фактически полученном кандидате. :damped здесь
# означает F до смешивания, без правки числа, потоков и заполнения.
# Для I(F(x)) нужны обе кинетики, но не второй выход рассеяния.
function _modular_phase_raw(q,x,fft;overlap=nothing)
    y,m = _modular_phase_prepare_map(q,x,:damped,fft;overlap)
    data = _modular_phase_response(q,y,_modular_phase_sigma(q,y,fft))
    D = sum(_modular_phase_profile(q,data.L,y.weights))-m.I
    isfinite(D) || error("нечисловой дрейф заряда")
    residual = _modular_phase_audit(q,x,y).residual
    return (;y,m,Q=m.I-1.,D,residual)
end

# Один сдвиг заполнения во всей мере. Такое умножение избегает
# переполнения n*p и сохраняет малую из двух линий при большой Γ.
function _modular_phase_filling(x)
    h = similar(x.n)
    for i in eachindex(h)
        a,b = minmax(x.n[i],x.p[i])
        h[i] = iszero(b) ? 0. : a*(b/(a+b))
    end
    return (;n=h,p=-h,U=zero(x.U))
end

_modular_charge_mean(q,U) = dot(q.op.widths,U)/sum(q.op.widths)

# Векторы Крылова строим в замороженной метрике W. Только вход действия
# проецируем по калибровке U и числу, все строки выхода остаются в задаче.
function _modular_charge_unpack(q,metric,z)
    v = _modular_newton_unpack(metric,z)
    v.U .-= _modular_charge_mean(q,v.U)
    return v
end

function _modular_charge_difference(metric,y,x)
    v = (;n=y.n.-x.n,p=y.p.-x.p,U=y.U.-x.U)
    return _modular_newton_pack(metric,v)
end

# b=W[r+αAu], A=F′−Id. action(v) возвращает WA(v−u DI[v]/DI[u])
# и коэффициент удалённого направления. Арнольди в полном пространстве,
# без хранения вторых копий A V. Ранг относится только к малой задаче.
function _modular_charge_arnoldi(action,b;dim=3,drift=nothing)
    beta = norm(b)
    if beta<=eps() || !isfinite(beta)
        return nothing,(;rank=0,columns=0,reason=:zero_rhs)
    end
    V = [b./beta]
    H = zeros(dim+1,dim)
    t = zeros(dim)
    for j in 1:dim
        z,t[j] = action(V[j])
        start = norm(z)
        for pass in 1:2, i in 1:j
            c = dot(V[i],z)
            H[i,j] += c
            axpy!(-c,V[i],z)
        end
        h = norm(z)
        isfinite(start) && isfinite(h) && isfinite(t[j]) ||
            error("нечисловая колонка ограниченной задачи")
        H[j+1,j] = h
        if j==dim || h<=64eps()*max(1.,start)
            M = H[1:j+1,1:j]
            f = svd(M)
            limit = sqrt(eps())*max(1.,first(f.S))
            r = count(>(limit),f.S)
            info = (;rank=r,columns=j,smin=last(f.S),smax=first(f.S))
            if isnothing(drift)
                r==j || return nothing,(;info...,reason=:rank_deficient)
                c = f \ [-beta; zeros(j)]
                info = (;info...,linear_minimum=norm(M*c+[beta; zeros(j)]))
            else
                slack = _modular_drift_column(drift.Au,drift.DIu,V,z,h)
                c,fit = _modular_drift_fit(M,f,beta,r,limit,drift,slack)
                info = (;info...,fit...)
            end
            if !isnothing(c)
                step = zero(b)
                for i in 1:j
                    axpy!(c[i],V[i],step)
                end
            end
            if !isnothing(drift)
                basis = _modular_drift_basis!(V,t,drift.Wu,drift.gauge)
                info = (;info...,basis...)
                isnothing(c) && return nothing,info
                basis.basis_rank==j || return nothing,(;info...,reason=:basis_rank)
            end
            a = dot(c,view(t,1:j))
            return (;step,a),info
        end
        z ./= h
        push!(V,z)
    end
    throw(ArgumentError("пустое пространство Крылова"))
end

# Ограничиваем только часть в ядре DI. Умножение всей поправки на
# укороченный шаг нарушило бы равенство DI δ = −Q. Отсечений n,p нет.
function _modular_charge_fraction(x,u,alpha,v,base,free)
    base<=.1 || return 0.
    t = free>0 ? min(1.,(.1-base)/free) : 1.
    for name in (:n,:p)
        a,b,c = x[name],u[name],v[name]
        for i in eachindex(a,b,c)
            start = a[i]+alpha*b[i]
            start>=0 || return 0.
            if c[i]<0 && start+t*c[i]<0
                t = .99start/(-c[i])
            end
        end
    end
    return t
end

function _modular_charge_krylov(q,x,u,du,alpha,b,metric,action;drift=nothing)
    Au = _modular_charge_difference(metric,du,u)
    axpy!(alpha,Au,b)
    projected = function(z)
        start = time_ns()
        v = _modular_charge_unpack(q,metric,z)
        dv = action(v)
        Av = _modular_charge_difference(metric,dv,v)
        a = dv.I/du.I
        axpy!(-a,Au,Av)
        if !isnothing(drift)
            # DI(F(x)) F′v − DI(x)v с той же проекцией, что у Av.
            dd = drift.second(dv).I-dv.I-a*drift.DDu
            isfinite(dd) || error("нечисловая производная дрейфа")
            push!(drift.drift_columns,dd)
            push!(drift.column_seconds,(time_ns()-start)*1.e-9)
        end
        return Av,a
    end
    if isnothing(drift)
        p,info = _modular_charge_arnoldi(projected,b)
    else
        data = (;drift...,Au,DIu=du.I,gauge=normalize(metric.U))
        p,info = _modular_charge_arnoldi(projected,b;dim=_MODULAR_DRIFT_PLAN.max_columns,drift=data)
    end
    isnothing(p) && return nothing,info
    v = _modular_charge_unpack(q,metric,p.step)
    v.n .-= p.a.*u.n
    v.p .-= p.a.*u.p
    return v,info
end

# Повторное действие на собранном δ проверяет проектор числа и запас
# до переключения ветви Γ. Второе действие нужно в F(x), а не в x.
function _modular_charge_prediction(x,raw,delta,metric,action,drift)
    d = action(delta)
    a = drift(raw.y,d)
    DD = a.I-d.I
    b = _modular_charge_difference(metric,raw.y,x)
    b .+= _modular_charge_difference(metric,d,delta)
    # Обратный радиус равен нулю для постоянной ветви. Для почти
    # нулевого запаса достаточно отметить выход из допустимой области.
    radius = min(d.limiter.radius,a.limiter.radius)
    info = (;DI=d.I,DD,predicted_Q=raw.Q+d.I,predicted_D=raw.D+DD,
        predicted_residual=norm(b),branch_inverse=inv(max(radius,floatmin(Float64))))
    return b,info
end

function _modular_charge_verdict(raw,trial,info)
    # Не принимать скалярное попадание, увеличение дрейфа, потерю
    # ранее достигнутой точности или расхождение с касательной.
    scale = max(raw.residual,info.predicted_residual)
    floor = 1.e-12
    info.vector_error<=floor+.1scale &&
        abs(trial.Q-info.predicted_Q)<=floor+.1abs(raw.Q) &&
        abs(trial.D-info.predicted_D)<=floor+.1max(abs(raw.D),abs(info.DD)) ||
        return :prediction_mismatch
    info.trial_frozen<=max(1.e-11,raw.residual) || return :residual_growth
    return _modular_phase_constraint_verdict(raw,trial)
end

# Подготовка в поле, не критерий физического допуска. Отказ возвращает
# исходный смешанный вход и его прямой ответ. При сравнении замораживаем
# W в исходном x, а готовность измеряем заново на принятом состоянии.
function _modular_phase_charge_trial(q,x,method,fft;overlap=nothing)
    method in (:krylov,:drift_krylov,:filling) && !iszero(q.line.shift) ||
        throw(ArgumentError("нужна проба :filling, :krylov или :drift_krylov в поле"))
    constrained = method===:drift_krylov
    states = constrained ? 18 : 16
    need = _modular_phase_tangent_budget(q,x,overlap)+states*big(2sizeof(x.n)+sizeof(x.U))
    need<=q.max_bytes || throw(ArgumentError("для ограниченной задачи нужно $need байт"))
    calls = Ref(0)
    direct = Ref(0)
    function evaluate(z)
        direct[] += 1
        return _modular_phase_raw(q,z,fft;overlap)
    end
    initial = evaluate(x)
    function action(v)
        calls[] += 1
        d = linked_modular_phase_tangent(q,x,v;overlap)
        # Не удерживать L, P, Σ и профиль при построении базиса.
        return (;d.n,d.p,d.U,d.I,d.limiter)
    end
    function drift(y,v)
        calls[] += 1
        a = _modular_phase_response_tangent(q,y,v,overlap)
        return (;a.I,a.limiter)
    end
    log = (;initial_Q=initial.Q,initial_D=initial.D,initial_residual=initial.residual,
        gauge=_modular_charge_mean(q,x.U))
    function result(reason,info,state=x,raw=initial)
        fields = (;info...,tangent_calls=calls[],raw_calls=direct[],reason,accepted=reason===:accepted)
        return (;state,raw,info=fields)
    end
    abs(log.gauge)<=1.e-11 || return result(:gauge,log)
    u = _modular_phase_filling(x)
    metric = _modular_newton_metric(q,x,initial.y)
    try
        start = time_ns()
        du = action(u)
        log = (;log...,DIu=du.I)
        du.I>256eps()*max(1.,initial.m.I) || return result(:charge_rank,log)
        alpha = -initial.Q/du.I
        Wu = _modular_newton_pack(metric,u)
        base = abs(alpha)*norm(Wu)
        isfinite(base) && isfinite(alpha) || return result(:unreachable,log)
        log = (;log...,alpha,base)
        base<=.1 || return result(:step_limit,log)
        if method===:krylov || constrained
            data = nothing
            if constrained
                second = v->drift(initial.y,v)
                DDu = second(du).I-du.I
                drift_offset = initial.D+alpha*DDu
                isfinite(drift_offset) || return result(:nonfinite_prediction,log)
                data = (;second,DDu,Wu,drift_offset,R0=initial.residual,drift_columns=Float64[],
                    column_seconds=[(time_ns()-start)*1.e-9])
            end
            b = _modular_charge_difference(metric,initial.y,x)
            v,linear = _modular_charge_krylov(q,x,u,du,alpha,b,metric,action;drift=data)
            log = (;log...,linear...)
            isnothing(v) && return result(linear.reason,log)
            free = norm(_modular_newton_pack(metric,v))
            isfinite(free) || return result(:step_limit,log)
            t = _modular_charge_fraction(x,u,alpha,v,base,free)
            log = (;log...,fraction=t,free)
            t>sqrt(eps()) || return result(:positivity,log)
            delta = (;n=alpha.*u.n.+t.*v.n,p=alpha.*u.p.+t.*v.p,U=t.*v.U)
        else
            delta = (;n=alpha.*u.n,p=alpha.*u.p,u.U)
        end
        if constrained
            step_max_gamma = maximum(i->abs(delta.n[i]+delta.p[i]),eachindex(delta.n,delta.p))
            log = (;log...,step_max_gamma,step_max_U=maximum(abs,delta.U))
        end
        z = (;x...,n=x.n.+delta.n,p=x.p.+delta.p,U=x.U.+delta.U)
        all(i->z.n[i]>=0 && z.p[i]>=0 && isfinite(z.n[i]+z.p[i]),eachindex(z.n,z.p)) ||
            return result(:positivity,log)
        abs(_modular_charge_mean(q,z.U))<=1.e-11 || return result(:gauge,log)
        predicted,forecast = _modular_charge_prediction(x,initial,delta,metric,action,drift)
        all(isfinite,forecast) || return result(:nonfinite_prediction,log)
        log = (;log...,forecast...)
        forecast.branch_inverse<1. || return result(:gamma_branch,log)
        abs(forecast.predicted_Q)<=1.e-12 || return result(:constraint,log)
        trial = evaluate(z)
        measured = _modular_charge_difference(metric,trial.y,z)
        trial_frozen = norm(measured)
        measured .-= predicted
        vector_error = norm(measured)
        isfinite(trial_frozen) && isfinite(vector_error) || return result(:nonfinite_response,log)
        log = (;log...,trial_frozen,trial_Q=trial.Q,trial_D=trial.D,
            trial_residual=trial.residual,vector_error)
        if constrained
            mask_input = _modular_drift_mask_changes(x,z,fft)
            mask_output = _modular_drift_mask_changes(initial.y,trial.y,fft)
            norms(m) = (;m.wn,m.wp,m.width,m.rP,m.dU)
            log = (;log...,mask_input,mask_output,mask_changed=mask_input+mask_output,
                initial_norms=norms(initial.m),trial_norms=norms(trial.m))
            iszero(log.mask_changed) || return result(:mask_change,log)
        end
        reason = _modular_charge_verdict(initial,trial,log)
        return reason===:accepted ? result(reason,log,z,trial) : result(reason,log)
    catch err
        _modular_newton_numerical(err) || rethrow()
        return result(:numerical_failure,(;log...,detail=sprint(showerror,err)))
    end
end
