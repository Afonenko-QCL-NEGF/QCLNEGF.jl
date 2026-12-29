# Сырые числа относятся к входам истории. Столбцы trial уже содержат
# обычную смесь входа и подготовленного отклика. Поэтому равенство на
# коэффициентах даёт только прогноз числа, а не заряд смешанного состояния.
function _modular_phase_constraint(G,numbers)
    m = length(numbers)
    size(G)==(m,m) && m>0 || throw(DimensionMismatch("матрица истории заряда"))
    all(isfinite,numbers) && all(isfinite,G) ||
        throw(ArgumentError("нечисловая история заряда"))
    scale = maximum(abs,numbers)
    lo,hi = extrema(numbers)
    guard = (;numbers,bracketed=lo<=0<=hi,rank=1)
    m>=2 && scale>64eps() || return (;guard...,reason=:charge_rank)
    # Масштаб второй строки не меняет ядро. Без него обусловленность
    # зависела бы от текущего абсолютного уровня нарушения числа.
    A = [ones(m) numbers./scale]'
    f = svd(A;full=true)
    ratio = last(f.S)/first(f.S)
    guard = (;guard...,constraint_rcond=ratio)
    ratio>sqrt(eps()) || return (;guard...,reason=:charge_rank)
    guard = (;guard...,rank=2)
    guard.bracketed || return (;guard...,reason=:same_sign)
    c = f.V[:,1:2]*(f.U[1,:]./f.S)
    if m>2
        # Минимизация в ядре двух равенств. Отказ при потере ранга
        # исходной метрики, без замены её штрафом за нарушение числа.
        s = maximum(abs,G)
        s>0 || return (;guard...,reason=:history_rank)
        B = G./s
        Z = f.V[:,3:end]
        H = Symmetric(Z'*B*Z)
        d = eigvals(H)
        rcond = first(d)/max(1.,last(d))
        guard = (;guard...,projected_rcond=rcond)
        rcond>1.e-12 || return (;guard...,reason=:history_rank)
        c .-= Z*(H\(Z'*B*c))
    end
    all(isfinite,c) || return (;guard...,reason=:coefficients)
    peak = maximum(abs,c)
    peak<=50. || return (;guard...,peak,reason=:coefficients)
    prediction = dot(c,numbers)
    isfinite(prediction) && abs(prediction)<=1.e-12*scale &&
        abs(sum(c)-1.)<=1.e-12 || return (;guard...,reason=:constraint)
    return (;guard...,peak,coeff=c,prediction,reason=:candidate)
end

function _modular_phase_constraint_verdict(base,trial)
    abs(trial.Q)<=max(1.e-11,abs(base.Q)) || return :charge_growth
    abs(trial.D)<=max(1.e-11,abs(base.D)) || return :drift_growth
    trial.residual<=max(1.e-11,base.residual) || return :residual_growth
    # Не терять уже достигнутые пороги свободных уравнений и более
    # узкий внутренний допуск подготовки.
    for (k,limit) in pairs((;wn=1.e-8,wp=1.e-8,width=1.e-8,rP=1.e-9,dU=1.e-7))
        a,b = base.m[k],trial.m[k]
        (a<=1.e-11<b || a<=limit<b) && return :lost_tolerance
    end
    abs(trial.Q)<abs(base.Q) || abs(trial.D)<abs(base.D) ||
        trial.residual<base.residual || return :no_progress
    return :accepted
end

function _modular_phase_constrained(q,x,h,mixing,numbers,fft,overlap)
    # Исходная проба x остаётся в памяти, чтобы при отказе использовать
    # ровно тот же шаг, что для обычного Андерсона на этой истории.
    log = _modular_phase_constraint(h.gram,numbers)
    base = nothing
    raw_calls = 0
    function result(reason,state=x,mix=mixing,raw=base)
        info = (;log...,reason,accepted=reason===:accepted,raw_calls,tangent_calls=0)
        return (;state,mixing=mix,raw,info)
    end
    log.reason===:candidate || return result(log.reason)
    X = _ModularPhaseMix(x,q.workers,nothing)
    z = _field_combination(h,log.coeff,X,q.workers)
    all(a->all(isfinite,a),z) || return result(:nonfinite)
    repair = _modular_clip_diagonal!(z,q.op.nz)
    log = (;log...,repair...)
    iszero(repair.clipped) || return result(:clipped)
    state = (;x...,z...)
    raw_calls += 1
    base = _modular_phase_raw(q,x,fft;overlap)
    log = (;log...,initial_Q=base.Q,initial_D=base.D,initial_residual=base.residual)
    raw_calls += 1
    trial = try
        _modular_phase_raw(q,state,fft;overlap)
    catch err
        _modular_newton_numerical(err) || rethrow()
        log = (;log...,detail=sprint(showerror,err))
        return result(:numerical_failure)
    end
    log = (;log...,trial_Q=trial.Q,trial_D=trial.D,trial_residual=trial.residual,
        prediction_error=trial.Q-log.prediction)
    reason = _modular_phase_constraint_verdict(base,trial)
    reason===:accepted || return result(reason)
    mix = (;log.peak,log.coeff,repair...)
    if hasproperty(mixing,:history_steps)
        mix = (;mix...,mixing.history_steps)
    end
    return result(:accepted,state,mix,trial)
end

_modular_phase_charge_ready(raw) =
    _modular_preready(raw.m) && abs(raw.Q)<=1.e-11 && abs(raw.D)<=1.e-11

function _modular_phase_charge_candidate(q,state,history,mixing,m,records,fft;
        method,step,steps,flux,overlap)
    previous = isempty(records) ? (;attempts=0,applied=0) : last(records).charge
    preready = !flux && _modular_preready(m)
    legacy_stop = method===:anderson && preready
    derivative = method in (:krylov,:drift_krylov,:filling)
    attempted = !flux && (!derivative || step>=steps-1)
    reason = flux ? :flux : attempted ? :accepted : :warmup
    accepted = attempted
    raw = nothing
    raw_calls = tangent_calls = 0
    fields = NamedTuple()
    if attempted && (derivative || method===:constrained)
        if derivative
            trial = _modular_phase_charge_trial(q,state,method,fft;overlap)
        else
            count = length(history.trial)
            ids = get(mixing,:history_steps,step-count+1:step)
            numbers = Float64[(j==step ? m : records[j].metrics).before-1. for j in ids]
            trial = _modular_phase_constrained(q,state,history,mixing,numbers,fft,overlap)
            mixing = trial.mixing
        end
        state,raw,detail = trial.state,trial.raw,trial.info
        reason,accepted = detail.reason,detail.accepted
        raw_calls,tangent_calls = detail.raw_calls,detail.tangent_calls
        fields = (;detail)
    end

    # Проверка при каждом возможном выходе, в том числе по бюджету.
    # Для Крылова и заполнения оставляем ровно два последних места
    # (одно при коротком бюджете), даже если штатная подготовка готова.
    if isnothing(raw) && (step==steps || (preready && !derivative))
        raw = _modular_phase_raw(q,state,fft;overlap)
        raw_calls += 1
    end
    checked = !isnothing(raw)
    ready = checked && _modular_phase_charge_ready(raw)
    exhausted = step==steps && !ready
    if checked
        fields = (;fields...,raw.Q,raw.D,raw.residual,raw.m.wn,raw.m.wp,
            raw.m.width,raw.m.dU,raw.m.rP)
    end
    if method===:metric && !flux
        # Повторный запуск Дайсона не нужен. Следующий before вычислен
        # на том же смешанном входе строго до всех следующих коррекций.
        if !isempty(records) && hasproperty(last(records).mixing,:number_prediction)
            previous_prediction = last(records).mixing.number_prediction
            fields = (;fields...,previous_prediction,
                previous_prediction_error=(m.before-1.)-previous_prediction)
        end
        if checked
            prediction = mixing.number_prediction
            fields = (;fields...,prediction,prediction_error=raw.Q-prediction)
        end
    end
    attempts,applied = previous.attempts+attempted,previous.applied+accepted
    charge = (;method,attempted,accepted,reason,attempts,applied,rejected=attempts-applied,
        raw_calls,tangent_calls,checked,ready,exhausted,legacy_stop,fields...)
    stop = method===:anderson ? legacy_stop : ready
    return (;state,mixing,charge,stop)
end
