# Расстояние до условий свободного режима. Шкала 10⁻⁸ соответствует
# отдельно 10⁻¹⁰ для листа, 10⁻⁹ для Пуассона и 10⁻⁷ для шага U.
function _field_score(state)
    (;transfer,gauss,errors) = state
    return max(maximum(values(errors)),100abs(transfer.before),10gauss.r_P,
        100abs(gauss.mean),.1gauss.delta_U)
end

# Только решение уравнений на выбранной сетке. Спектральная сумма
# и согласие независимых интегралов проверяются отдельно.
function _field_numerical(state)
    (;charge,transfer,check) = state
    isnothing(check) && return false
    return iszero(transfer.amount) && _field_score(state)<=1e-8 &&
        abs(charge.number-1)<=1e-10 && max(check.r_K_n,check.r_K_p,check.r_identity)<=1e-8 &&
        minimum(check.minimum_psd)>=-1e-10
end

function _field_balances(b)
    particles = max(b.spread,b.seam_L1,b.continuity_L1,abs(b.collision_used),
        abs(b.collision_fresh))<=.05
    energy = max(abs(b.energy_continuity),abs(b.seam_power),abs(b.field_plus_used),
        abs(b.field_plus_fresh))<=5e-5
    return (;particles,energy)
end

_field_equations(state) = _field_numerical(state) && all(_field_balances(state.currents.balance))

function _field_record(state,step,mode,free_count,prediction;halving=nothing)
    (;charge,transfer,gauss,currents,errors,check,jump_error) = state
    row = (;step,mode,free_count,errors...,jump_error,
        before=transfer.before,amount=transfer.amount,charge.number,
        charge.direct_number,charge.direct_difference,gauss...,current=first(currents.current),
        flux=first(currents.flux),currents.balance...,check,prediction,state.boundary)
    if hasproperty(transfer,:thermal_response)
        occupied_transfer = (;transfer.response,transfer.thermal_response)
        row = (;row...,occupied_transfer)
    end
    return isnothing(halving) ? row : (;row...,halving)
end

function _field_preconditioner(ctx,state;joint=false,radial=nothing,previous=nothing)
    reuse = isnothing(radial) || isnothing(previous) ? nothing : previous.kinetic
    model = if isnothing(radial)
        _field_kinetic_matrix(ctx,state,_field_transfer(ctx,state.used))
    else
        _field_ring_band(ctx,state,radial,reuse)
    end
    # У разобщённых групп может быть несколько независимых нулей.
    # Вырождение дополнительной производной не меняет прямое уравнение.
    kinetic = try
        _field_factor(ctx,model;storage=isnothing(reuse) ? nothing : reuse.B)
    catch err
        _field_singular(err) || rethrow()
        nothing
    end
    spectral = joint || isnothing(kinetic) ? nothing : _field_spectral_factor(ctx,state)
    return (;kinetic,spectral)
end

function _field_check_input(ctx,X)
    (;p,w) = ctx
    length(X.U)==p.nz && all(isfinite,X.U) || throw(ArgumentError("неверный потенциал"))
    for v in (X.r,X.n,X.p,X.h)
        size(v)==(p.r,p.r,length(w.centre),p.nk) || throw(DimensionMismatch("матрица поля"))
        all(isfinite,v) || throw(ArgumentError("нечисловая матрица поля"))
    end
    for v in (X.r,X.n,X.p), k in 1:p.nk, e in eachindex(w.centre)
        a = view(v,:,:,e,k)
        norm(a-a')<=1e-11*max(1.,norm(a)) || throw(ArgumentError("источник не эрмитов"))
    end
    minimum(_field_positivity((X.n,X.p),ctx.workers))>=-1e-10 ||
        throw(ArgumentError("отрицательный источник поля"))
    return nothing
end

# После переноса заряда линейный отклик и прямой ход могут отличаться
# в слабых хвостах n,p. На границе подготовки строим выход от тех же
# матриц, которые читает рестарт. В журнале оставляем фактический перенос.
function _field_checkpoint_map(ctx,used,transfer,electrostatics,previous,radial)
    direct = _field_map(ctx,used,electrostatics;fit=false,previous,audit=false,radial)
    abs(direct.charge.number-1)<=1e-11 || error("нарушена нейтральность перед свободным ходом")
    return (;direct...,transfer)
end

# Проба принадлежит _field_trial!, её буферы не используются в истории.
# Оба конца допустимы по положительности n и p. Проверяем всю новую карту,
# поскольку между пробами меняются Γ, дисперсия и потенциал.
function _field_retry!(solve,trial,anchor)
    rejected = NamedTuple[]
    while true
        state = try
            solve(trial)
        catch err
            err isa _FieldTransferRange && length(rejected)<8 || rethrow()
            push!(rejected,(;err.before,err.thermal_response,err.occupied))
            for key in (:r,:n,:p,:h,:U)
                a,b = trial[key],anchor[key]
                a .= .5 .* a .+ .5 .* b
            end
            continue
        end
        halving = isempty(rejected) ? nothing : (;fraction=ldexp(1.,-length(rejected)),rejected)
        return state,halving
    end
end

function _field_iterate(ctx,X,electrostatics,steps;resume=false,free_steps=8,observe=identity,
        checkpoint=identity,window=nothing,free_state=nothing,free_record=nothing,first_map=nothing,radial=nothing)
    steps isa Int && steps>=1 && free_steps isa Int && free_steps>=8 || throw(ArgumentError("неверное число шагов поля"))
    _field_check_input(ctx,X)
    previous = nothing
    anchor = nothing
    mixing = pre = kernel = nothing
    refreshed = 0
    prepared = resume ? X : nothing
    free = resume
    free_count = numerical = 0
    history = NamedTuple[]
    # В начале не фиксируем производную на тепловых пустых плечах.
    # На всём пути измеряем исходное отображение до обеих поправок.
    for step in 1:steps
        replay = resume && step==1
        mode = replay ? :replay : free ? :free : :prepare
        halving = nothing
        if !free && step>1
            state,halving = _field_retry!(X,anchor) do trial
                _field_map(ctx,trial,electrostatics;fit=true,previous,audit=false,radial)
            end
            anchor = nothing
            isnothing(halving) || (mixing = nothing)
        else
            state = _field_map(ctx,X,electrostatics;fit=!free,previous,audit=free && !replay,
                radial,window=mode===:free ? window : nothing,first_map=step==1 ? first_map : nothing)
        end
        score = _field_score(state)
        if !free && step<steps && score<2e-10 && !iszero(state.transfer.amount)
            (;used,transfer) = state
            state = nothing
            state = _field_checkpoint_map(ctx,used,transfer,electrostatics,previous,radial)
            score = _field_score(state)
        end
        isfinite(score) || error("нечисловая невязка поля")
        pass = mode===:free && _field_equations(state)
        free_count = pass ? free_count+1 : 0
        # Даже при отказе баланса прослеживаем весь свободный участок,
        # чтобы отличить дрейф решения от дефекта наблюдаемой величины.
        numerical = mode===:free && _field_numerical(state) ? numerical+1 : 0
        drift = mode===:free && iszero(numerical)
        stop = numerical>=free_steps || step==steps || drift
        if mode===:free && !isnothing(free_state)
            free_state(step,state.used,stop)
        end
        if mode===:free && !isnothing(free_record)
            free_record(step,state,stop)
        end
        prediction = nothing
        if !stop
            if free || score<2e-10
                if !free
                    prepared = state.used
                    checkpoint(prepared)
                    pre = mixing = kernel = nothing
                    free = true
                end
                X = state.fresh
            else
                Y = state.fresh
                quality = blocks = nothing
                entry_peak = nothing
                peak = 0.
                refresh = false
                if step>10
                    entering = isnothing(kernel) && _field_joint(state.errors,history)
                    if entering
                        kernel = _field_elastic_kernel(ctx)
                    end
                    joint = !isnothing(kernel)
                    refresh = entering || isnothing(pre) || step-refreshed>=(joint ? 16 : 64)
                    if refresh
                        mixing = nothing
                        pre = _field_preconditioner(ctx,state;joint,radial,previous=pre)
                        refreshed = step
                    end
                    (;Y,quality,peak,blocks) = _field_propose(ctx,state,pre,kernel)
                    if !joint && (haskey(quality,:skipped) || _field_full_transfer(quality))
                        if _field_full_transfer(quality)
                            entry_peak = quality.peak
                        end
                        kernel = _field_elastic_kernel(ctx)
                        mixing = nothing
                        refresh || (pre = _field_preconditioner(ctx,state;joint=true,radial,previous=pre))
                        refresh = true
                        refreshed = step
                        (;Y,quality,peak,blocks) = _field_propose(ctx,state,pre,kernel)
                    end
                end
                joint = !isnothing(kernel)
                isnothing(mixing) && (mixing = _field_history(state.used))
                X,stats = _field_trial!(mixing,state.used,Y,ctx.workers;blend=joint ? .65 : .75)
                prediction = (;refresh,quality,spectral=peak,stats...,joint,blocks)
                if !isnothing(entry_peak)
                    prediction = (;prediction...,entry_peak)
                end
            end
        end
        row = _field_record(state,step,mode,free_count,prediction;halving)
        push!(history,row)
        observe(row)
        if stop
            status = free_count>=free_steps ? :stationary : drift ? :drift :
                numerical>=free_steps ? :unbalanced : :budget
            return (;status,free_count,prepared,history,state)
        end
        previous = state.data
        anchor = free ? nothing : state.used
    end
end
