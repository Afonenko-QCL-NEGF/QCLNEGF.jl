# Нуль с фиксированным μ. Сравнение верхней линии с опорным контуром
# дополняет независимую проверку её уравнения внутри полной подстановки.
@views function _zero_upper(ctx,state)
    Y = state.data.Y
    r_Y = _matsubara_relative(Y,ctx.Y[:,:,ctx.w.centre,:])
    r_h = _matsubara_relative(state.used.h,ctx.H0)
    reciprocity,minimum_psd = 0.,Inf
    for A in (state.used.h,state.fresh.h,Y), k in axes(A,4), e in axes(A,3)
        B = A[:,:,e,k]
        reciprocity = max(reciprocity,_zero_rel(B,transpose(B)))
        minimum_psd = min(minimum_psd,_zero_psd(im .* (B .- B')))
    end
    return (;r_Y,r_h,reciprocity,minimum_psd)
end

function _zero_integrals(ctx,thermal,state,electrostatics)
    (;charge,used) = state
    (;T,D,I,FA) = charge.zero_measure
    H = vec(charge.by_ring)
    contours = thermal.contour.rules
    upper_L1 = [norm(T-c.report.by_ring,1) for c in contours]
    profile_L1 = [norm(H-c.report.by_ring,1) for c in contours]
    density = vec(sum(reshape(I,ctx.p.nz,ctx.p.nk);dims=2))
    direct = _thermal_gauss(electrostatics,used.U,ctx.p.target_dimless*density)
    return (;T,D,I,FA,upper_L1,profile_L1,correction_L1=norm(D,1),
        contour_difference=norm(T-FA,1),closure_L1=norm((H-I)-(T-FA),1),
        direct_r_P=direct.r_P,direct_neutrality=direct.neutrality)
end

function _zero_reasons(s,step,b,upper,q)
    (;gauss,charge,check,errors,transfer) = s
    balance = s.currents.balance
    # У шага 0 нет предыдущих G, L, P. Величины-заглушки не сравниваются.
    numerical = Symbol[]
    iszero(transfer.amount) || push!(numerical,:transfer)
    b.kms<=1e-10 || push!(numerical,:kms)
    append!(numerical,_zero_audit_failures(b.zero_audit))
    append!(numerical,_zero_optical_failures(b.optical))
    b.minimum_psd>=-1e-10 || push!(numerical,:minimum_psd)
    upper.minimum_psd>=-1e-10 || push!(numerical,:upper_psd)
    upper.reciprocity<=1e-10 || push!(numerical,:upper_reciprocity)
    max(upper.r_Y,upper.r_h)<=1e-8 || push!(numerical,:upper_drift)
    for (name,value) in pairs(errors)
        iszero(step) && name in (:r_green,:r_l,:r_u) && continue
        value<=1e-8 || push!(numerical,name)
    end
    for name in (:r_K_n,:r_K_p,:r_identity)
        getproperty(check,name)<=1e-8 || push!(numerical,name)
    end
    max(abs(transfer.before),abs(charge.number-1))<=1e-10 || push!(numerical,:number)
    maximum(q.upper_L1)<=1e-10 || push!(numerical,:upper_profile)
    maximum(q.profile_L1)<=1e-10 || push!(numerical,:profile)
    gauss.r_P<=1e-9 || push!(numerical,:r_P)
    abs(gauss.mean)<=1e-10 || push!(numerical,:mean)
    gauss.delta_U<=1e-7 || push!(numerical,:delta_U)
    b.maximum_current<=.05 || push!(numerical,:current)
    for name in (:spread,:seam_L1,:continuity_L1,:collision_used,:collision_fresh)
        abs(getproperty(balance,name))<=.05 || push!(numerical,name)
    end
    for name in (:energy_continuity,:seam_power,:field_plus_used,:field_plus_fresh)
        abs(getproperty(balance,name))<=5e-5 || push!(numerical,name)
    end
    integrals = Symbol[]
    abs(charge.number-1)<=1e-10 || push!(integrals,:number)
    abs(charge.direct_number-1)<=1e-10 || push!(integrals,:direct_number)
    abs(charge.direct_number-charge.number)<=1e-10 || push!(integrals,:number_difference)
    charge.direct_difference<=1e-10 || push!(integrals,:profile_difference)
    q.direct_r_P<=1e-9 || push!(integrals,:direct_r_P)
    q.direct_neutrality<=1e-10 || push!(integrals,:direct_neutrality)
    q.closure_L1<=1e-10 || push!(integrals,:closure)
    return (;numerical,integrals)
end

function _zero_row(ctx,thermal,state,electrostatics,step,consecutive=0)
    b = _field_bridge_measure(ctx,thermal,state)
    upper = _zero_upper(ctx,state)
    q = _zero_integrals(ctx,thermal,state,electrostatics)
    # Вторая тепловая линия соответствует только исходному U и μ.
    # Свободные шаги не могут унаследовать её без новой подстановки.
    if iszero(step) && hasproperty(thermal.contour,:spectral)
        state.used.U==thermal.potential && state.used.h==ctx.H0 ||
            throw(ArgumentError("изменилась опора двухвысотной квадратуры"))
        shape = (ctx.p.nz,ctx.p.nk)
        alt = _spectral_kinetic(thermal.contour.spectral,reshape(q.I,shape),reshape(q.FA,shape))
        spectral = _spectral_electrostatics(alt,state.charge.by_ring,ctx.p,electrostatics,state.used.U)
        q = (;q...,spectral)
    end
    causes = _zero_reasons(state,step,b,upper,q)
    spectral_window_passed = maximum(state.check.spectral_error_by_ring)<=1e-3
    numerical_passed = isempty(causes.numerical)
    charge_passed = isempty(causes.integrals)
    passed = numerical_passed && charge_passed && spectral_window_passed
    free_count = step>0 && numerical_passed ? consecutive+1 : 0
    row = _field_record(state,step,iszero(step) ? :anchor : :free,free_count,nothing)
    return b,(;row...,flux=first(state.currents.flux),thermal.mu,b.kms,b.zero_audit,b.optical,
        b.maximum_current,upper,integrals=q,
        causes,numerical_passed,charge_passed,spectral_window_passed,passed)
end

function _zero_summary(initial,history)
    rows = (initial,history...)
    function failure(name)
        for row in rows
            if name!==:charge && !row.numerical_passed
                return (;step=row.step,reason=first(row.causes.numerical))
            end
            if name!==:numerical && !row.charge_passed
                return (;step=row.step,reason=first(row.causes.integrals))
            end
            if name===:all && !row.spectral_window_passed
                return (;step=row.step,reason=:spectral_window)
            end
        end
        return (;step=-1,reason=:none)
    end
    first_numerical_failure = failure(:numerical)
    first_charge_failure = failure(:charge)
    first_error = failure(:all)
    measured_count = length(history)
    free_count = isempty(history) ? 0 : last(history).free_count
    passed_count = count(row->row.numerical_passed,history)
    complete = measured_count==5
    numerical_passed = complete && initial.numerical_passed && free_count==5 && passed_count==5
    charge_passed = complete && all(row->row.charge_passed,rows)
    spectral_window_passed = complete && all(row->row.spectral_window_passed,rows)
    passed = numerical_passed && charge_passed && spectral_window_passed
    status = !complete ? :incomplete : !numerical_passed ? :zero_drift :
        !charge_passed ? :charge_disagreement : !spectral_window_passed ?
        :spectral_incomplete : :window_passed
    # Даже удачный тест окна не доказывает полноту за его пределами.
    return (;initial,history,status,measured_count,passed_count,free_count,
        numerical_passed,charge_passed,spectral_window_passed,
        passed,diagnostic_only=!passed,physical_validation=:pending,
        field_start=passed ? :fresh : :anchor,first_failed_step=first_error.step,
        first_failure=first_error.reason,first_numerical_failure,first_charge_failure)
end

function _field_zero_next(report,state,X)
    report.field_start===(report.passed ? :fresh : :anchor) ||
        throw(ArgumentError("неверный источник входа поля"))
    return report.passed ? state.fresh : X
end

function _field_zero_run(ctx,thermal,X,electrostatics;observe=identity,measure=nothing,zero_record=nothing)
    w = (;ctx.w...,stride=0,voltage=0.)
    zero = (;ctx...,w)
    state = _field_map(zero,X,electrostatics;fit=false,audit=true,measure)
    anchor,initial = _zero_row(zero,thermal,state,electrostatics,0)
    observe(initial)
    history = NamedTuple[]
    if anchor.passed
        for step in 1:5
            # Ни подгонки числа, ни повторного восстановления n,p через fΓ.
            input = state.fresh
            (;G,Y,L,P) = state.data
            state = nothing
            state = _field_map(zero,input,electrostatics;
                fit=false,previous=(;G,Y,L,P),audit=true,measure)
            consecutive = isempty(history) ? 0 : last(history).free_count
            _,row = _zero_row(zero,thermal,state,electrostatics,step,consecutive)
            push!(history,row)
            observe(row)
        end
    end
    # Отпечатки исходной опоры и последнего нулевого шага нужны до выбора.
    isnothing(zero_record) || zero_record((;step=length(history),anchor=X,state.used,state.fresh))
    free_zero = _zero_summary(initial,history)
    bridge = (;anchor...,free_zero)
    return (;bridge,next=_field_zero_next(free_zero,state,X))
end

_field_bridge(ctx,thermal,X,electrostatics) =
    _field_zero_run(ctx,thermal,X,electrostatics).bridge
