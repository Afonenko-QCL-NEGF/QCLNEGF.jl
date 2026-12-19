# Отдельная свободная траектория в нуле, не создающая начальное
# состояние полевого расчёта. Изменяем только аргумент уравнения
# Пуассона и сохраняем результат исходного измерителя на каждом входе.
function _field_zero_cell_feedback(ctx,thermal,X,electrostatics,kT;
        observe=identity,observe_step=identity,spectrum=nothing)
    zero = (;ctx...,w=(;ctx.w...,stride=0,voltage=0.))
    X.U==thermal.potential && X.h==zero.H0 ||
        throw(ArgumentError("неверная начальная опора прямого нуля"))
    setup = _field_zero_cell_plan(zero,kT,observe)
    if isnothing(setup)
        return (;status=:unresolved,reason=:extension,history=NamedTuple[],
            physical_validation=:pending)
    end
    history = NamedTuple[]
    H = Ref(setup.ref.H)
    cells = NamedTuple[]
    function measure(z,s,lo)
        row,high = _field_zero_cell_step(z,s,lo,setup,H[],electrostatics,kT,length(cells);spectrum)
        push!(cells,row)
        H[] = high
        return nothing
    end
    previous = nothing
    input = X
    fail = :ok
    for step in 0:5
        state = _field_map(zero,input,electrostatics;fit=false,previous,audit=true,measure)
        _,raw = _zero_row(zero,thermal,state,electrostatics,step,step==0 ? 0 : step-1)
        cell = last(cells)
        cell.step==step && iszero(state.transfer.amount) ||
            error("потерян свободный вход")
        valid = cell.status===:conditional && cell.charge.first.consistent &&
            cell.charge.second.consistent
        if !valid || !raw.numerical_passed
            fail = !valid ? cell.reason : first(raw.causes.numerical)
            stopped = (;step,raw,cell,applied=false,reason=fail)
            push!(history,stopped)
            observe_step(stopped)
            break
        end
        (;G,Y,L,P) = state.data
        update,gauss = _field_poisson(electrostatics,input.U,ctx.p.target_dimless,
            cell.charge.first.profile)
        difference = norm(update-state.fresh.U,Inf)
        row = (;step,raw,cell,applied=true,reason=:ok,update,gauss,
            original=copy(state.fresh.U),poisson_profile=copy(cell.charge.first.profile),difference)
        push!(history,row)
        observe_step(row)
        previous = (;G,Y,L,P)
        input = (;state.fresh...,U=update)
        state = nothing
    end
    passed = fail===:ok && length(history)==6 && all(x->x.applied,history)
    return (;status=passed ? :conditional : :unresolved,reason=fail,history,
        setup.ref.thermal_steps,setup.ref.thermal_free,physical_validation=:pending)
end
