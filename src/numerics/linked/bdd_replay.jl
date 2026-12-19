export linked_bdd_replay

# Замена применяется ровно в одной точке графа вычисления. Нельзя
# подменить результат, не оставив исходные операторы для прямого контроля.
function _bdd_replay_operator(op,change)
    isnothing(change) && return op
    change isa NamedTuple && length(change)==1 ||
        throw(ArgumentError("для контроля меняется ровно один оператор"))
    k = only(keys(change))
    k in (:covariance,:alloy,:interfaces,:probes) ||
        throw(ArgumentError("неизвестный оператор БДД"))
    a,b = getproperty(op,k),getproperty(change,k)
    b isa typeof(a) && size(a)==size(b) && all(isfinite,b) ||
        throw(ArgumentError("изменились оси или тип оператора БДД"))
    return merge(op,change)
end

"""
    linked_bdd_replay(p, chain, thermal, lower; thermal_energy, phonon_energy,
        electrostatics, stride, mode=:step, state=nothing, ...)

Воспроизведение сохранённого состояния без подготовки и переноса заряда.
Для `:step`, `:dyson` и `:integrate` требуется вход `state` с r, n, p, h, U.
`:poisson` решает уравнение для явного `profile` в долях донорного листа.
`:feedback` проверяет нулевую опору и пять подстановок, ничего не передавая
в поле. Наблюдатели `spectrum` и `observe_step` читают текущие матрицы
до возврата из вызова. `operator` задаёт единственную замену при неизменных
осях. Результат диагностический, без решения о физической приёмке.
"""
function linked_bdd_replay(p::LinkedProblem,chain,thermal,lower;
        thermal_energy,phonon_energy,electrostatics,stride,grid=:standard,
        workers=Threads.nthreads(:default),mode=:step,state=nothing,profile=nothing,
        operator=nothing,observe=identity,observe_step=identity,spectrum=nothing,
        measure=nothing)
    mode in (:step,:poisson,:dyson,:integrate,:feedback) ||
        throw(ArgumentError("неизвестный режим воспроизведения БДД"))
    workers isa Int && workers>0 && lower.passed && lower.free_count>=8 ||
        throw(ArgumentError("нет согласованного входа нижней линии"))
    (mode===:feedback)==isnothing(state) && (mode===:poisson)==!isnothing(profile) ||
        throw(ArgumentError("лишний или отсутствующий вход воспроизведения"))
    isnothing(operator) || mode===:step ||
        throw(ArgumentError("замена оператора требует полной подстановки"))
    isnothing(spectrum) || mode===:feedback || throw(ArgumentError("спектр нужен для нуля"))
    isnothing(measure) || mode===:step || throw(ArgumentError("измеритель требует полного шага"))
    kT,Ω = Float64(thermal_energy),Float64(phonon_energy)
    rule,shift,H = _field_contour(thermal,p,chain,electrostatics,kT,Ω,stride)
    size(lower.used)==size(H) && all(isfinite,lower.used) ||
        throw(ArgumentError("неверная нижняя линия"))
    if mode===:poisson
        profile isa AbstractVector && length(profile)==length(state.U)==p.nz &&
            all(isfinite,state.U) && all(isfinite,profile) ||
            throw(ArgumentError("неверный вход Пуассона"))
        U,gauss = _field_poisson(electrostatics,state.U,p.target_dimless,profile)
        return (;U,gauss,profile,physical_validation=:pending)
    end
    centred = _field_centres(chain,electrostatics.grids)
    base = _matsubara_scattering(p,Ω,kT;grid)
    base.transfer.omega==thermal.omega && base.transfer.moment==thermal.moment ||
        throw(ArgumentError("изменена тепловая сетка"))
    op = _bdd_replay_operator(base,operator)
    ctx = _field_context(p,centred,thermal,op,rule,kT,shift,lower.used,H,workers)
    if mode===:feedback
        X = _field_initial(lower.used,H,thermal.potential,ctx.w)
        return _field_zero_cell_feedback(ctx,thermal,X,electrostatics,kT;
            observe,observe_step,spectrum)
    end
    _field_check_input(ctx,state)
    if mode===:step
        full = _field_map(ctx,state,electrostatics;fit=false,audit=true,measure)
        iszero(full.transfer.amount) || error("неожиданный перенос заряда")
        return (;full...,changed=isnothing(operator) ? :none : only(keys(operator)),
            physical_validation=:pending)
    end
    (;w,basis) = ctx
    lo = _field_chain(centred,basis,w.lower,_field_full_sigma(state),state.U,w.step,
        w.stride,workers;sources=_field_sources(state,w))
    hi = _field_chain(centred,basis,w.upper,state.h,state.U,w.step,w.stride,workers)
    data = _field_data(ctx,state,lo,hi)
    mode===:dyson && return (;data,physical_validation=:pending)
    charge = _field_density(p,w,lo,hi)
    return (;charge,data,physical_validation=:pending)
end
