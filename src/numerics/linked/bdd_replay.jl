export linked_bdd_replay

# Замена применяется ровно в одной точке графа вычисления. Нельзя
# подменить результат, не оставив исходные операторы для прямого контроля.
function _bdd_replay_replacement(change)
    change isa NamedTuple && length(change)==1 ||
        throw(ArgumentError("для контроля меняется ровно один оператор"))
    k = only(keys(change))
    k in (:covariance,:alloy,:interfaces,:probes) ||
        throw(ArgumentError("неизвестный оператор БДД"))
    getproperty(change,k) isa Array{Float64} ||
        throw(ArgumentError("неверный массив оператора БДД"))
    return k
end

function _bdd_replay_operator(op,change)
    isnothing(change) && return op
    k = _bdd_replay_replacement(change)
    k===:probes && !isnothing(get(op,:ifr,nothing)) &&
        throw(ArgumentError("амплитудные зонды не применяются при локальной вершине IFR"))
    a,b = getproperty(op,k),getproperty(change,k)
    b isa typeof(a) && size(a)==size(b) && all(isfinite,b) ||
        throw(ArgumentError("изменились оси или тип оператора БДД"))
    return merge(op,change)
end

function _bdd_replay_direct(p,chain,thermal,S,H,rule,kT,Ω,shift,grid,workers,operator)
    base = _matsubara_scattering(p,Ω,kT;grid)
    base.transfer.omega==thermal.omega && base.transfer.moment==thermal.moment ||
        throw(ArgumentError("изменена тепловая сетка"))
    op = _bdd_replay_operator(base,operator)
    return _field_context(p,chain,thermal,op,rule,kT,shift,S,H,workers)
end

function _bdd_replay_step(ctx,state,electrostatics,operator,measure)
    _field_check_input(ctx,state)
    full = _field_map(ctx,state,electrostatics;fit=false,audit=true,measure)
    iszero(full.transfer.amount) || error("неожиданный перенос заряда")
    return (;full...,changed=isnothing(operator) ? :none : only(keys(operator)),
        physical_validation=:pending)
end

"""
    linked_bdd_replay(p, chain, thermal, lower; thermal_energy, phonon_energy,
        electrostatics, stride, mode=:step, state=nothing, ...)

Воспроизведение сохранённого состояния без подготовки и переноса заряда.
Для `:step`, `:annular`, `:dyson` и `:integrate` требуется вход `state` с r, n, p, h, U.
`:poisson` решает уравнение для явного `profile` в долях донорного листа.
`:feedback` проверяет нулевую опору и пять подстановок, ничего не передавая
в поле. Наблюдатели `spectrum` и `observe_step` читают текущие матрицы
до возврата из вызова. `operator` задаёт единственную замену при неизменных
осях. Результат диагностический, без решения о физической приёмке.

При `mode=:annular` обе линии и контроль свежих источников берутся
по площади каждого кольца с заданной постоянной Σ. Тепловая опора
остаётся исходной. Предел размерности прямого контроля на вещественной
оси задаётся `annular_limit`, по умолчанию 256. Результат `annular`
содержит способы вычисления и сравнение порядков верхней линии.

Для `:step` по умолчанию выполняется прямое вычисление. При явном
`cache=LinkedBDDReplayCache(...)` нужны `tolerances` в виде непустого
именованного кортежа численных допусков. Они определяют применимость
подготовки и не меняют критерии уравнений. Наблюдатель `observe_cache`
получает способ расчёта, причину выбора, ключ и размер записи.
"""
function linked_bdd_replay(p::LinkedProblem,chain,thermal,lower;
        thermal_energy,phonon_energy,electrostatics,stride,grid=:standard,
        workers=Threads.nthreads(:default),mode=:step,state=nothing,profile=nothing,
        operator=nothing,observe=identity,observe_step=identity,spectrum=nothing,
        measure=nothing,cache=nothing,tolerances=(;),observe_cache=identity,
        annular_limit=nothing)
    mode in (:step,:annular,:poisson,:dyson,:integrate,:feedback) ||
        throw(ArgumentError("неизвестный режим воспроизведения БДД"))
    isnothing(annular_limit) || (mode===:annular && annular_limit isa Int && annular_limit>0) ||
        throw(ArgumentError("предел размерности нужен только в режиме :annular"))
    workers isa Int && workers>0 && lower.passed && lower.free_count>=8 ||
        throw(ArgumentError("нет согласованного входа нижней линии"))
    (mode===:feedback)==isnothing(state) && (mode===:poisson)==!isnothing(profile) ||
        throw(ArgumentError("лишний или отсутствующий вход воспроизведения"))
    isnothing(operator) || mode===:step ||
        throw(ArgumentError("замена оператора требует полной подстановки"))
    isnothing(spectrum) || mode===:feedback || throw(ArgumentError("спектр нужен для нуля"))
    isnothing(measure) || mode in (:step,:annular) ||
        throw(ArgumentError("измеритель требует полного шага"))
    isnothing(cache) || (mode===:step && cache isa LinkedBDDReplayCache &&
        tolerances isa NamedTuple && _bdd_tolerances(tolerances)) ||
        throw(ArgumentError("кеш требует полного шага и явных численных допусков"))
    kT,Ω = Float64(thermal_energy),Float64(phonon_energy)
    rule,shift,H = _field_contour(thermal,p,chain,electrostatics,kT,Ω,stride)
    _check_ifr_vertex(lower,p.v)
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
    if !isnothing(cache)
        return _bdd_replay_prepared(cache,p,centred,thermal,lower.used,H,rule,electrostatics,
            kT,Ω,shift,grid,workers,operator,tolerances,state,measure,observe_cache)
    end
    ctx = _bdd_replay_direct(p,centred,thermal,lower.used,H,rule,kT,Ω,shift,grid,workers,operator)
    if mode===:feedback
        X = _field_initial(lower.used,H,thermal.potential,ctx.w)
        return _field_zero_cell_feedback(ctx,thermal,X,electrostatics,kT;
            observe,observe_step,spectrum)
    end
    if mode===:annular
        step = _annular_step(ctx,state,electrostatics;
            max_dimension=something(annular_limit,256),observe,measure)
        return (;step...,changed=:annular)
    end
    if mode===:step
        result = _bdd_replay_step(ctx,state,electrostatics,operator,measure)
        observe_cache((;method=:direct,reason=:disabled,hit=false,key="",required_bytes=0,
            max_bytes=0,block_size=64))
        return result
    end
    _field_check_input(ctx,state)
    (;w,basis) = ctx
    lo = _field_chain(centred,basis,w.lower,_field_full_sigma(state),state.U,w.step,
        w.stride,workers;sources=_field_sources(state,w))
    hi = _field_chain(centred,basis,w.upper,state.h,state.U,w.step,w.stride,workers)
    data = _field_data(ctx,state,lo,hi)
    mode===:dyson && return (;data,physical_validation=:pending)
    charge = _field_density(p,w,lo,hi)
    return (;charge,data,physical_validation=:pending)
end
