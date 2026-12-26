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

function _bdd_replay_step(ctx,state,electrostatics,operator,measure;radial=nothing)
    _field_check_input(ctx,state)
    full = _field_map(ctx,state,electrostatics;fit=false,audit=true,measure,radial)
    iszero(full.transfer.amount) || error("неожиданный перенос заряда")
    return (;full...,changed=isnothing(operator) ? :none : only(keys(operator)),
        physical_validation=:pending)
end

"""
    linked_bdd_replay(p, chain, thermal, lower; thermal_energy, phonon_energy,
        electrostatics, stride, mode=:step, state=nothing, radial_order=0,
        drive_boundary=:window_paired, cell_continuation=:native, ...)

Воспроизведение сохранённого состояния без подготовки и переноса заряда.
При `cell_continuation=:native` для `:step`, `:dyson` и `:integrate`
требуется вход `state` с r, n, p, h, U.
`:poisson` решает уравнение для явного `profile` в долях донорного листа.
`:feedback` проверяет нулевую опору и пять подстановок, ничего не передавая
в поле. Наблюдатели `spectrum` и `observe_step` читают текущие матрицы
до возврата из вызова. `operator` задаёт единственную замену при неизменных
осях. Результат диагностический, без решения о физической приёмке.

В режимах `:step`, `:dyson` и `:integrate` параметр `radial_order`
задаёт ту же меру, что и в [полевом шаге](@ref linked_matsubara_field).
Кеш узлового шага к кольцевым средним неприменим.

На этих трёх прямых путях можно задать `drive_boundary=:shared_paired`.
У всех энергий класса сдвига будут общие концы, за которыми нет источников.
Выбор исключает использование кеша и замену других операторов. У полной
подстановки остаются парные коллизии и соответствующая им дисперсия.
По умолчанию сохраняется `:window_paired` с отдельными окнами.

Для прямого `:step` без замены оператора, кеша и `measure` можно задать
`cell_continuation=:full`. Первый вход `state=(;n,p,U)` содержит эрмитовы
инжекции в E₀ типа `Array{ComplexF64,4}` (ранг × ранг × энергия × кольцо)
и потенциал в E₀ типа `Vector{Float64}`. Обе линии пересобираются по
Σ(z)=∫Γ(t)dt/[2π(z−t)], где Γ=n+p постоянна на ячейке и равна нулю
за краем. На нижней линии источники и дисперсия остаются в рабочем окне.
На верхней линии `cell.upper` в E₀ хранит также D внешних значений
с каждой стороны, D=`cell.depth`. Для `:full` это запас под фононные
сдвиги плюс |сдвиг периода|·(число периодов ÷ 2). Контроли `:pad` и
`:cut` берут только фононный запас и D=0 соответственно. За границей
массива у контролей подставляется ноль. `cell.green` в 1/E₀ содержит G
на верхней линии с фононным запасом при любом из трёх вариантов.

Во всех трёх вариантах `profile` и `fresh.U` определены по прямому
числу. Для контурной плотности `charge.profile` решение Пуассона
сохранено в `complement`. Сырые `fresh.r`, `fresh.h` остаются в результате.
В `cell.h` отдельно вычислена верхняя линия от свежих инжекций на
центрах. В `cell.h_relative` дана относительная разность с `fresh.h` по
норме с весами колец, в `cell.h_maximum` — наибольшая разность по модулю
в E₀. Для следующего шага передайте `state=result.restart` целиком на
том же физическом входе и в том же режиме. Массивы рестарта совпадают
с `fresh.n`, `fresh.p` и `fresh.U`. Их изменение нарушает контрольную сумму.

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
        measure=nothing,cache=nothing,tolerances=(;),observe_cache=identity,radial_order=0,
        drive_boundary=:window_paired,cell_continuation=:native)
    cells = _bdd_cell_control(cell_continuation,mode,state,cache,operator,measure)
    shared_contacts = drive_boundary===:shared_paired
    (drive_boundary===:window_paired || (shared_contacts && isnothing(cache) &&
        isnothing(operator) && mode in (:step,:dyson,:integrate))) ||
        throw(ArgumentError("неверный вариант границ при повторе БДД"))
    radial_order===0 || (mode in (:step,:dyson,:integrate) && isnothing(cache)) ||
        throw(ArgumentError("кольцевая мера требует подстановки поля без узлового кеша"))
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
    isnothing(cache) || (mode===:step && cache isa LinkedBDDReplayCache &&
        tolerances isa NamedTuple && _bdd_tolerances(tolerances)) ||
        throw(ArgumentError("кеш требует полного шага и явных численных допусков"))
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
    if !isnothing(cache)
        return _bdd_replay_prepared(cache,p,centred,thermal,lower.used,H,rule,electrostatics,
            kT,Ω,shift,grid,workers,operator,tolerances,state,measure,observe_cache)
    end
    ctx = _bdd_replay_direct(p,centred,thermal,lower.used,H,rule,kT,Ω,shift,grid,workers,operator)
    if shared_contacts
        iszero(shift) && throw(ArgumentError("для общих границ нужен ненулевой сдвиг"))
        ctx = (;ctx...,drive_boundary)
    end
    marked(result) = shared_contacts ? (;result...,drive_boundary) : result
    if mode===:feedback
        X = _field_initial(lower.used,H,thermal.potential,ctx.w)
        return _field_zero_cell_feedback(ctx,thermal,X,electrostatics,kT;
            observe,observe_step,spectrum)
    end
    radial = _field_ring_plan(ctx,electrostatics.grids,radial_order)
    if mode===:step
        result = cells ? _bdd_cell_replay(ctx,electrostatics,kT,Ω,grid,radial,
            drive_boundary,cell_continuation,state) :
            _bdd_replay_step(ctx,state,electrostatics,operator,measure;radial)
        observe_cache((;method=:direct,reason=:disabled,hit=false,key="",required_bytes=0,
            max_bytes=0,block_size=64))
        cells && return result
        return marked(isnothing(radial) ? result : (;result...,radial_order))
    end
    _field_check_input(ctx,state)
    (;w,basis) = ctx
    if isnothing(radial)
        lo = _field_chain(centred,basis,w.lower,_field_full_sigma(state),state.U,w.step,
            w.stride,workers;sources=_field_sources(state,w),shared_contacts)
        hi = _field_chain(centred,basis,w.upper,state.h,state.U,w.step,w.stride,workers;shared_contacts)
    else
        (;lo,hi) = _field_ring_pair(ctx,radial,state)
    end
    data = _field_data(ctx,state,lo,hi)
    mode===:dyson && return marked((;data,physical_validation=:pending))
    charge = _field_density(p,w,lo,hi)
    return marked((;charge,data,physical_validation=:pending))
end
