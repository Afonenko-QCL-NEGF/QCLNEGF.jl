export linked_matsubara_field

# Тепловая связь источников и обеих кинетик на том же отображении.
function _field_kms(ctx,n,p)
    w = ctx.w
    err = 0.
    for k in axes(n,4), (q,e) in enumerate(w.centre)
        a,b = view(n,:,:,q,k),view(p,:,:,q,k)
        err = max(err,norm(w.fb[e]*a-w.f[e]*b)/max(norm(a)+norm(b),floatmin(Float64)))
    end
    return err
end

function _field_bridge_measure(zero,thermal,state)
    X = state.used
    (;transfer,charge,gauss,fresh,data,check,currents,errors) = state
    reference = thermal.contour.rules[1].report.by_ring
    profile_L1 = norm(vec(charge.by_ring)-reference,1)
    kms = max(_field_kms(zero,X.n,X.p),_field_kms(zero,fresh.n,fresh.p),
        _field_kms(zero,data.L,data.P))
    maximum_current = maximum(abs,currents.current)
    residual = max(errors.r_sigma,errors.r_upper,errors.r_n,errors.r_p,errors.r_excess,
        errors.r_width,check.r_identity,check.r_K_n,check.r_K_p,kms)
    minimum_psd = minimum(check.minimum_psd)
    spectrum,optical = _field_zero_optical(zero,state)
    zero_audit = _field_zero_audit(zero,state;spectrum)
    passed = optical.passed && zero_audit.passed && kms<=1e-10 && iszero(transfer.amount) &&
        residual<=1e-8 && minimum_psd>=-1e-10 &&
        abs(charge.number-1)<=1e-10 && profile_L1<=1e-10 && gauss.r_P<=1e-9 &&
        abs(gauss.mean)<=1e-10 && gauss.delta_U<=1e-7 && maximum_current<=.05
    return (;passed,kms,residual,charge.number,profile_L1,minimum_psd,zero_audit,optical,
        maximum_current,gauss.r_P,gauss.mean,gauss.delta_U)
end

function _field_contour(thermal,p,chain,electrostatics,kT,Ω,stride)
    thermal.status===:converged && hasproperty(thermal,:contour) && thermal.contour.passed ||
        throw(ArgumentError("нужны согласованные мнимая ось и обе верхние линии"))
    (;grids,profiles) = electrostatics
    _bdd_check_geometry(chain,grids)
    chain.frame==p.v.coordinate_frame && grids.wᵏ==p.wk &&
        isapprox(dot(grids.wˣ,profiles.Nᴰ),p.target_dimless;rtol=1e-12) &&
        size(chain.diagonal)==(p.nz,p.nk) && length(grids.wˣ)==length(thermal.potential)==p.nz ||
        throw(ArgumentError("изменились рама, мера, цепь или доза"))
    grid = _thermal_contour_grid(thermal,p,kT,Ω)
    rule = _contour_rule(grid,thermal.mu,Ω,1)
    stride isa Int && 0<abs(big(stride))*grid.stride<rule.length ||
        throw(ArgumentError("нет перекрытия соседних периодов"))
    length(thermal.contour.rules)==2 || throw(ArgumentError("число линий контроля"))
    for i in 1:2
        expected = _contour_rule(grid,thermal.mu,Ω,i)
        line = thermal.contour.rules[i]
        all(k->getproperty(line.report,k)==getproperty(expected,k),keys(expected)) &&
            line.report.passed && line.report.free_count>=8 ||
            throw(ArgumentError("изменены границы или контроль контура"))
        # При рестарте вторая линия может храниться только в отчёте.
        used = hasproperty(line,:used) ? line.used : nothing
        if i==1 || !isnothing(used)
            used isa AbstractArray && size(used)==(p.r,p.r,rule.length,p.nk) ||
                throw(DimensionMismatch("матрицы на верхней линии $i"))
        end
    end
    h = thermal.contour.rules[1].used
    all(isfinite,h) || throw(DimensionMismatch("матрицы на верхней линии"))
    return rule,grid.stride*stride,h
end

# Цепь хранит (z-z₀)/L, где выбор z₀ принадлежит карточке. Для поля с
# симметричным нулём энергии на периоде используем центры от левой грани.
function _field_centres(chain,g)
    w = g.wˣ
    all(>(0),w) && length(w)==length(chain.x) || throw(ArgumentError("неверная мера ячеек"))
    x = (cumsum(w).-w./2)./sum(w)
    tol = 64eps(Float64)*length(w)
    norm(diff(x)-diff(chain.x),Inf)<=tol &&
        norm(diff(x)-diff(g.x)./sum(w),Inf)<=tol ||
        throw(ArgumentError("центры цепи не совпадают с гранями периода"))
    return (;chain...,x)
end

"""
    linked_matsubara_field(p, chain, thermal; thermal_energy, phonon_energy,
        electrostatics, stride, steps, seed, max_dress=210, free_steps=8,
        grid=:standard, workers=Threads.nthreads(:default), restart=nothing,
        observe=identity, checkpoint=identity, free_state=nothing, free_record=nothing, start_record=nothing, zero_record=nothing, cell_charge=false, radial_order=0, lower_only=false)

Продолжить проверенный результат [`linked_matsubara_equilibrium`](@ref)
с двумя контурами в поле с периодическим Хартри. Целый знаковый
`stride` задаёт падение в шагах исходной сетки. Положительное
падение понижает энергию электрона вправо. Все энергии, включая
начальную ширину `seed`, в E₀. В уравнениях нет η. Плотность в долях
листа, ток в А/см², мощность в Вт/см² за период.

Вызов `zero_record(q)` получает `q.anchor`, `q.used`, `q.fresh` и номер
последнего выполненного нулевого шага `q.step` до выбора входа поля.
Шаг 0 означает исходную опору. Буферы доступны только для чтения
на время вызова. Вызов возможен и при последующей блокировке поля.

`radial_order=1:128` включает в поле квадратуру Гаусса по t=(k L₀)²
в каждой ячейке с мерой Δt/(4π) на спин. Узлы вершин и тепловой нуль
остаются исходными. Оба контура, обе кинетики, Пуассон и ток используют
средние по ячейке при её собственных r,n,p,h. При `radial_order=0`
действует прежний узловой метод. Для интегрального шага нет проверки
вершинного тока и расширения спектра. Результат диагностический.

При `lower_only=true` вернуть исходную нижнюю линию после восьми
свободных шагов в нуле. Статус `:causal_seed` допускает только передачу
в [`linked_bdd_causal_step`](@ref). Здесь нет полевой подстановки,
проверки нуля или подготовленного рестарта поля.

При заданном `start_record(q)` первая выполненная подстановка передаёт
доступные только для чтения `q.input` до подготовки, первичные плотности
`q.occupied`, `q.empty`, диагональ верхней линии `q.upper` в координатах
(ячейка, энергия, кольцо) на центральной полосе, заряд `q.raw` и полный
результат `q.state`. Источник `q.source` равен `:fresh` после успешного нуля,
`:anchor` при диагностике с опоры, `:prepared` при первом шаге рестарта.
Буферы доступны до возврата из вызова. Если переход в поле заблокирован,
вызова нет. Признак источника сам по себе не подтверждает второй старт.

При заданном `free_record(step, state, final)` каждый свободный шаг передаёт
использованный вход `state.used`, свежий результат `state.fresh` и матрицы
`state.data` (S, G, Y, L, P). Наблюдатель читает эти буферы до возврата.
Признак `final` устанавливается и при остановке из-за дрейфа.

Функция `free_state(step, used, final)` получает измеренный вход каждого
свободного шага, включая завершающий. Номер совпадает с `history.step`.
Аргументы доступны только для чтения в течение вызова. Последний вход
доступен также в `state.used`. Подготовка и первый шаг воспроизведения
сюда не входят. При ошибке наблюдателя расчёт прерывается.

Линия на вещественной оси строится без внешних матриц. В тепловом нуле
`bridge.zero_audit` проверяет взаимность, обе кинетики, ширины и
равновесие отдельно для LO, LA, примесей, шероховатостей и сплава,
включая нулевую передачу LA. `bridge.optical` независимо распространяет
полную входную ширину через оба торца и сверяет оптическую матрицу
со скачком и с суммой двух кинетик. После единственного старта из fΓ
`bridge.free_zero` сохраняет пять свободных обновлений при одном μ.
`bridge.passed` разрешает диагностический переход от начального нуля.
При `bridge.free_zero.diagnostic_only` сохранён исходный старт поля,
но приёмка точки невозможна. Проверка полного спектра остаётся отдельной.
В подготовке используются общие
коэффициенты для спектра, источников и потенциала. На выходе
из подготовки `checkpoint` получает состояние для последующего
`restart` на той же сетке. Воспроизведение подготовленного входа
не засчитывается в свободные шаги. Статус `:stationary` сообщает
о прохождении дискретных уравнений, балансов и теста положительности.
При `:unbalanced` весь свободный участок прошёл численную проверку,
но хотя бы один баланс нарушен. При `:drift` нарушена сама
численная проверка. Поля `prediction.joint` и `prediction.blocks`
в истории подготовки показывают автоматическое включение местной
поправки и число локальных решений, прошедших прямой контроль.
После свободного участка `vertex` содержит независимое от выбора шага
измерение тока проецированной модели с обоими концами взаимодействия.
Все профили тока приведены в А/см². Базовый ток БДД и решение
о прохождении балансов сохраняются отдельно. В `vertex_window` статус
`:bounded` означает достаточную верхнюю границу на всех свободных шагах,
`:direct` означает прямую проверку каждого шага. Признак `passed` учитывает
запас округления в А/см² и Вт/см². При `:unknown` вывод остаётся открытым.
При `:stationary` и `:unbalanced` значение `mass` относится к последнему
состоянию `used`. Продлеваем верхнюю линию, сохраняя исходные нижнюю
кинетику и потенциал. В статусе `:conditional` возвращаются матрицы
расширенной самоэнергии `h` и интеграл верхней линии `Y0` в старом окне.
При `:unresolved` указывается причина отказа без выдачи матриц.
Эти величины нужны для независимой проверки общей спектральной меры
и не ограничивают сами по себе заселённость хвостов.

Опция `cell_charge=true` дополнительно возвращает `cell_charge.zero`
для входа и пяти свободных шагов и `cell_charge.field` для последнего
состояния с доступным `mass`. Здесь используются обе измеренные кинетики
и две квадратуры [спектральных ячеек](@ref linked_cell_charge).
Если в исходном равновесии включено `spectral_charge`, выполняется
также сравнение двух высот в поле (`spectral_charge`). Эти измерения
не меняют историю, допуски, контрольные точки и физическую приёмку.
"""
function linked_matsubara_field(p::LinkedProblem,chain,thermal;
        thermal_energy,phonon_energy,electrostatics,stride,steps,seed,max_dress=210,
        free_steps=8,grid=:standard,workers=Threads.nthreads(:default),restart=nothing,
        observe=identity,checkpoint=identity,free_state=nothing,free_record=nothing,start_record=nothing,zero_record=nothing,cell_charge::Bool=false,radial_order=0,lower_only::Bool=false)
    lower_only && (!isnothing(restart) || cell_charge) &&
        throw(ArgumentError("нижняя опора требует чистого входа без измерения поля"))
    all(x->x isa Int && x>0,(steps,max_dress,free_steps,workers)) && free_steps>=8 &&
        all(x->x isa Real && !(x isa Bool) && isfinite(x) && x>0,
            (thermal_energy,phonon_energy,seed)) || throw(ArgumentError("неверные параметры поля"))
    kT,Ω = Float64(thermal_energy),Float64(phonon_energy)
    rule,shift,H = _field_contour(thermal,p,chain,electrostatics,kT,Ω,stride)
    chain = _field_centres(chain,electrostatics.grids)
    op = _matsubara_scattering(p,Ω,kT;grid)
    op.transfer.omega==thermal.omega && op.transfer.moment==thermal.moment ||
        throw(ArgumentError("изменена тепловая сетка"))
    radial = _field_ring_plan((;p,chain,op),electrostatics.grids,radial_order)
    voltage = shift*rule.step
    resume = !isnothing(restart)
    lower = if resume
        get(restart,:radial_order,0)===radial_order && restart.rule==rule && restart.shift==shift &&
            restart.potential==thermal.potential && restart.mu==thermal.mu &&
            restart.lower.passed && restart.lower.free_count>=8 && size(restart.lower.used)==size(H) ||
            throw(ArgumentError("изменились данные контрольной точки поля"))
        restart.lower
    else
        _field_zero_real(p,chain,thermal,op,rule,kT,Float64(seed),max_dress,workers;
            observe=q->observe((;stage=:lower,q...)))
    end
    info = (;rule,shift,voltage,lower,resume)
    isnothing(radial) || (info = (;info...,radial_order,physical_validation=:pending))
    empty = (;history=NamedTuple[],free_count=0,prepared=nothing)
    lower.passed || return (;info...,empty...,status=:zero_budget)
    lower_only && return (;info...,empty...,status=:causal_seed,physical_validation=:pending)
    # При проверке KMS два буфера разбиваются на L, P и вещественный
    # скачок. Длина не меньше двух запасов оставляет внутренний участок.
    tile = isnothing(radial) ? rule.length : _field_radial_tile(rule.length,rule.pad)
    ctx = _field_context(p,chain,thermal,op,rule,kT,shift,lower.used,H,workers;tile)
    start = _field_initial(lower.used,H,thermal.potential,ctx.w)
    trial,cells = if cell_charge
        _field_cells_zero_run(ctx,thermal,start,electrostatics,kT;observe,zero_record)
    else
        _field_zero_run(ctx,thermal,start,electrostatics;zero_record),nothing
    end
    bridge = trial.bridge
    observe((;stage=:bridge,bridge...))
    if !bridge.passed
        stop = (;info...,empty...,bridge,status=:inconsistent_zero)
        return cell_charge ? (;stop...,cell_charge=(;zero=cells,field=nothing)) : stop
    end
    X = resume ? restart.prepared : trial.next
    source = resume ? :prepared : bridge.free_zero.field_start
    first_map = isnothing(start_record) ? nothing :
        q->start_record((;source,step=1,mode=resume ? :replay : :prepare,rule,shift,q...))
    function save(x)
        saved = (;rule,shift,thermal.potential,thermal.mu,lower,prepared=x)
        checkpoint(isnothing(radial) ? saved : (;saved...,radial_order))
    end
    window = isnothing(radial) ? _FieldWindow() : nothing
    result = _field_iterate(ctx,X,electrostatics,steps;resume,free_steps,radial,window,free_state,free_record,first_map,checkpoint=save,
        observe=q->observe((;stage=:field,q...)))
    measurement = isnothing(radial) ? _field_window_measure(ctx,window,electrostatics,result,free_steps) :
        (;vertex=nothing,vertex_power=nothing,vertex_window=nothing)
    # Спектральная проверка не меняет ни одну итерацию или точку
    # рестарта. Сравнение обеих осей выполняется на последнем used.
    mass = isnothing(radial) && result.status in (:stationary,:unbalanced) ?
        _field_spectral_mass(ctx,result.state,kT;observe) : nothing
    out = (;info...,bridge,result...,measurement...,mass)
    if cell_charge
        field = isnothing(mass) ? nothing :
            _field_cells_final(ctx,result.state,mass,electrostatics,kT)
        out = (;out...,cell_charge=(;zero=cells,field))
    end
    if hasproperty(thermal.contour,:spectral) && !isnothing(mass)
        probe = _field_spectral_trial(ctx,result.state.used,kT;observe)
        if hasproperty(probe,:q)
            check = _spectral_electrostatics(probe.q,result.state.charge.by_ring,
                p,electrostatics,result.state.used.U)
            probe = (;probe...,q=check)
        end
        out = (;out...,spectral_charge=probe)
    end
    return out
end
