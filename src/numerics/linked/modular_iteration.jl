export linked_modular_iterate, linked_modular_failures

function _modular_reoccupy!(op,n,p,mu)
    a,beta = reshape(n,:,op.ne,op.nk),reshape(p,:,op.ne,op.nk)
    for e in 1:op.ne
        f,b = _thermal_pair(op.en[e],mu,op.kT)
        for k in 1:op.nk, i in axes(a,1)
            w = a[i,e,k]+beta[i,e,k]
            a[i,e,k],beta[i,e,k] = f*w,b*w
        end
    end
    return nothing
end

_modular_prepare_sigma(q,x) = _modular_prepare_sigma(q,x,x.n)
function _modular_prepare_sigma(q,x,::AbstractArray{T,4}) where {T}
    _modular_validate_state(q,x)
    return linked_modular_sigma(x.n,x.p;pad=q.pad,workers=q.workers,max_bytes=q.max_bytes)
end
function _modular_prepare_green(q,S,n,p,U)
    hasproperty(q,:block) && return _modular_block_green(q,S,n,p,U)
    return linked_modular_green(q.line,U,S,n,p)
end
function _modular_prepare_scatter(q,L,P)
    hasproperty(q,:block) && return _modular_block_scatter(q.op,L,P;workers=q.workers)
    return linked_modular_scatter(q.op,L,P;workers=q.workers,channels=false)
end

function _modular_damped(q,x,::AbstractArray{T,4};capture=nothing) where {T}
    hasproperty(q,:block) && return _modular_damped_pair(q,x;capture)
    step = linked_modular_step(q,x;audit=false)
    isnothing(capture) || copyto!(capture,step.profile)
    return step.fresh,step.metrics
end

function _modular_damped_pair(q,x;capture=nothing)
    data = _modular_prepare_green(q,_modular_prepare_sigma(q,x),x.n,x.p,x.U)
    return _modular_damped_response(q,x,data;capture)
end

function _modular_damped_response(q,x,data;capture=nothing)
    profile = _modular_charge(q,data.L)
    isnothing(capture) || copyto!(capture,profile)
    U,g = _field_poisson(q.el,x.U,q.units.target_dimless,profile)
    src = _modular_prepare_scatter(q,data.L,data.P)
    fresh = (;src.n,src.p,U,x.mu)
    err = _modular_pair_errors(q.op,x,fresh)
    m = (;I=sum(profile),err...,rP=g.r_P,dU=g.delta_U,mean=g.mean)
    all(isfinite,m) && all(isfinite,U) || error("нечисловая подготовка")
    return fresh,m
end

function _modular_block_problem(q)
    q.line.backend===:band && iszero(q.line.margin) &&
        q.model.representation===:bdd_coordinates && q.model.covariance===:full &&
        all(t->isnothing(t.probes),q.op.terms) ||
        throw(ArgumentError("блочная подготовка требует M9 или M10 с полосной БДД"))
    return (;q...,block=true)
end

# На тепловой подготовке отклик на μ измеряется при фиксированной Γ.
# L+P после двух независимых обращений положительна даже там, где
# сложение G и −G† приводит к потере значащих цифр.
function _modular_thermal(q,x;response=nothing,capture=nothing)
    iszero(q.line.shift) || throw(ArgumentError("тепловой корень допустим только при нуле"))
    (;op,units,el) = q
    (;L,P) = isnothing(response) ?
        _modular_prepare_green(q,_modular_prepare_sigma(q,x),x.n,x.p,x.U) : response
    spectrum = zeros(op.ne)
    for k in 1:op.nk
        factor = units.spin*op.wk[k]*op.step/(2π)
        for e in 1:op.ne, j in 1:op.nz
            spectrum[e] += factor*(_modular_local(L,j,e,k)+_modular_local(P,j,e,k))
        end
    end
    mu,_ = _thermal_number(op.en,spectrum,op.kT,units.target_dimless)
    before = isnothing(capture) ? nothing : sum(_modular_charge(q,L))
    _modular_reoccupy!(op,L,P,mu)
    profile = _modular_charge(q,L)
    isnothing(capture) || copyto!(capture,profile)
    abs(sum(profile)-1.)<=1e-10 || error("не воспроизведено тепловое число")
    U,g = _field_poisson(el,x.U,units.target_dimless,profile)
    src = _modular_prepare_scatter(q,L,P)
    fresh = (;src.n,src.p,U,mu)
    err = _modular_pair_errors(op,x,fresh)
    m = (;I=sum(profile),err...,rP=g.r_P,dU=g.delta_U,mean=g.mean,dmu=abs(mu-x.mu))
    return fresh,isnothing(capture) ? m : (;m...,before)
end

# Полевое приготовление работает без подбора μ. Для коррекции числа
# переносим долю одной кинетики в другую с сохранением ширины на каждом
# узле. Убывающий хвост для дефицита определяется Ферми-функцией из нуля.
# Ответ на это направление вычисляется на той же замороженной Γ.
function _modular_charge_trial(q,x;extend=false,response=nothing,direction=nothing,capture=nothing)
    (;op,line,units,el) = q
    iszero(line.shift) && throw(ArgumentError("полевой перенос задан при нуле"))
    isnothing(response)==isnothing(direction) ||
        throw(ArgumentError("разные меры источников и пробного переноса"))
    sigma = isnothing(response) ? _modular_prepare_sigma(q,x) : nothing
    data = isnothing(response) ? _modular_prepare_green(q,sigma,x.n,x.p,x.U) : response
    before = sum(_modular_charge(q,data.L))
    amount,extension = 0.,0.
    if abs(before-1.)>1e-14
        if before>1.
            amount = (before-1.)/before
            data.P .+= amount .* data.L
            data.L ./= before
        else
            n,p = zero(x.n),copy(x.p)
            _modular_reoccupy!(op,n,p,x.mu)
            # Один и тот же Gᴿ. Первое решение даёт только направление
            # добавления, второе сохраняет малую незаполненную долю.
            full = isnothing(direction) ? _modular_prepare_green(q,sigma,n,p,x.U) : direction(n,p)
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
    isnothing(capture) || copyto!(capture,profile)
    abs(sum(profile)-1.)<=1e-10 || error("не воспроизведена проба коррекции числа")
    U,g = _field_poisson(el,x.U,units.target_dimless,profile)
    src = _modular_prepare_scatter(q,data.L,data.P)
    fresh = (;src.n,src.p,U,x.mu)
    err = _modular_pair_errors(op,x,fresh)
    return fresh,(;I=before,after=sum(profile),amount,extension,err...,rP=g.r_P,dU=g.delta_U,mean=g.mean)
end

# В метрике Андерсона участвуют Γ и обе инжекции. Дополнительная
# независимая верхняя линия здесь отсутствует. Γ в следующем шаге
# всегда заново берётся из фактически выбранных n и p.
function _modular_mix_state(x)
    n,p = _modular_blocks(x.n),_modular_blocks(x.p)
    return (;r=n+p,n,p,h=ComplexF64[],x.U)
end
_modular_clipper(::AbstractArray{T,4}) where {T} = _field_clip!
_modular_unmix(a,::AbstractArray{T,4}) where {T} = a

function _modular_trial(q,x,y,history,blend,thermal;anderson=:fixed,defects=nothing,
        regularize=false,depth=q.storage.history)
    if depth<2
        mix(a,b) = (1-blend).*a.+blend.*b
        z = (;n=mix(x.n,y.n),p=mix(x.p,y.p),U=mix(x.U,y.U),y.mu)
        info = (;peak=1.,coeff=[1.],clipped=0,amount=0.)
    else
        X,Y = _modular_mix_state(x),_modular_mix_state(y)
        if anderson===:fixed
            isnothing(history) && (history=_field_history(X))
            trial,info = _field_trial!(history,X,Y,q.workers;depth,blend,regularize,
                clip! = _modular_clipper(x.n))
        else
            trial,history,info = _modular_anderson!(q,X,Y,history,blend,anderson,defects,_modular_clipper(x.n))
        end
        z = (;n=_modular_unmix(trial.n,x.n),p=_modular_unmix(trial.p,x.p),trial.U,y.mu)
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
    _modular_step_checks(check,m,shift)
    return failed
end

function _modular_step_checks(check,m,shift)
    check(:direct_number,abs(m.I-1.),1.e-10)
    check(:poisson,m.rP,1.e-9)
    check(:mean,abs(m.mean),1.e-10)
    check(:dU,m.dU,1.e-7)
    for key in (:wn,:wp,:width,:dyson)
        check(key,m[key],1.e-8)
    end
    check(:psd,-m.psd_relative,1.e-10)
    check(:jump,m.jump,1.e-10)
    if iszero(shift)
        check(:kms,m.kms,1.e-10)
        check(:maximum_current,m.maximum_current,.05)
    end
    for key in (:spread,:seam_L1,:continuity_L1,:collision_used,:collision_fresh,:continuity_max)
        check(key,abs(m[key]),.05)
    end
    for key in (:field_plus_used,:field_plus_fresh,:energy_continuity,:seam_power)
        check(key,abs(m[key]),5.e-5)
    end
    check(:window,m.window,1.e-3)
    return nothing
end

function _modular_preready(m)
    return max(m.wn,m.wp,m.width,m.dU,m.rP,abs(m.I-1),get(m,:dmu,0.))<=1.e-11
end

"""
    linked_modular_iterate(q,start; prepare=:none,steps=0,free=1,blend=0.5,
        check_pairs=false,observe=identity,save_step=nothing,accelerator=:none,anderson=:fixed,
        save_history=nothing,resume_history=nothing,newton_acceptance=:raw,
        quadrature=:centres,cell_level=nothing,guard_order=nothing,cell_rule=:fejer2,cell_moments=false,
        cell_support=:none,cell_candidate_limit=4096,
        radial_rule=:original,radial_order=nothing,radial_nodes=nothing,radial_rank=nothing,radial_inertia=false)

Подготовка с последующими полностью свободными подстановками.
`:thermal` находит μ только при нуле. `:damped` смешивает два выхода
и потенциал. `:charge` в поле проверяет перенос заполнения при фиксированной
ширине. `:transfer` при нехватке теплового направления дополнительно
переносит долю остальных незанятых источников. Параметр `extension`
показывает эту долю даже при неудачном начальном приближении.
`:transfer_newton` доступен для БДД M5…M8 и S0…S5 с `accelerator=:diagonal`,
ненулевым полем и одной связной группой. Начальные n и p должны
быть неотрицательны и обе иметь ненулевую массу. Первые 224 шага
или весь меньший бюджет отданы `:transfer`. При `newton_acceptance=:raw`
достижение допуска подготовки 1e-11 пропускает Ньютон. Остаток бюджета ограничивает
сумму сырых подстановок F и действий Jv, включая отклонённые пробы.
В `preparation` остаётся только разогрев. Дополнительное поле `newton`
содержит его длину, бюджет и фактическую цену Ньютона, историю и
причину остановки. Если `newton.calls == 0`, показатели взяты из
последней строки разогрева. Обработчик `observe` получает первый F
и каждый внешний шаг Ньютона с общим номером по расходу F и Jv.

При `newton_acceptance=:direct` нужны `:transfer_newton`, причинное дополнение,
центры энергии и колец, `anderson=:fixed`, `check_pairs=true`, 225…1042 шага
подготовки и восемь свободных. Даже при раннем завершении разогрева бюджет
Ньютона равен `steps-224`. В него входит обязательный полный отклик F на
фактическом входе после разогрева. Каждая проба измеряется после ограничения
знака. Для приёма нужны измеримое число и строгое убывание R из
`linked_modular_step_score` хотя бы на долю 1e-4 α либо до R≤1. Выполненное
условие окна должно сохраниться. Для готовности подготовки нужны R≤1 и
прежний допуск семи невязок. В `newton.initial_direct` и `newton.direct`
хранятся начальная и последняя удержанная оценки. Все восемь свободных
откликов выполняются заново, с обязательной проверкой окна.

Все полевые стратегии сохраняют μ. При заданной глубине истории
от двух шагов до Ньютона применяется метод Андерсона с регистрацией
коррекции знака. По умолчанию `anderson=:fixed` сохраняет исходные
масштабы. При `:joint` вклады Γ, n, p, U, профиля и числа до коррекции
нормируются в текущем окне. При `:joint_floor` последние три знаменателя
ограничены снизу квадратами 10⁻¹⁰ kT, 10⁻¹⁰/√nz и 10⁻¹¹. Оба режима
требуют истории от двух шагов. Критерии свободной проверки не меняются.
`:none` требует нуля подготовительных шагов. `save_step(i,result)` получает
каждый свободный шаг до перехода к следующему. Данные не должны изменяться
обработчиком. Число шагов и все поправки видны в истории.
При `accelerator=:diagonal` подготовка в координатах с диагональными
источниками решает только требуемые диагонали L,P. Для M9 и M10
`accelerator=:block` использует два блочных прохода и свёртку по
пространственным парам с полной ковариацией. Для Ванье в E0, M1, M2 и S0…S3
`accelerator=:wannier` исключает повторное обращение для кинетик
при их построении из положительных амплитуд. Каждый свободный
шаг выполняется на полной цепи с исходными допусками и всеми токами.

При `history≥2` обработчик `save_history(window)` получает окно Андерсона
сразу после последнего шага подготовки. Для продолжения задать тот же
оператор, настройки и вход первого свободного шага вместе с
`resume_history=window`. Запрошенная длина `steps` включает уже выполненную
подготовку. Возвращаются только новые строки, нумерация сквозная.
Новый отсчёт свободных шагов начинается с нуля. Буферы окна при продолжении
переиспользуются. Для `transfer_newton` перенос окна недоступен.

При `quadrature=:adaptive` на каждом шаге, включая подготовку, составляется
новое правило по текущим инжекциям и потенциалу. Предел уточнения задаёт
`cell_level`, первая дуга имеет порядок `guard_order`. Непрошедшая проверку
квадратура прерывает отсчёт свободных шагов. Для всех моделей доступен
полный путь. На полосной БДД с `:diagonal` после компактной подготовки
каждый свободный шаг вне центра восстанавливает полные блоки по
скалярной рекурсии. В центре сохраняется исходное обращение.
Якобиан на сетке центров для адаптивной подстановки не используется.
При `cell_moments=true` каждый уровень учитывает M₁ и M₂, с проверкой
обеих кинетик и риска потери массы около граней энергетических ячеек.
`cell_candidate_limit` задаёт один предел списка для подготовки и свободных
шагов на панелях `:resonance`. Список обновляется на каждом входе.
На панелях `cell_rule=:resonance` опция `cell_support=:audit` проверяет
достижимость массы на каждой новой паре инжекций и потенциале. В журнале
сохраняется сводка, в свободном ответе также массивы экстремумов.
Вариант `cell_support=:refine` допускает один повторный выбор панелей
по пробным значениям на младшем правиле. Вложенное и основное правила
вычисляются вместе. Общий предел числа обращений не меняется.

Для `radial_rule=:rational` или `:gauss` пересчитывается общая мера по
площади кольца на каждом шаге. Используются исходные энергетические центры
и полные матрицы при подготовке и проверке. Критерий прямого сравнения и
незавершённый поиск полюсов учитываются при подсчёте свободной серии.
Порядки и размеры задаются только для выбранной квадратуры. Область
применения и значения по умолчанию совпадают с [`linked_modular_step`](@ref).
"""
function linked_modular_iterate(q,start;prepare::Symbol=:none,steps::Int=0,free::Int=1,
        blend::Float64=.5,check_pairs::Bool=false,observe=identity,save_step=nothing,
        accelerator::Symbol=:none,anderson::Symbol=:fixed,save_history=nothing,resume_history=nothing,
        newton_acceptance::Symbol=:raw,
        quadrature::Symbol=:centres,cell_level::Union{Nothing,Int}=nothing,
        guard_order::Union{Nothing,Int}=nothing,
        cell_rule::Symbol=:fejer2,cell_moments::Bool=false,cell_support::Symbol=:none,
        cell_candidate_limit::Int=4096,
        radial_rule::Symbol=:original,
        radial_order::Union{Nothing,Int}=nothing,radial_nodes::Union{Nothing,Int}=nothing,
        radial_rank::Union{Nothing,Int}=nothing,radial_inertia::Bool=false)
    prepare in (:none,:thermal,:damped,:charge,:transfer,:transfer_newton) &&
        (prepare===:none)==iszero(steps) &&
        0<=steps<=1049 && 1<=free<=1050-steps && 0<blend<=1 &&
        (prepare!==:thermal || iszero(q.line.shift)) &&
        (!(prepare in (:charge,:transfer)) || !iszero(q.line.shift)) ||
        throw(ArgumentError("неверный план подготовки или свободной серии"))
    _modular_validate_state(q,start)
    accelerator in (:none,:diagonal,:block,:wannier) || throw(ArgumentError("неизвестный метод подготовки"))
    compact = accelerator===:diagonal
    use_newton = prepare===:transfer_newton
    newton_acceptance===:raw || (newton_acceptance===:direct && use_newton &&
        check_pairs && free==8 && _MODULAR_TRANSFER_WARMUP<steps<=1042 && anderson===:fixed) ||
        throw(ArgumentError("неверный план прямой проверки Ньютона"))
    plan = _modular_cell_selection(q,quadrature,cell_level,guard_order,cell_rule,cell_moments,
        cell_support;cell_candidate_limit)
    radial = _modular_radial_selection(q,radial_rule,radial_order,radial_nodes,radial_rank,plan,accelerator,radial_inertia)
    joint = _modular_history_admission(q,steps,anderson,plan,radial)
    previous = 0
    if !isnothing(save_history) || !isnothing(resume_history)
        !use_newton && steps>=1 && q.storage.history>=2 ||
            throw(ArgumentError("для окна нужна подготовка с историей без Ньютона"))
        if !isnothing(resume_history)
            previous = get(resume_history,:completed,nothing)
            previous isa Int && 0<previous<steps ||
                throw(ArgumentError("длина подготовки должна превышать длину сохранённого префикса"))
        end
        (;nz,ne,nk) = q.op
        window = linked_modular_window_plan(nz,ne,nk,q.storage.history,steps,compact)
        needed = big(q.storage.required_bytes)+window.extra_bytes
        for extra in (joint,plan,radial)
            isnothing(extra) || (needed+=extra.extra_bytes)
        end
        needed<=q.max_bytes || throw(ArgumentError("недостаточно памяти для переноса истории"))
    end
    !isnothing(radial) && use_newton && throw(ArgumentError("радиальный шаг несовместим с Ньютоном"))
    isnothing(plan) || (!use_newton && accelerator in (:none,:diagonal)) ||
        throw(ArgumentError("адаптивная мера требует полной или диагональной подготовки без Ньютона"))
    use_newton && _modular_transfer_newton_plan(q,accelerator,steps;newton_acceptance)
    prep = accelerator===:block ? _modular_block_problem(q) :
        accelerator===:wannier ? _modular_wfast_problem(q) : q
    initial = compact ? _modular_compact(q,start) : start
    if use_newton
        all(a->all(>=(0),a) && any(>(0),a),(initial.n,initial.p)) ||
            throw(ArgumentError("transfer_newton требует две непустые неотрицательные инжекции"))
        warm = min(steps,_MODULAR_TRANSFER_WARMUP)
        state,records = _modular_prepare(prep,initial,:transfer,warm,blend,observe;anderson)
        state,newton = _modular_after_transfer(prep,state,records,steps,observe;newton_acceptance)
        calls = length(records)+newton.calls
    else
        state,records = _modular_prepare(prep,initial,prepare,steps,blend,observe,plan,radial;
            anderson,save_history,resume_history)
        calls = previous+length(records)
    end
    x = iszero(steps) ? start : compact ? _modular_expand(state) : state
    checks = NamedTuple[]
    result = nothing
    tail = 0
    for i in 1:free
        result = linked_modular_step(q,x;check_pairs,quadrature,cell_level,guard_order,cell_rule,cell_moments,
            cell_support,cell_candidate_limit,
            radial_rule,radial_order,radial_nodes,radial_rank,radial_inertia,
            accelerator=isnothing(plan) ? :none : accelerator)
        if i==1 && newton_acceptance===:direct
            isequal(newton.direct,_modular_newton_direct(result.metrics,q.line.shift)) ||
                error("первый свободный отклик не воспроизвёл удержанную оценку Ньютона")
        end
        failures = linked_modular_failures(result.metrics,q.line.shift)
        isnothing(plan) || append!(failures,result.cells.info.gates)
        isnothing(radial) || append!(failures,result.radial.info.gates)
        tail = isempty(failures) ? tail+1 : 0
        row = (;step=calls+i,mode=:free,metrics=result.metrics,
            mu=x.mu,failures,tail,current=copy(result.moments.current),profile=copy(result.profile))
        isnothing(plan) || (row=(;row...,cell=result.cells.info))
        isnothing(radial) || (row=(;row...,radial=result.radial.info))
        push!(checks,row)
        observe(row)
        isnothing(save_step) || save_step(i,result)
        x = result.fresh
    end
    stats = (;result,preparation=records,checks,tail,steps=calls+free)
    return use_newton ? (;stats...,newton) : stats
end

function _modular_prepare(q,x,prepare,steps,blend,observe,plan=nothing,radial=nothing;
        anderson=:fixed,save_history=nothing,resume_history=nothing)
    records,history = NamedTuple[],nothing
    capture = anderson===:fixed ? nothing : zeros(q.op.nz)
    previous = 0
    if !isnothing(resume_history)
        previous = resume_history.completed
        history = _modular_restore_window(q,x,resume_history,anderson,prepare===:thermal)
    end
    for i in previous+1:steps
        if !isnothing(radial)
            y,m,radial_info = _modular_radial_prepare(q,x,prepare,radial;capture)
        elseif !isnothing(plan)
            y,m,cell = _modular_cell_prepare(q,x,prepare,plan;capture)
        elseif prepare===:thermal
            y,m = _modular_thermal(q,x;capture)
        elseif prepare in (:charge,:transfer)
            y,m = _modular_charge_trial(q,x;extend=prepare===:transfer,capture)
        else
            y,m = _modular_damped(q,x,x.n;capture)
        end
        defects = isnothing(capture) ? nothing : _modular_history_defects(q,x,y,capture,m)
        x,history,info = _modular_trial(q,x,y,history,blend,prepare===:thermal;anderson,defects)
        row = (;step=i,mode=prepare,metrics=m,mu=x.mu,mixing=info)
        isnothing(plan) || (row=(;row...,cell))
        isnothing(radial) || (row=(;row...,radial=radial_info))
        push!(records,row)
        observe(row)
        _modular_preready(m) && (isnothing(plan) || cell.reason===:consistent) &&
            (isnothing(radial) || isempty(radial_info.gates)) && break
    end
    if !isnothing(save_history)
        row = last(records)
        save_history(_modular_export_window(history,row.step,row.mixing.coeff))
    end
    return x,records
end
