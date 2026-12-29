export linked_modular_phase_prepare, linked_modular_phase_exchange

# Отклик подготовки хранит только физические диагонали. Для второй
# правой части при коррекции числа передаём ту же дисперсию sigma.
function _modular_phase_response(q,x,sigma;seam=nothing)
    L,P = similar(x.n),similar(x.p)
    for (a,t) in enumerate(x.nodes)
        u = _modular_phase_slice(x,a)
        shifted = _modular_cell_problem(q,t)
        edge = isnothing(seam) ? nothing : selectdim(seam,3,a)
        v = _modular_diagonal_green(shifted,selectdim(sigma,4,a),u.n,u.p,u.U;seam=edge)
        copyto!(selectdim(L,4,a),v.L)
        copyto!(selectdim(P,4,a),v.P)
    end
    return (;L,P)
end

function _modular_phase_profile(q,L,weights)
    profile = zeros(q.op.nz)
    for (a,w) in enumerate(weights)
        profile .+= w .* _modular_charge(q,selectdim(L,4,a))
    end
    return profile
end

function _modular_phase_occupy!(q,x)
    for (a,t) in enumerate(x.nodes)
        op = _modular_cell_problem(q,t).op
        u = _modular_phase_slice(x,a)
        _modular_reoccupy!(op,u.n,u.p,u.mu)
    end
end

# На фиксированных Γ и U один скалярный корень на всех узлах.
# Индекс фазы меняется быстрее индекса энергии. На каждой паре
# берём обе ветви Ферми по абсолютной энергии до свёртки и Пуассона.
function _modular_phase_thermal!(q,x,data)
    (;op,units) = q
    (;L,P) = data
    na = length(x.nodes)
    en = Vector{Float64}(undef,na*op.ne)
    spectrum = zeros(length(en))
    for (a,t) in enumerate(x.nodes)
        en[a:na:end] .= op.en .+ t*op.step
        for k in 1:op.nk
            w = x.weights[a]*units.spin*op.wk[k]*op.step/(2π)
            @inbounds for e in 1:op.ne, i in 1:op.nz
                spectrum[(e-1)*na+a] += w*(L[i,e,k,a]+P[i,e,k,a])
            end
        end
    end
    mu,_ = _thermal_number(en,spectrum,op.kT,units.target_dimless)
    _modular_phase_occupy!(q,(;x...,n=L,p=P,mu))
    return mu
end

# Единственный коэффициент коррекции на весь прибор. Не допускается
# исправлять число отдельно на каждой несвязанной фазе.
function _modular_phase_transfer!(q,x,data,sigma,before)
    amount,extension = 0.,0.
    if abs(before-1.)>1e-14
        if before>1.
            amount = (before-1.)/before
            data.P .+= amount .* data.L
            data.L ./= before
        else
            trial = (;x...,n=zero(x.n),p=copy(x.p))
            _modular_phase_occupy!(q,trial)
            full = _modular_phase_response(q,trial,sigma)
            number(A) = sum(_modular_phase_profile(q,A,x.weights))
            available = number(full.L)
            if available>0 && 1. - before<=available*(1+1e-12)
                amount = -min(1.,(1. - before)/available)
                data.L .+= (-amount) .* full.L
                data.P .= (1+amount) .* data.P .+ (-amount) .* full.P
            else
                capacity = number(full.P)
                shortage = 1. - before - available
                capacity>0 && 0<shortage<=capacity*(1+1e-12) ||
                    throw(ArgumentError("полного спектра фаз недостаточно для пробы заряда"))
                amount,extension = -1.,min(1.,shortage/capacity)
                data.L .+= full.L .+ extension .* full.P
                data.P .= (1-extension) .* full.P
            end
        end
    end
    return (;amount,extension)
end

function _modular_phase_prepare_map(q,x,mode,fft;reduce_la=false,blocked_la=false,flux=false,overlap=nothing,
        number_transfer=:original,reuse_pairs=false,usage=nothing)
    sigma = _modular_phase_sigma(q,x,fft;reuse_pairs,usage)
    seam = flux ? zeros(q.op.ne,q.op.nk,length(x.weights)) : nothing
    data = _modular_phase_response(q,x,sigma;seam)
    before = sum(_modular_phase_profile(q,data.L,x.weights))
    mu = mode===:thermal ? _modular_phase_thermal!(q,x,data) : x.mu
    fields = flux ? _modular_phase_balance!(q,data,x.weights,seam;overlap) :
        mode===:transfer && number_transfer===:odds ? _modular_phase_charge_odds!(q,data,x.weights,before) :
        mode===:transfer ? _modular_phase_transfer!(q,x,data,sigma,before) :
        mode===:thermal ? (;dmu=abs(mu-x.mu)) : NamedTuple()
    profile = _modular_phase_profile(q,data.L,x.weights)
    after = sum(profile)
    mode===:damped || abs(after-1.)<=1e-10 ||
        error("не воспроизведено пробное число на общей мере фаз")
    U,g = _field_poisson(q.el,x.U,q.units.target_dimless,profile)
    fresh = (;x...,n=similar(x.n),p=similar(x.p),U,mu)
    wn = wp = width = 0.
    if !isnothing(overlap)
        pairs = _modular_overlap_data(data)
        src = _modular_diagonal_scatter(overlap.op,pairs.L,pairs.P;workers=q.workers,reduce_la,blocked_la,usage)
        for a in eachindex(x.nodes)
            out = _modular_phase_slice(fresh,a)
            copyto!(out.n,_modular_overlap_slice(src.n,length(x.nodes),a))
            copyto!(out.p,_modular_overlap_slice(src.p,length(x.nodes),a))
        end
    end
    for a in eachindex(x.nodes)
        out = _modular_phase_slice(fresh,a)
        if isnothing(overlap)
            L,P = selectdim(data.L,4,a),selectdim(data.P,4,a)
            src = reduce_la ? _modular_diagonal_scatter(q.op,L,P;workers=q.workers,reduce_la,blocked_la,usage) :
                _modular_prepare_scatter(q,L,P)
            copyto!(out.n,src.n)
            copyto!(out.p,src.p)
        end
        err = _modular_pair_errors(q.op,_modular_phase_slice(x,a),out)
        wn,wp,width = max(wn,err.wn),max(wp,err.wp),max(width,err.width)
    end
    m = (;I=mode===:thermal ? after : before,before,after,wn,wp,width,rP=g.r_P,
        dU=g.delta_U,mean=g.mean,fields...)
    all(isfinite,m) && all(isfinite,U) || error("нечисловая подготовка фаз")
    return fresh,m
end

# В обычной метрике Андерсона каждая фаза входит отдельным блоком.
# Одна история для обеих линий и U. В тепловой подготовке смешивается
# ширина, затем пара восстанавливается на своей энергии с новым μ.
function _modular_phase_trial(q,x,y,history,blend,thermal;
        regularize=false,depth=q.storage.history,real_history=false,number=nothing)
    if real_history
        z,history,info = _modular_phase_real_trial(q,x,y,history,blend,depth,regularize,number)
        thermal && _modular_phase_occupy!(q,z)
        return z,history,info
    end
    (;nz,ne) = q.op
    flat(z) = (;n=reshape(z.n,nz,ne,:),p=reshape(z.p,nz,ne,:),z.U,z.mu)
    z,history,info = _modular_trial(q,flat(x),flat(y),history,blend,false;regularize,depth)
    state = (;x...,n=reshape(z.n,size(x.n)),p=reshape(z.p,size(x.p)),z.U,z.mu)
    thermal && _modular_phase_occupy!(q,state)
    return state,history,info
end

"""
    linked_modular_phase_prepare(q,x;prepare=:thermal,steps=1,blend=0.5,
        regularize=false,depth=q.storage.history,reduce_la=false,blocked_la=false,flux_steps=0,
        real_history=false,overlap=nothing,number_transfer=:original,number_metric=false,
        reuse_pairs=false,spaced_history=false,charge_method=:legacy,report_usage=false,observe=identity)

Подготовка на фиксированных фазах. В нуле `:thermal` ищет общий μ по
всем энергиям, передаёт пофазные fA и (1−f)A в рассеяние, после смешивания
заново разделяет ширину. В поле `:damped` смешивает без коррекции,
`:transfer` дополнительно готовит один перенос заряда на весь профиль.
Глубину истории диагоналей `depth` проверяем по фазовому бюджету.
Если история полных матриц не используется, можно составить базовый
план с history=0 и задать глубину при подготовке. Возвращает `state`,
`records` и `anderson_metric`. Коэффициенты Андерсона подбираются без весов
колец и фаз (`:unweighted` или `:unweighted_with_number`, при отключённой
истории `:none`). Нормы `wn,wp,width` в журнале учитывают веса колец и
берутся по худшей фазе. Приёмку проверяют
отдельно через [`linked_modular_phase_step`](@ref) без коррекций.
При `blocked_la=true` и `reduce_la=true` на одной группе LA применяются
положительные полосы с блоком 128. Меняется только порядок суммирования
при подготовке. Свободный контроль использует отдельный вызов.

По умолчанию перенос числа использует `number_transfer=:original`.
В режиме `:transfer` можно выбрать `number_transfer=:odds`. После начального
баланса потоков это один множитель отношения L/P для всей меры. Сумма
L+P в каждом узле и нули обеих линий сохраняются. Недостижимое число
прерывает пробу. Свободное применение оператора не использует перенос.

При `reuse_pairs=true` на подготовительном шаге с непрерывной Γ
сравниваются все входы n,p целиком. Для совпадающих колец вычисляется
одна Σ с обоими внешними участками. Энергии в плоскости, функции Грина
и вклады колец остаются раздельными. Сравнение повторяется при каждом
новом входе. Свободный шаг всегда вычисляет Σ каждого кольца отдельно.

Для `spaced_history=true` в полевой пробе нужна вещественная история
глубины не меньше трёх. После заполнения последняя половина содержит
последовательные шаги. В более ранней половине постепенно остаётся
каждый второй шаг. Номера шагов сохраняются в `mixing.history_steps`.
Число столбцов, сами пробы и общая метрика не меняются.

При `number_metric=true` в режиме `:transfer` с вещественной историей
невязка Андерсона содержит также одно число N/N₀−1 до переноса заряда.
Его линейная комбинация записывается в `mixing.number_prediction`.
Правило переноса, входы после начального баланса и прямая проверка
не получают отдельного множителя по этой компоненте.

По умолчанию `charge_method=:legacy` сохраняет прежний контракт. Явные
методы требуют `:transfer`, `real_history=true` и глубину от двух.
`:anderson` воспроизводит исходный Андерсон, включая остановку по входу.
`:metric` включает `number_metric=true`, `:constrained` требует от истории
единичной суммы коэффициентов и нулевого прогноза по сырым числам. Для
`:krylov`, `:drift_krylov` и `:filling` на исходной LA после Андерсона допускаются до двух
проб с производной полной карты или только с переносом заполнения.
`:drift_krylov` выбирает шаг на тех же столбцах n,p,U, что `:krylov`.
При линейной нейтральности минимизирует полную невязку в полосе
|D| ≤ 10⁻¹¹. Если при исходной норме полоса недостижима, проверяет
95% радиуса доступного изменения D от прежнего минимума. В `charge.detail`
сохранены малая задача, интервал D при точном числе и отдельно с люфтом
10⁻¹¹, прогноз до и после ограничения шага, результат прямой проверки
или причина отказа. Изменение ветви ограничителя Γ запрещает замену.

Данные `records[j].charge` отделяют применение метода от его выбора.
При `checked=true` величины `Q=I(x)-1`, `D=I(F(x))-I(x)`, нормы и
готовность измерены на фактическом кандидате после смешивания, где
I — число в единицах донорного листа, F — свободная подстановка.
Финальная проверка обязательна. Порог 10⁻¹¹ относится к подготовке,
`exhausted` означает исчерпание числа шагов без готовности. Свободные
подстановки и их критерии остаются раздельными.

При `regularize=true` и пике Андерсона больше 50 увеличиваем диагональную
поправку в малой задаче до допустимых коэффициентов. Оставляем прямой
шаг, если невязка в исходной метрике не уменьшилась.
При `reduce_la=true` сначала складываем входы LA с весами колец, если
ядро одно на все кольца. Меняется порядок суммирования при подготовке.
Для положительного поля в начале `:transfer` можно выполнить `flux_steps`
шагов по потокам между блоками шириной LO. Все узлы блока получают
один множитель шансов заполнения с общей нормировкой по заряду. Вклад
шва и неупругие переходы берутся с исходной меры. История Андерсона
запускается после этих шагов, их число входит в `steps`.
При `real_history=true` история хранит вещественные диагонали. В метрике
по-прежнему учитываются Γ, n, p и U, в пробе достаточно n, p и U.
Параметр `overlap` включает отдельную LA на общей оси равных интервалов
из [`linked_modular_phase_overlap`](@ref), включая потоки между блоками.
При `report_usage=true` в каждой записи `usage` содержит число колец с
повторно использованной Σ и раздельные числа вызовов общей и блочной
свёрток LA. Счётчики относятся только к текущей подготовке.
"""
function linked_modular_phase_prepare(q,x;prepare::Symbol=:thermal,steps::Int=1,
        blend::Real=0.5,regularize::Bool=false,depth::Int=q.storage.history,
        reduce_la::Bool=false,blocked_la::Bool=false,flux_steps::Int=0,real_history::Bool=false,
        overlap=nothing,number_transfer::Symbol=:original,number_metric::Bool=false,
        reuse_pairs::Bool=false,spaced_history::Bool=false,charge_method::Symbol=:legacy,
        report_usage::Bool=false,observe=identity)
    if charge_method!==:legacy
        real_history && prepare===:transfer && steps>flux_steps && depth>=2 ||
            throw(ArgumentError("метод заряда требует :transfer с вещественной историей от двух"))
        number_metric && charge_method!==:metric &&
            throw(ArgumentError("метрика числа несовместима с выбранным методом заряда"))
        number_metric = charge_method===:metric
        !isnothing(overlap) && charge_method in (:krylov,:drift_krylov,:filling) &&
            throw(ArgumentError("проба с производной требует исходную LA"))
    end
    spaced_history && !(real_history && prepare===:transfer && steps>0 && depth>=3) &&
        throw(ArgumentError("разреженная история требует :transfer с вещественной историей от трёх"))
    reuse_pairs && !(steps>0 && get(x,:degree,0)>0) &&
        throw(ArgumentError("нужна подготовка с непрерывной Γ"))
    number_metric && !(real_history && prepare===:transfer && steps>0) &&
        throw(ArgumentError("метрика числа требует :transfer с вещественной историей"))
    number_transfer===:original || (number_transfer===:odds && prepare===:transfer && steps>0) ||
        throw(ArgumentError("отдельный перенос числа требует подготовку :transfer"))
    0<=depth<=24 || throw(ArgumentError("глубина истории фаз"))
    regularize && depth<2 && throw(ArgumentError("регуляризация требует историю"))
    steps>=0 && 0<blend<=1 &&
        (iszero(q.line.shift) ? prepare===:thermal : prepare in (:damped,:transfer)) ||
        throw(ArgumentError("неверная подготовка для поля или число шагов"))
    real_history && depth<2 && throw(ArgumentError("вещественная история требует глубину от 2"))
    _modular_phase_input(q,x;history=depth,real_history)
    isnothing(overlap) || _modular_overlap_admit(q,x,overlap,depth,real_history)
    if blocked_la
        reduce_la && steps>0 || throw(ArgumentError("блоки LA требуют подготовку с общей свёрткой"))
        _modular_la_block_admit(q,x,overlap,depth,real_history;charge_method)
    elseif charge_method!==:legacy
        (;nz,ne,nk) = q.op
        cost = linked_modular_phase_budget(nz,ne,nk,q.pad,q.workers,length(x.nodes);
            history=depth,degree=get(x,:degree,0),real_history,charge_method)
        required = big(q.storage.required_bytes)+cost.extra_bytes
        isnothing(overlap) || (required += overlap.plan.extra_bytes)
        required<=q.max_bytes || throw(ArgumentError("для проверки заряда нужно $required байт"))
    end
    if !iszero(flux_steps)
        prepare===:transfer && 0<flux_steps<steps ||
            throw(ArgumentError("баланс блоков допустим в начале переноса"))
        _modular_phase_cuts(q)
    end
    fft = _modular_phase_fft(q,x)
    history,records = nothing,NamedTuple[]
    indices = Int[]
    state = x
    for step in 1:steps
        flux = step<=flux_steps
        usage = report_usage ? (;reused_pairs=Ref(0),common_la_calls=Ref(0),blocked_la_calls=Ref(0)) : nothing
        y,m = _modular_phase_prepare_map(q,state,prepare,fft;reduce_la,blocked_la,flux,overlap,
            number_transfer,reuse_pairs,usage)
        if flux
            state = y
            mixing = (;peak=1.,coeff=[1.],clipped=0,amount=0.)
        else
            selected = spaced_history ? _modular_phase_window!(history,indices,depth,step,flux_steps) : nothing
            state,history,mixing = _modular_phase_trial(q,state,y,history,Float64(blend),
                prepare===:thermal;regularize,depth,real_history,number=number_metric ? m.before-1. : nothing)
            spaced_history && (mixing = (;mixing...,history_steps=selected))
        end
        stop = !flux && _modular_preready(m)
        if charge_method!==:legacy
            result = _modular_phase_charge_candidate(q,state,history,mixing,m,records,fft;
                method=charge_method,step,steps,flux,overlap)
            state,mixing,stop = result.state,result.mixing,result.stop
        end
        row = (;step,mode=prepare,metrics=m,state.mu,mixing)
        charge_method===:legacy || (row=(;row...,result.charge))
        report_usage && (row = (;row...,usage=map(x->x[],usage)))
        push!(records,row)
        observe(row)
        stop && break
    end
    _modular_phase_input(q,state;history=depth,real_history)
    anderson_metric = depth<2 || iszero(steps) ? :none :
        number_metric ? :unweighted_with_number : :unweighted
    return (;state,records,anderson_metric)
end

"""
    linked_modular_phase_exchange(q,x;fraction=0.01)

Второй полевой старт при общей Γ и U. Одна линейная замена заполнения
во всех фазах с коэффициентами обмена, рассчитанными из двух прямых
листовых чисел на этом же входе. Сохраняет именно исходное число, даже
если оно не равно цели. Возвращает независимую пару и отчёт `(;state,report)`.
"""
function linked_modular_phase_exchange(q,x;fraction::Float64=0.01)
    !iszero(q.line.shift) && 0<fraction<1 ||
        throw(ArgumentError("обмен требует ненулевого поля и доли между нулём и единицей"))
    sigma = linked_modular_phase_sigma(q,x)
    data = _modular_phase_response(q,x,sigma)
    number,holes = map(A->sum(_modular_phase_profile(q,A,x.weights)),(data.L,data.P))
    total = number+holes
    min(number,holes)>0 && isfinite(total) || throw(ArgumentError("нужны обе непустые кинетики"))
    a,b = fraction*(holes/total),fraction*(number/total)
    state = deepcopy(x)
    for j in eachindex(x.n,x.p)
        state.n[j],state.p[j] = _modular_exchange_pair(x.n[j],x.p[j],a,b)
    end
    delta(l,r) = norm(l-r)/max(norm(l),norm(r),floatmin(Float64))
    delta_n,delta_p = delta(x.n,state.n),delta(x.p,state.p)
    min(delta_n,delta_p)>128eps(Float64) || throw(ArgumentError("неразличимый второй старт"))
    return (;state,report=(;fraction,number,holes,a,b,delta_n,delta_p))
end
