# Известную Γ берём прямо из инжекций. В почти пустых хвостах
# восстановление через i(Σ−Σ†) может потерять положительность.
function _bdd_occupy!(n,p,G,w)
    for k in axes(G,4),(j,e) in enumerate(w.centre)
        @views begin
            n[:,:,j,k] .= w.f[e].*G[:,:,j,k]
            p[:,:,j,k] .= w.fb[e].*G[:,:,j,k]
        end
    end
    return nothing
end

# Тепловой корень меняет заполнение, но не ширину. Перед свободным
# шагом обе фактические инжекции из предыдущей подстановки неприкосновенны.
function _bdd_causal_update(ctx,op,rule,kT,state,workers,mode;thermal_scattering=:direct)
    return _bdd_causal_sample(ctx,op,rule,kT,state,workers,mode;thermal_scattering).result
end

function _bdd_causal_sample(ctx,op,rule,kT,state,workers,mode;thermal_scattering=:direct)
    (;chain,basis,el) = ctx
    (;r,n,p,h,U,mu) = state
    w = _field_split_weights(rule,mu,kT,get(ctx,:drive_shift,0))
    K = _field_energy_defect(n,p,w)
    X = (;r,n,p,h,U)
    roots = 0
    if mode===:neutral
        K.kms<=1e-10 || throw(ArgumentError("не пройдена тепловая связь инжекций"))
        sigma = _field_full_sigma(X)
        root = _field_frozen_root(ctx.p,chain,basis,w,kT,sigma,U,el,workers)
        mu = root.mu
        roots = length(root.history)
        w = _field_split_weights(rule,mu,kT,0)
        occupied,vacant = similar(n),similar(p)
        _bdd_occupy!(occupied,vacant,n+p,w)
        X = (;r,n=occupied,p=vacant,h,U=root.U)
    elseif mode!==:free
        throw(ArgumentError("неизвестный шаг нулевого поля"))
    end
    (;lo,U,G,q,direct,spec,kin,src,psd,source,anti) = _field_energy_response(ctx,w,X,workers)
    if mode===:neutral
        norm(direct-root.profile,1)<=1e-10 ||
            error("плотность кинетики не воспроизвела тепловой корень")
    end
    sources = if thermal_scattering===:real
        _bdd_thermal_inject(op,w,rule,mu,kT,lo,workers)
    else
        _field_energy_inject(op,w,rule,mu,kT,lo,workers;paired=_field_paired(ctx))
    end
    fresh = (;sources.n,sources.p,U,mu)
    moments = _field_moments(ctx.p,w,chain,lo,(;anti),X,fresh)
    currents = _bdd_flow(moments.current,moments.direct,moments.flux,source,moments.balance)
    chk = _field_energy_defect(fresh.n,fresh.p,w)
    wn = _field_norm_ratio(X.n,fresh.n,ctx.p.wk)
    wp = _field_norm_ratio(X.p,fresh.p,ctx.p.wk)
    width = _field_norm_ratio(X.n+X.p,fresh.n+fresh.p,ctx.p.wk)
    data = map(a->reshape(a,ctx.p.nz,ctx.p.nk),q.zero_measure)
    minimum_psd = min(minimum(psd),minimum(_field_positivity((fresh.n,fresh.p),workers)))
    metrics = (;I=q.direct_number,H=q.number,L1=q.direct_difference,rP=G.r_P,
        mean=G.mean,dU=G.delta_U,wn,wp,width,psd=minimum_psd,
        kms=max(K.kms,kin.kms,src.kms,chk.kms),jump=kin.jump,
        window=maximum(spec),roots)
    result = (;used=X,fresh,used_mu=mu,rule,metrics,data,currents)
    return (;result,w,lo)
end

function _bdd_check_limiter(interpolation,restart,limiter)
    (limiter===:dyadic || (limiter===:continuous && interpolation===:hermite5)) ||
        throw(ArgumentError("ограничитель Γ требует сплайна Эрмита"))
    isnothing(restart) || (restart isa NamedTuple && get(restart,:limiter,:dyadic)===limiter) ||
        throw(ArgumentError("изменён ограничитель Γ при рестарте"))
end

function _bdd_mark_limiter(result,limiter)
    limiter===:dyadic && return result
    return (;result...,limiter,fresh=(;result.fresh...,limiter))
end

function _bdd_causal_input(ctx,kT,base,seed,m,workers,restart;interpolation=:linear,limiter=:dyadic)
    interpolation in (:linear,:hermite5) || throw(ArgumentError("неизвестное продолжение Γ"))
    if isnothing(restart)
        (;lower,h,U,mu) = seed
        w = _field_split_weights(base,mu,kT,0)
        a = _field_initial(lower,h,U,w)
        minimum(_field_positivity((a.n,a.p),workers))>=-1e-10 ||
            throw(ArgumentError("отрицательная начальная ширина"))
        (;sub,X) = _field_energy_start(a.n,a.p,U,base,mu,kT,m,workers)
        return sub,(;X...,mu)
    end
    rule = (;base...,length=base.length*m,first=base.first*m,pad=base.pad*m,
        step=base.step/m,y=base.y*m)
    restart isa NamedTuple && keys(restart) in ((:n,:p,:U,:mu),(:n,:p,:U,:mu,:limiter)) ||
        throw(ArgumentError("нет обеих инжекций, потенциала или общего μ"))
    (;n,p,U,mu) = restart
    n isa Array{ComplexF64,4} && p isa Array{ComplexF64,4} &&
        size(n)==size(p)==(ctx.p.r,ctx.p.r,rule.length,ctx.p.nk) &&
        U isa Vector{Float64} && length(U)==ctx.p.nz && all(isfinite,U) &&
        abs(dot(U,ctx.el.grids.wˣ))<=1e-10sum(ctx.el.grids.wˣ) && mu isa Float64 && isfinite(mu) ||
        throw(ArgumentError("неверное состояние нулевого поля"))
    lines = interpolation===:linear ? linked_causal_lines(n,p,rule.y;workers) :
        _smooth_causal(n,p,rule.y,workers;limiter)
    return rule,(;lines...,U,mu)
end

function _bdd_causal_context(p,chain,thermal,lower,electrostatics,kT,Ω,stride,grid,
        thermal_scattering,verify_transfer)
    base,shift,h = _field_contour(thermal,p,chain,electrostatics,kT,Ω,stride)
    lower.passed && lower.free_count>=8 && size(lower.used)==size(h) &&
        all(isfinite,lower.used) || throw(ArgumentError("не проверена нижняя линия"))
    chain = _field_centres(chain,electrostatics.grids)
    op = _matsubara_scattering(p,Ω,kT;grid)
    op.transfer.omega==thermal.omega && op.transfer.moment==thermal.moment ||
        throw(ArgumentError("изменена тепловая сетка"))
    ctx = (;p,chain,basis=_field_frame(chain),el=electrostatics,thermal_scattering,verify_transfer)
    return (;base,h,ctx,op,shift)
end

"""
    linked_bdd_causal_step(p,chain,thermal,lower; thermal_energy,phonon_energy,
        electrostatics,stride,grid=:standard,workers=Threads.nthreads(:default),
        subdivisions=1,mode=:neutral,interpolation=:linear,restart=nothing,
        area_order=0,area_rule=:gauss,area_stencil=5,storage=nothing,
        width_mix=1.0,thermal_scattering=:direct,limiter=:dyadic,area_refine=false,compare_refinement=false,
        prepare_steps=0,prepare_history=0,prepare_metric=:width,verify_transfer=false,radial_order=0,
        prepare_charge=false,drive_boundary=:window,prepare_kinetic=false,kinetic_budget=nothing,
        prepare_constrained=false,source_steps=0,source_history=0,source_budget=source_steps,
        contour_charge=false)

Исследовательская подстановка на единой мере энергии. Из проверенной нижней
линии БДД строится одна непрерывная ширина и обе причинные линии.
По умолчанию при `:neutral` для заданной ширины совместно определяются
μ и периодический U по прямому числу. Обе кинетики дают новый заряд и
обе инжекции всех каналов. На общей квадратуре каждая следующая Γ
начинает с полного шага по U. При колебаниях скалярная секущая уменьшает
шаг. Тогда `potential_factors` содержит доли прямых поправок, включая
единичные. Если по измеренному сжатию полной невязки оставшихся вызовов
недостаточно, применяется векторная секущая ранга до пяти. В этом случае
вместо `potential_factors` выдается `potential_trace` с входами U, прямыми
невязками D, профилями заряда, μ, ошибками и способом прихода на каждом
вызове. Успех требует прямой проверки на фактическом входе за 20 оценок.
При `:free` входные μ,U,n,p сохраняются.
Передайте `fresh` как `restart` с тем же входом и той же мерой.
Первичное состояние использует исходные линейные шапки при обоих выборах.
Для пересобранной Γ выберите `:linear` или `:hermite5`. Во втором случае
кусочные полиномы пятой степени имеют общие первые и вторые производные
на стыках. Наклоны и кривизна ограничены по положительности контрольных
матриц Безье. При `limiter=:dyadic` используется ряд 1, 1/2, …, 1/64, 0.
Для `:hermite5` можно задать `limiter=:continuous`. При ограничении обеих
производных по четырём контрольным матрицам правый конец допустимого
интервала оценивается снизу за 45 шагов бисекции с относительным запасом
10⁻¹⁰. Сохраняйте это значение `limiter` из `fresh` при каждом рестарте,
включая переход с центров на квадратуру. Без поля `restart.limiter`
используется прежний выбор `:dyadic`. Матрицы обеих инжекций в самих узлах сохраняются.
Число частей исходного интервала — 1, 2 или 4, правило центров. Меры
T,D,I,FA имеют размер координата × кольцо в единицах целевого листа.
Параметр `radial_order` от 1 до 128 задаёт среднее по κ² от первого
теплового корня на площади до свободного шага. Для рестарта передайте
`result.radial` в `restart.radial`. При нуле сохраняется узловой путь.
Режим `:driven` задаёт прямой шаг при ненулевом смещении периода.
Нужен повторный вход на равномерной мере `:midpoint`. Сохраняются обе
инжекции, U и μ. Сдвиг равен `subdivisions` исходным сдвигам. В метриках
KMS измеряет отклонение от равновесия и в поле не накладывается.
Пуассон решается после суммирования прямого заряда всех позиций.
В `fresh.drive_shift` хранится сдвиг для проверки следующего входа.
При `verify_transfer=true` на каждой позиции независимо выполняется
полевой проход с теми же источниками, без подбора заряда.

`energy_groups` описывает разрешённые переходы на одной позиции
энергетической квадратуры. Вершина j от 1 до `n` принадлежит группе
`labels[mod1(j,period)]`. Сдвиги заданы в шагах текущего окна,
`stride` равен нулю без поля. Связность не определяет величину обмена,
ранг или связь разных позиций и колец. На выбор шага она не влияет.

По умолчанию `drive_boundary=:window` оставляет своё окно периодов у каждой
энергии. При `:shared` все энергии, связанные сдвигом, имеют общие концы.
За каждым краем полной сетки своего класса добавляются `chain.periods÷2`
периодов без источников. Варианты `:window_paired` и `:shared_paired`
дополнительно исключают из свежих инжекций переходы без обратного
уравнения на рабочей полосе. Варианты требуют `verify_transfer=true`
и неизменны при рестарте поля. Для нестандартного варианта в повторный
вход передайте также `fresh.drive_boundary`. В нуле действует прежний путь.

При явной подготовке `mode=:driven, prepare_charge=true, verify_transfer=true`
сначала измеряются прямое число I и отклик на f(E)p во всех позициях.
При избытке переносится доля n в p, при недостатке доля f(E)p в n.
Одна доля для всей меры сохраняет Γ и обе причинные линии. После этого
выполняется полный шаг и проверяется число I. В `transfer.charge` записаны
ошибка до коррекции в единицах дозы, тепловой и выбранный отклики,
доля, две исходные невязки и относительные изменения обеих инжекций.
Шаг с такой меткой относится к подготовке и при нулевой поправке.
Для прямого продолжения передайте свежие источники и отключите подготовку.

При `prepare_kinetic=true` требуется `mode=:driven`, `drive_boundary=:shared_paired`,
`verify_transfer=true` и явный `kinetic_budget` в байтах для полосы и её LU.
Вместо скалярной подготовки решается кинетическая задача при фиксированных
Γ, дисперсии и U с одной строкой прямого числа. После проверки допустимости
обеих инжекций заново вычисляются отклик и потенциал по прямому профилю.
В `transfer.kinetic` сохраняются исходные невязки и физические доли
`positions[j].x[k+nk*(i-1)]`. Множители относятся к линейной задаче
до ограничения заполнений. Последующий шаг без подготовки обязателен
для оценки невязок при новом потенциале.

При `prepare_constrained=true` на той же общей цепи выполняется один
шаг с условием на прямое число. Колонки (1−f)n и fp вычисляются до
переноса через контакты. Сохраняются исходные отклики и полный след
в `transfer.constrained`. Подготовки заряда, кинетики и совместного
шага взаимоисключающие. Для движения без поправок все три отключите.

При `source_steps>0` задаётся предельное число подготовительных шагов
обеих инжекций и U. Нулевая глубина `source_history` отключает прогноз.
При глубине от двух проба с историей принимается только при снижении
максимальной невязки. Отклонённая проба входит в `source_budget`.
Каждый вызов начинает с пустой истории и свежей пары родителя. В
`source_preparation` возвращаются вход последней пробы до переноса и
журнал. Повтор для записи результата и свободные шаги считаются отдельно.

При `area_order=0` используются центры. Для квадратуры Гаусса порядка
2, 4, 6 или 8 на каждой половине интервала задайте `area_order`,
`:hermite5` и `storage=(;put,get)`. Начать можно с прежних инжекций
на центрах в режиме `:neutral`. Сохраните возвращённые узлы `nodes`
с относительными сдвигами `phase` и положительными весами `weight`.
Для равномерных сдвигов задайте `area_rule=:midpoint`. Здесь допустимы
также порядки 12, 16 и 24. Производные по сохранённой мере вычисляются
по пяти или семи отсчётам (`area_stencil`). При начальном переходе с
центров сплайн исходной ширины всегда использует пять отсчётов.
В следующей подстановке передайте `restart=(;get,U,mu,order,area_rule,area_stencil)`
с доступом к предыдущему буферу той же меры. Для `:gauss` и пяти отсчётов
последние два поля можно опустить. На одну позицию j метод
`put(name,j,k,A)` копирует матрицы в выходной буфер, `get(name,j,k)`
возвращает свежий Array комплексных чисел двойной точности. Имена
`:r,:n,:p,:h,:fresh_n,:fresh_p`. Для k=0 форма ранг × ранг × энергия
× кольцо, для k>0 форма ранг × ранг × энергия на одном кольце.
Поле `observe` буфера может принимать результаты каждой позиции. Обе инжекции прошлого шага читаются как `:fresh_n,:fresh_p`.
При `area_refine=true` на повторном тепловом шаге с `:midpoint`
удвойте `area_order` относительно `restart.order`. Обе причинные
линии и положительная ширина в новых точках вычисляются по одному
сплайну старой Γ. Обычный рестарт из результата сохраняет новую меру.
Уточнение несовместимо со смешиванием и со свободным шагом.
При `compare_refinement=true` перед поиском нового корня сравниваются
тепловые профили fA на обеих квадратурах по одному сплайну свежей Γ
из предыдущего шага при прежних μ,U. В `frozen` возвращаются оба профиля
и L¹ разности в N₀. Это контроль площади при фиксированном состоянии.
На повторном тепловом шаге с равномерной мерой можно сначала выполнить
`prepare_steps` подстановок на действительной оси с общей вещественной Γ.
Среднее входа и выхода с долей 1/2 для Γ и U можно ускорить скользящей
историей Андерсона `0 < prepare_history <= prepare_steps`. При нуле
истории остаётся простое усреднение. По умолчанию метрика Андерсона
определяется по Γ. При `prepare_metric=:joint` и ненулевой истории
добавляются невязки обеих тепловых инжекций при корне каждой подстановки,
потенциала, полного числа при входном μ и профиля относительно входного
уравнения Пуассона. Каждый ненулевой блок нормирован по наибольшей норме
в окне истории. В журнале `wn_thermal`, `wp_thermal` относятся ко всей полосе,
`dU` в E₀ и `profile_L1` в N₀. Эти оценки не заменяют проверки худшей
позиции и L¹(T+D−I) в полном шаге. Экстраполяция принимается только
при положительной определённости всех блоков Γ. Если хотя бы один
конечный блок не проходит проверку Холецкого, Solver до четырёх раз
делит пополам отклонение от простого усреднения. Для Γ и U действуют
одни веса, на каждой пробе `c = (c + e_m)/2`, где `e_m` выбирает
последний прямой шаг. После четырёх отказов или при нечисловой Γ
остаётся простое усреднение. Возвращаются `preparation.state` с энергиями
по первой оси и верхним треугольником по второй, а также `preparation.log`
с невязкой до смешивания и числом при входном μ. Необязательный
`storage.prepare` наблюдает каждую подстановку без копирования буферов.
В событии `backtracks` равен числу делений, включая неудачные пробы.
В журнал попадают фактические веса `row.c`. Поле `row.accepted` сообщает,
сохранена ли экстраполяция после проверки.

Варианты `:joint_floor` и `:contour_floor` сохраняют правила `:joint`
и `:contour`, ограничивая вес малых невязок. Для поправки U, профиля
и числа до подбора μ знаменатель не меньше квадрата масштаба из
`linked_bdd_width_limits(kT,nz)`. Нормировки Γ, n, p остаются прежними.
На каждом шаге `row.floor.denominators` содержит шесть знаменателей
в порядке Γ, n, p, U, профиль, число. Нулевой кинетический блок получает
ноль и пропускается. Три флага `row.floor.limited` отмечают увеличение
знаменателя U, профиля и числа. Поле `row.limited` относится к сплайну Γ.

При `prepare_metric=:guarded` с ненулевой историей веса определяются по Γ.
После проверки положительности Solver выполняет две дополнительные тепловые
подстановки с одним входным μ, от прямой смеси и от экстраполяции.
В `guard_reference` и `guard_proposal` записаны относительные невязки Γ, n, p,
максимум изменения U, |Iold−1| до нового корня, L¹ профиля и |rP|.
Рост любой величины возвращает прямую смесь. Без сравнения оба массива пусты.

При `contour_charge=true` в нуле профиль Пуассона складывается из T, D
и двух вертикальных сторон. Включайте эту меру на повторном
`mode=:neutral` с `prepare_metric=:contour` или `:contour_floor`, положительной историей,
`area_rule=:midpoint`, `thermal_scattering=:direct`, без `area_refine`
и `width_mix`. На каждой подстановке по входным Γ и U решается общий μ.
В `row.contour` записаны T, остаток B·A на оси, стороны и прямое число
на том же входе при найденном μ. В `row.Iold` и `row.I` записаны
контурные числа до и после выбора μ. Веса Андерсона определяются
как в `:joint` или `:joint_floor` соответственно. После обновления Γ и U
заново вычисляются обе кинетики.
На этом проходе и при `mode=:free` нет подбора μ. Оставляйте
`contour_charge=true` в вызове и в рестарте из `fresh`. В `contour`
возвращаются фактические `Q,profile,left,right`, оценка ошибки сторон
`side_bound`, невязки Пуассона и `direct_U` для сравнения. Новый
`fresh.U` вычисляется по контурному профилю. Прежние `data` и `metrics`
сохраняют прямые измерения. Этот вариант не применим в поле.

При `prepare_metric=:root` нужны история 3 и прямое рассеяние. Каждая
проба Γ выполняет полный тепловой корень при собственных μ,U. Андерсон
применяется только к Γ. Требуется уменьшение максимума относительных
невязок n, p и Γ по позициям. На каждом направлении допускается до
четырёх делений шага. При отказе экстраполяции история сбрасывается
и проверяется прямое направление. В журнале сохраняются исходный корень
и принятые состояния, при остановке также повтор последнего корня.
`status` различает `:sources` при максимуме до 10⁻⁸, `:limit` при исчерпании
числа обновлений и `:stalled` при отсутствии снижения. В `area` записана
L¹(T−FA) в N₀. Это отдельная проверка от свободного шага и массы спектра.
История начинается заново при каждом вызове. После подготовки выполняется
полный контрольный тепловой шаг на обеих линиях с собственными μ и U.
Подготовка исключает одновременные `width_mix`, `area_refine` и `:free`.
На повторной квадратуре в режиме `:neutral` можно задать долю
`0 < width_mix < 1` новой ширины. Тогда `restart.get` читает также
`:n,:p` предыдущего входа. Обе дисперсии строятся заново по выпуклой
комбинации ширин. После этого μ и U определяются как обычно. Смесь
не переносится в свободную подстановку. По умолчанию доля равна 1.
Для теплового корня можно выбрать `thermal_scattering=:real`. В этом
режиме после двух кинетик проверяется тепловая связь L и P. Обе свежие
инжекции вычисляются за одно применение ядра к вещественной симметричной
матрице L+P. При `:free` разрешён только обычный вариант `:direct`.
При `verify_transfer=true` на свободном шаге квадратуры перепроверяются
входы, плотности, обе инжекции, ток и мощности каждой позиции при V=0
на полевом Дайсоне до коррекции. Проверка не аттестует последующее
обновление дисперсии или шаг при ненулевом напряжении.
В результате `used` и `fresh` при квадратуре содержат общие U и
обновлённый μ в `fresh`. Остальные матрицы находятся в новом буфере.
Число и L¹ считаются после интегрирования, для матричных невязок
возвращаются худшие значения по всем позициям.
В `currents` возвращаются токи обеих линий вместе (`current`) и на
действительной оси (`direct`), локальный источник `source` от входной Σ
и невязка `equation=diff(direct)-source` в А/см². Поток энергии `flux`
и мощности в `balance` даны в Вт/см². Для `used` и `fresh` сравниваются
обе пары инжекций на одной фактической кинетике. В `seam_L1` и
`continuity_L1` модуль берётся до суммирования по фазам.
Энергии и потенциал в E₀. Дефект `window` учитывает только полосу.
Результат не удостоверяет спектральную массу или физическую приёмку.
"""
function linked_bdd_causal_step(p::LinkedProblem,chain,thermal,lower;
        thermal_energy,phonon_energy,electrostatics,stride,grid=:standard,
        workers=Threads.nthreads(:default),subdivisions=1,mode=:neutral,
        interpolation=:linear,restart=nothing,area_order=0,area_rule=:gauss,area_stencil=5,
        storage=nothing,width_mix=1.0,thermal_scattering=:direct,limiter=:dyadic,area_refine=false,compare_refinement=false,
        prepare_steps=0,prepare_history=0,prepare_metric=:width,verify_transfer=false,radial_order=0,
        prepare_charge=false,drive_boundary=:window,prepare_kinetic=false,kinetic_budget=nothing,
        prepare_constrained=false,source_steps=0,source_history=0,source_budget=source_steps,
        contour_charge=false)
    driven = mode===:driven
    workers isa Int && workers>0 && subdivisions isa Int && subdivisions in (1,2,4) &&
        (mode===:neutral || ((mode===:free || driven) && !isnothing(restart))) &&
        interpolation in (:linear,:hermite5) && all(x->x isa Real && !(x isa Bool) && isfinite(x) && x>0,
        (thermal_energy,phonon_energy)) || throw(ArgumentError("параметры причинного шага"))
    driven && !(area_order!==0 && area_rule===:midpoint && restart isa NamedTuple &&
        hasproperty(restart,:get) && width_mix===1. && area_refine===false && prepare_steps===0) &&
        throw(ArgumentError("поле требует повторной равномерной меры без подбора Γ"))
    verify_transfer isa Bool && (!verify_transfer || ((mode===:free || driven) && area_order!==0)) ||
        throw(ArgumentError("передача в поле проверяется на свободном шаге квадратуры"))
    prepare_charge isa Bool && (!prepare_charge || (driven && verify_transfer)) ||
        throw(ArgumentError("прямая подготовка числа требует полевого шага с проверкой переноса"))
    _bdd_drive_boundary(drive_boundary,driven,verify_transfer,restart)
    _area_kinetic_control(prepare_kinetic,kinetic_budget,driven,verify_transfer,drive_boundary,prepare_charge)
    _area_constraint_control(prepare_constrained,driven,verify_transfer,drive_boundary,
        prepare_charge,prepare_kinetic,limiter)
    _source_controls(source_steps,source_history,source_budget,prepare_constrained)
    _bdd_contour_control(contour_charge,prepare_metric,mode,area_rule,area_order,restart,
        thermal_scattering,area_refine,width_mix)
    _bdd_check_limiter(interpolation,restart,limiter)
    (thermal_scattering===:direct || (mode===:neutral && thermal_scattering===:real)) ||
        throw(ArgumentError("общая свёртка доступна только при тепловой подготовке"))
    width_mix isa Float64 && (area_order!==0 || width_mix==1.) ||
        throw(ArgumentError("смешивание Γ требует общей квадратуры"))
    area_refine isa Bool && (!area_refine || (area_order!==0 && width_mix==1.)) ||
        throw(ArgumentError("уточнение требует квадратуры без смешивания"))
    compare_refinement isa Bool && (!compare_refinement || area_refine) ||
        throw(ArgumentError("сравнение fA требует удвоенной меры"))
    metric=_width_prepare_metric(prepare_metric)
    prepare_steps isa Int && prepare_history isa Int && 0<=prepare_history<=prepare_steps &&
        (metric===:width || (metric===:root && prepare_history==3 && thermal_scattering===:direct) ||
            ((metric===:joint || metric===:guarded || metric===:contour) &&
                prepare_history>0)) &&
        (prepare_steps==0 || (mode===:neutral && area_order!==0 && area_rule===:midpoint &&
          !area_refine && width_mix==1. && restart isa NamedTuple && hasproperty(restart,:get))) ||
        throw(ArgumentError("подготовка Γ требует повторной равномерной меры без смешивания"))
    if area_order===0
        radial_order===0 && isnothing(storage) && area_rule===:gauss && area_stencil===5 ||
            throw(ArgumentError("неожиданные параметры квадратуры"))
    else
        _area_check(restart,area_order,interpolation,mode,storage,area_rule,area_stencil;area_refine)
    end
    kT,Ω = Float64(thermal_energy),Float64(phonon_energy)
    (;base,h,ctx,op,shift)=_bdd_causal_context(p,chain,thermal,lower,electrostatics,kT,Ω,
        stride,grid,thermal_scattering,verify_transfer)
    drive_shift=driven ? Base.checked_mul(shift,subdivisions) : 0
    if restart isa NamedTuple && hasproperty(restart,:drive_shift)
        driven && restart.drive_shift===drive_shift ||
            throw(ArgumentError("изменён сдвиг поля при рестарте"))
    end
    if driven
        drive_boundary!==:window && iszero(drive_shift) &&
            throw(ArgumentError("вариант границ требует ненулевого сдвига"))
        ctx=(;ctx...,drive_shift,drive_boundary)
    end
    op,support=_field_watch_scatter(op)
    if area_order!==0
        ctx=_bdd_radial_context(ctx,op,radial_order,restart)
        result=_bdd_area_step!(storage,ctx,op,base,kT,restart,subdivisions,area_order,mode,
            workers,area_rule,area_stencil,width_mix;limiter,area_refine,compare_refinement,
            prepare_steps,prepare_history,prepare_metric,prepare_charge,kinetic_budget,prepare_constrained,
            source_steps,source_history,source_budget,contour_charge)
    else
        seed = (;lower=lower.used,h,U=thermal.potential,thermal.mu)
        rule,state = _bdd_causal_input(ctx,kT,base,seed,subdivisions,workers,restart;interpolation,limiter)
        result=_bdd_causal_update(ctx,op,rule,kT,state,workers,mode;thermal_scattering)
    end
    if driven
        voltage=drive_shift*result.rule.step
        result=(;result...,drive_shift,voltage,fresh=(;result.fresh...,drive_shift))
        if drive_boundary!==:window
            result=(;result...,drive_boundary,fresh=(;result.fresh...,drive_boundary))
        end
    end
    energy_groups=_field_energy_groups(result.rule.length,drive_shift,support.shifts,support.active)
    result=_bdd_radial_result(ctx,_bdd_mark_limiter((;result...,energy_groups),limiter))
    return thermal_scattering===:direct ? result : (;result...,thermal_scattering)
end
