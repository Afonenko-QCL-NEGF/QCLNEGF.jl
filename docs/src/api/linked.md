```@meta
CurrentModule = QCLNEGF
```

# Связанные периоды

Для конечной цепочки периодов обращайтесь к функциям через
`QCLNEGF.LinkedTransport`. Выберите операцию по задаче.

| Задача | Операция |
|---|---|
| Тепловое равновесие на мнимой оси | [`LinkedTransport.linked_matsubara_equilibrium`](@ref) |
| Продолжение тепловой цепи БДД в поле с периодическим Хартри | [`LinkedTransport.linked_matsubara_field`](@ref) |
| Тепловое равновесие на вещественной оси | [`LinkedTransport.linked_equilibrium`](@ref) |
| Проверка при фиксированном химпотенциале | [`LinkedTransport.linked_free_step`](@ref) |
| Транспорт с независимыми заполнениями L и U | [`LinkedTransport.linked_field_step`](@ref) |
| Чувствительность к положению узлов энергии | [`LinkedTransport.linked_field_phase`](@ref) |
| Интегрирование внутри ячеек энергии | [`LinkedTransport.linked_field_quadrature`](@ref) |
| Отображение с проекцией заполнения | [`LinkedTransport.linked_fresh_map`](@ref) |
| Уточнение и перенос состояния | [`LinkedTransport.advance_linked`](@ref) |

При переносе состояния между сетками проверяйте погрешность проекции
отдельно от невязки итерации.

## Геометрия и построение задачи

```@docs
LinkedTransport
LinkedTransport.LinkedProblem
LinkedTransport.LocalCollisionKernels
LinkedTransport.linked_reference_geometry
LinkedTransport.linked_sheet_profiles
LinkedTransport.linked_gauss_radial
LinkedTransport.linked_reference_kernels
LinkedTransport.linked_reference_problem
LinkedTransport.linked_fermi_seed
```

## Равновесие при нулевом поле

Единая мера для поиска химпотенциала и свободного шага описана в
[разделе о самосогласованности](../theory/09_scba.md).

```@docs
LinkedTransport.InelasticLA
LinkedTransport.la_storage
LinkedTransport.la_guard_storage
LinkedTransport.linked_inelastic_la
LinkedTransport.with_inelastic_la
LinkedTransport.scatter_la_packed!
LinkedTransport.linked_equilibrium_problem
LinkedTransport.linked_equilibrium
LinkedTransport.linked_free_step
```

## Открытая цепь и мнимые частоты

При нулевом поле и одной температуре электронов и фононов можно
решать уравнения для резольвенты в точках μ + iπ(2j + 1) kT. Этот
путь не требует ни затравочного уширения, ни восстановления узких пиков
вещественного спектра. Дискретизация сдвигов акустического фонона,
конечная длина цепи, выбор локального подпространства и радиальная
квадратура по-прежнему влияют на результат.

1. Задайте число ячеек каждого слоя, все интерфейсы, меру колец и общий
   профиль доноров для примесей и Пуассона. На выходе
   [`LinkedTransport.linked_reference_geometry`](@ref) постройте
   `chain = LT.linked_bdd_chain(p, n, s, g, profiles, geo; periods, interface_count)`.
   Здесь `LT = QCLNEGF.LinkedTransport`. Проверьте `chain.maximum_mode_loss`
   после дополнения подпространства.
2. Передайте одну и ту же `Q = ComplexF64.(chain.frame)` в сборку ядер и
   `merge(geo, (local_frame=Q,))` в тепловую задачу. Задайте неупругий
   акустический канал и нулевую постоянную часть самоэнергии.
3. Для результата `a` операции [`LinkedTransport.linked_equilibrium_problem`](@ref)
   выполните следующий вызов.

```julia
electrostatics = (; profiles, grids=g, scales=s)
out = LT.linked_matsubara_equilibrium(a.problem, chain;
    thermal_energy=a.thermal_energy, phonon_energy=a.phonon_energy,
    electrostatics, grid=:standard, contour=true)
```

Метод начинает с нулевых U и Σ. Сначала определяет μ по дозе для свободной
цепи. В каждой итерации решает уравнение Дайсона для центрального периода,
проверяет число по двум формам матричной суммы и заново вычисляет все пять
Σ. Сумма для одной ячейки и одного кольца равна 1/2 + Re G ⋅ moment.
Вторая форма вычитает свободную цепь при тех же U и μ и добавляет
её точный фермионный момент. После суммирования по кольцам с мерой
gₛ κ dκ/(2π) обе плотности делятся на заданную листовую дозу.
Периодическое уравнение Пуассона проверяется на обоих профилях.

`grid=:standard` задаёт 106 положительных частот, `:refined` — 160.
Для решения нужны восемь свободных подстановок после фиксации U и μ.
Контроль сравнивает уравнения на пяти общих частотах и 28 дополнительных.
`out.status` равен `:budget` при исчерпании числа шагов и `:unresolved`
при отказе дополнительной проверки. Состояние `:converged` относится
к выбранной дискретизации равновесия. Сравните μ, весь профиль, потенциал
и пять невязок с более подробной сеткой. Для продолжения в поле требуется
отдельный контроль вещественных источников. Передавать `out.used`
в [`LinkedTransport.linked_field_step`](@ref) нельзя.

При `compress=true` выбираются независимые компоненты переноса положительных
сдвигов LA. Если оценка отброшенного члена превышает 10⁻¹⁴ в единицах E₀
или неконечна, на этом же входе и дальше применяются все группы. Первая,
каждая восьмая, последняя и близкие к сходимости подстановки прямые.
В `out.history` сохраняются способ, число групп и оценка. Контроль
ускорения выполняйте при `compress=false` на том же входе.

Для сверки плотности задайте `contour=true`. После сходимости при тех же
U и μ выполняются два решения с нулевой начальной Σ. На каждой высоте
заново вычисляются открытая цепь и все пять каналов. Частоты Мацубары
входят парами с противоположными знаками. В каждом правиле энергия
равна (j + phase + i y) step. За пределами окна ещё по одному шагу LO
с каждой стороны используется свободная резольвента той же цепи.

Сравните `out.contour.profile_L1` по всем координатам и кольцам,
`rule.report.profile_L1` относительно профиля мнимой оси и `r_P`
в каждом элементе `out.contour.rules`. В интеграле множитель Ферми
умножается на левое окно 1/(1+exp((cut−z)/tau)). В уравнениях фононов
этого окна нет. Совпадение контролирует интеграл при двух отсечках.
Оно не устанавливает полноту спектральной меры или точность в поле.
При отказе основного решения `out.contour` отсутствует. Флаг
`out.contour.passed` относится только к двум контрольным интегралам.

## Поле из согласованного нуля

При `out.contour.passed` можно достроить вещественную ось без внешних
матриц и проверить равновесие тем же отображением, которым будет решаться
поле. Следующий вызов задаёт напряжение в один исходный энергетический шаг.

```julia
state = Ref{Any}(nothing)
field = LT.linked_matsubara_field(a.problem, chain, out;
    a.thermal_energy, a.phonon_energy, electrostatics,
    stride=1, steps=210, seed=0.005, checkpoint=x->(state[]=x))
```

Для смещения на период v энергия электрона в периоде m равна
−v(m + z/L − 1/2), если z отсчитывается от левого края этого периода.
Хартри имеет нулевое среднее по длине. Тепловую часть плотности
интегрируем на первой верхней линии, отклонение — на вещественной.
У каждой пары кинетических переходов обе энергии должны принадлежать
рабочему окну. При удалении одностороннего перехода из обеих кинетик
вычитаем преобразование Коши исключённой ширины на обеих линиях.
Инжекция в функции Грина соседних периодов сохраняется.

Проверяйте `field.status`, число свободных шагов и их полные невязки.
На каждом свободном шаге сохраняются две невязки Келдыша, спектральный
скачок, минимумы собственных значений и спектральная сумма в окне.
Для повторной проверки передайте `restart=state[]`, если контрольная
точка создана. После воспроизведения исходного шага необходимы как
минимум восемь свободных подстановок без коррекции числа. Проверка
квадратур в поле и полнота спектра с внешними полюсами остаются
самостоятельными требованиями.

Если две истории подряд не показывают достаточного уменьшения невязок
или линейная поправка выходит за свою область применимости, подготовка
использует связанные поправки Дайсона и Келдыша по всем кольцам для
энергий с наибольшими ошибками. На следующем шаге заново вычисляются
невязки полной подстановки во всём окне. Для свободных шагов
предиктор отключён. В режиме `:unbalanced` серия может выполнить
численные условия и нарушить условие на балансы. Проверить это позволяют
все строки `history`, включая `check`.

В `state.currents` сохранены ток БДД и поток энергии в Вт/см².
На внутренних гранях энергетический множитель верхнего интеграла
комплексный. Для произведения T взвешенной антисимметричной части G
и функции отсечки вклад пропорционален Re[(z − v/2)T]. Оба шва
измеряются на вещественной оси. При вычислении G − Gᵀ используется
тождество GQ(Σ − Σᵀ)QᵀGᵀ для вещественного базиса Q.

После завершённой свободной серии `field.vertex` содержит вклады
обоих концов рассеяния в проекции Q, их полусумму по ячейкам,
поправку на гранях и полный ток в А/см². Сопоставьте размах полного
тока и исходное поле `bdd` с уточнением проекции и прямым контролем
локальности. Малый размах сам по себе не подтверждает полноту базиса.

```@docs
LinkedTransport.linked_bdd_chain
LinkedTransport.linked_matsubara_equilibrium
LinkedTransport.linked_contour_grid
LinkedTransport.linked_matsubara_field
```

## Наблюдение за источником

Функции этого раздела доступны через `QCLNEGF.LinkedTransport`. Обработчик
`spectral_sink` получает локальную Γ и матрицы в базисе мод без сохранения
полного четырёхмерного массива. Для восстановления дисперсионной части
внутри `used_sink` суммируйте вход `src` по двум компонентам и пяти каналам,
оставляя оси упаковки, энергии и кольца. Применяйте оператор `pv` по одному
кольцу. Хранить переданные массивы после выхода из обработчика нельзя.

```@docs
LinkedTransport.pack_hermitian!
LinkedTransport.unpack_hermitian!
LinkedTransport.mul_packed_pv!
```

## Свободный шаг при приложенном поле

[Знак падения энергии и баланс на швах](@ref linked-field-step) фиксируют
способ переноса между периодами. Проекция заполнения здесь отключена.
Неупругая объёмная LA допускается после сборки на единой мере центров.
Для независимой температуры оптических фононов укажите их тепловую
энергию при вызове [`LinkedTransport.with_inelastic_la`](@ref).

Для повторных применений на одной сетке подготовьте проекции один раз.
В примере `field` получен из [`LinkedTransport.linked_field_problem`](@ref),
а `src` содержит упакованный источник с осями `r² × 2 × E × k × 5`.
Параметр `workers` ограничивает число исполнителей Julia. Число потоков
BLAS настраивается отдельно.

```julia
import QCLNEGF.LinkedTransport as LT
p = field.problem
ω = field.phonon_energy
plan = LT.LinkedKineticPlan(p; phonon_energy=ω, workers=2)
a = LT.linked_field_step(p, src; phonon_energy=ω, workers=2)
b = LT.linked_field_step(p, src; phonon_energy=ω, workers=2, kinetic_plan=plan)
```

Сверяйте обе компоненты источника отдельно по каждому каналу, все невязки
и токи. Для одиночного шага учитывайте время построения и память плана.
Проверяйте сходимость по тем же критериям, что и при прямом расчёте.

Если уже известен тепловой результат `zero` на задаче `p0`, для первого
шага поля можно сохранить тот же базис и полный выход последней свободной
итерации. Здесь `x` содержит координаты центров относительно исходного
нуля, делённые на длину периода. Знак `m` задаёт направление поля.
Энергия LO и потенциал заданы в единицах E₀.

```julia
p = LT.linked_field_from_equilibrium(p0, x, m; phonon_energy=ω)
direct = LT.linked_field_step(p, zero.source; phonon_energy=ω, potential=zero.potential)
```

Для вещественной локальной проекции и неупругой LA после проверки
бюджета памяти можно явно выбрать локальную БПФ для двух заполнений.
На первом и контрольных шагах LA пересчитывается напрямую. Каждый раз
проверяйте `la_guard.disabled` и фактический режим из `la_guard.last.mode`.
Для итоговой проверки всех пяти операторов используйте прямой вызов выше.

```julia
plan = LT.LinkedKineticPlan(p; phonon_energy=ω)
budget = LT.field_la_storage(p).total
ws = LT.field_la_workspace(p; max_bytes=budget, audit_period=12)
trial = LT.linked_field_step(p, zero.source; phonon_energy=ω, potential=zero.potential,
    kinetic_plan=plan, la_workspace=ws, la_audit=true)
trial.report.la_guard
```

### Проверка между узлами энергии

Подайте тот же источник, который **вошёл** в последний прямой шаг. В примере
выше это `zero.source`. Источник `direct.source` приготовлен уже для следующей
итерации. Сохраните тот же потенциал и задайте тепловую энергию общей ванны
фононов `kT` в единицах E₀.

```julia
for t in (-0.25, 0.25)
    sample = LT.linked_field_phase(p, zero.source, t; phonon_energy=ω, kT,
        potential=zero.potential)
    if sample.status == :ok
        @show t sample.report.current_A_cm2 sample.report.r_source_n_p_gamma
    else
        @show t sample.reason sample.ring sample.index
    end
end
```

Сравните со значениями на исходной сетке весь профиль, каждый ток и баланс
мощности. Равномерный сдвиг на четверть ячейки сохраняет относительные
сдвиги, веса и число точек. Эта проверка выявляет чувствительность к
положению узлов. Для оценки ошибки интеграла нужна независимая квадратура.

### Две квадратуры при одном источнике

Обе квадратуры применяются к тому же входу и потенциалу. Порядок задаётся
на половину ячейки. В примере первая квадратура содержит 24 полных сдвига
сетки, вторая — 36. Степень 4 или 3 сгущает узлы к центру ячейки.

```julia
for (order, power) in ((12, 4), (18, 3))
    q = LT.linked_field_quadrature(p, zero.source, order, power;
        phonon_energy=ω, kT, potential=zero.potential)
    if q.status == :ok
        @show order q.report.balance q.report.r_source_n_p_gamma
    else
        @show order q.j q.phase q.reason q.ring q.index
    end
end
```

Для невязки каждого из Sⁿ, Sᵖ и Γ суммируются квадраты норм Фробениуса
разности, применённого и свежего источника. Вес точки — произведение
веса фазы и исходного веса `p.weights[e,k]`. Корень берётся из отношения
первой суммы к большей из двух остальных. При двух нулевых источниках
невязка равна нулю. После суммирования локальной A по dE/(2π) на каждом
кольце сравнивайте `spectrum[:,:,k]` с B S⁻¹ B†. Здесь B — проекция
на центральный период, S — матрица перекрытия. Относительная ошибка
нормирована на норму Фробениуса B S⁻¹ B†.

В отчёте `profile` дан в единицах решателя, `raw_sheet_cm2` в см⁻².
Токи на гранях измерены в А/см², потоки энергии и мощности в Вт/см².
Положительная мощность означает приток к электронам. Для работы поля
используется ток на левой грани. В `used` дан суммарный применённый
источник, в `fresh` сохранены пять вкладов новой прямой подстановки.
Размах тока вычислен по интегрированным граням. Для L¹ на швах при
каждом сдвиге сравниваются правый ток в ячейке e и левый ток в ячейке
e + m, где m — знаковое падение в шагах энергии. За окном ток равен
нулю. Взвешенные модули этих разностей суммируются по всем фазам,
а вклад непарных краёв также показан отдельно.

Затраты по памяти можно оценить до расчёта. Сверх рабочего места
одной фазы с предыдущим выходом нужно примерно
`16 nk (r M + r²) + 8 (2 ne + 3 nz + 64 nk + 256)` байт на основные
массивы интегратора. Здесь M — полное число мод цепи, r — локальный
ранг, nk — число колец, ne — число энергий, nz — число ячеек периода.
Хранение копий наблюдателем, память среды и временные буферы библиотек
в оценку не входят. Память под матрицы не растёт с порядком правила.
Сопоставление двух интегралов проверяет только выбранную квадратуру
при фиксированных источниках и окне.

```@docs
LinkedTransport.linked_field_problem
LinkedTransport.linked_field_from_equilibrium
LinkedTransport.LinkedKineticPlan
LinkedTransport.field_la_storage
LinkedTransport.field_la_workspace
LinkedTransport.scatter_linked_kinetics!
LinkedTransport.linked_field_step
LinkedTransport.linked_field_phase
LinkedTransport.linked_field_rule
LinkedTransport.linked_field_quadrature
```

## Отображение и проекция

```@docs
LinkedTransport.LinkedDysonCounter
LinkedTransport.linked_fresh_map
LinkedTransport.project_linked
LinkedTransport.project_linked_uniform
LinkedTransport.project_linked_economical
```

## Уточнение по энергии, импульсу и координате

```@docs
LinkedTransport.LinkedEnergyQuadrature
LinkedTransport.LinkedEnergyRefinement
LinkedTransport.linked_energy_transfers
LinkedTransport.advance_linked
LinkedTransport.LinkedRadialRefinement
LinkedTransport.select_linked_radial
LinkedTransport.transfer_linked_radial_source
LinkedTransport.restrict_linked_radial
LinkedTransport.linked_spatial_probe
LinkedTransport.select_linked_spatial_target
LinkedTransport.transfer_linked_spatial_source
```
