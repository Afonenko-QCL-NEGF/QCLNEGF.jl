```@meta
CurrentModule = QCLNEGF
```

# Связанные периоды

Для конечной цепочки периодов обращайтесь к функциям через
`QCLNEGF.LinkedTransport`. Выберите операцию по задаче.

| Задача | Операция |
|---|---|
| Тепловое равновесие при нулевом поле | [`LinkedTransport.linked_equilibrium`](@ref) |
| Проверка при фиксированном химпотенциале | [`LinkedTransport.linked_free_step`](@ref) |
| Транспорт с независимыми заполнениями L и U | [`LinkedTransport.linked_field_step`](@ref) |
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

```@docs
LinkedTransport.linked_field_problem
LinkedTransport.linked_field_from_equilibrium
LinkedTransport.LinkedKineticPlan
LinkedTransport.field_la_storage
LinkedTransport.field_la_workspace
LinkedTransport.scatter_linked_kinetics!
LinkedTransport.linked_field_step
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
