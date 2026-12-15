```@meta
CurrentModule = QCLNEGF
```

# Сборка модели и расчёт

```@docs
scaled_value
physical_value
CODATA
reference_parameters
baseline_numerics
reference_production_numerics
tutorial_numerics
baseline_options
reference_production_solver_options
tutorial_options
default_scattering
build_problem
build_problem_production
solve_scba
solve
scba_convergence_assessment
scba_diagnostic_quality_assessment
poisson_convergence_assessment
scba_convergence_stagnated
scba_accepted
solution_quality
model_capabilities
scba_approximate_acceptance
estimate_production_memory
build_production_cache
solve_scba_production
fresh_scba_map
solve_production
optimization_catalog
algorithm_impact
algorithm_manifest
scattering_options
validate
validate_problem
validate_solution
inner_working_policy
effective_seed_parameters
solution_scientific_assessment
bare_bubble_optical_response
peak_gain
current_density_A_per_cm2
```

## [Связанные периоды](@id linked-api)

Для конечной цепочки периодов обращайтесь к функциям через
`QCLNEGF.LinkedTransport`. Здесь перечислены операции построения,
одного отображения и изменения представления. При переносе состояния
между сетками проверяйте погрешность проекции отдельно от невязки итерации.

### Геометрия и построение задачи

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

### Равновесие при нулевом поле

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

### Наблюдение за источником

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

### Свободный шаг при приложенном поле

[Знак падения энергии и баланс на швах](@ref linked-field-step) фиксируют
способ переноса между периодами. Проекция заполнения здесь отключена.
Неупругая объёмная LA допускается после сборки на единой мере центров.
Для независимой температуры оптических фононов укажите их тепловую
энергию при вызове [`LinkedTransport.with_inelastic_la`](@ref).

```@docs
LinkedTransport.linked_field_problem
LinkedTransport.LinkedKineticPlan
LinkedTransport.scatter_linked_kinetics!
LinkedTransport.linked_field_step
```

### Отображение и проекция

```@docs
LinkedTransport.LinkedDysonCounter
LinkedTransport.linked_fresh_map
LinkedTransport.project_linked
LinkedTransport.project_linked_uniform
LinkedTransport.project_linked_economical
```

### Уточнение по энергии, импульсу и координате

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
