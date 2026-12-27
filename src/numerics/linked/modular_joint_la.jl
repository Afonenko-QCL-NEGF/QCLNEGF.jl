"""
    linked_modular_joint_plan(plan; max_bytes=typemax(Int))

Дополнительная память совместного контроля LA и адаптивных подъячеек.
Входной план на тонкой оси содержит `offgrid`, `cell` и `la_sampling`.
В `required_bytes` уже учтена квадратура, а стоимость LA добавляется
отдельно. Ещё одна полная опора и рабочие разности требуют двенадцати
матриц на тонкой оси и 1 МиБ. Исходный план остаётся неизменным.
"""
function linked_modular_joint_plan(plan;max_bytes::Int=typemax(Int))
    plan isa NamedTuple && all(k->hasproperty(plan,k),
        (:nz,:ne,:nk,:step,:matrix,:required_bytes,:offgrid,:cell,:la_sampling)) &&
        get(plan,:history,0)===0 && get(plan,:modes,0)===0 ||
        throw(ArgumentError("нужен совместный план БДД без истории"))
    (;nz,ne,nk,matrix,required_bytes,offgrid,cell,la_sampling) = plan
    la = la_sampling
    offgrid isa NamedTuple && cell isa NamedTuple && la isa NamedTuple &&
        all(k->hasproperty(offgrid,k),(:factor,:ne,:step,:matrix,:extra_bytes)) &&
        hasproperty(cell,:extra_bytes) && get(la,:pair_version,nothing)===1 &&
        hasproperty(la,:coarse_shifts) && hasproperty(la,:fine_shifts) &&
        all(x->x isa Int && x>0,(nz,ne,nk,matrix,required_bytes,offgrid.matrix,offgrid.ne,
            offgrid.extra_bytes,cell.extra_bytes,la.coarse_shifts,la.fine_shifts)) &&
        nz>=2 && required_bytes>=big(matrix)+offgrid.extra_bytes+cell.extra_bytes ||
        throw(ArgumentError("неполный план осей, памяти, контрольных пар LA или квадратуры"))
    # Проверяет также размер каждой матрицы на обеих осях, кратность
    # подцентров, шаги и границы оболочек. Суммы до допуска делаем в BigInt.
    cost = _modular_resolved_cost(plan,offgrid,plan,la.coarse_shifts,la.fine_shifts,max_bytes)
    la==cost || throw(ArgumentError("стоимость LA не совпала с осями совместного плана"))
    extra = 12big(matrix)+2^20
    total = big(required_bytes)+cost.extra_bytes+extra
    total<=min(max_bytes,typemax(Int)) ||
        throw(ArgumentError("совместный шаг LA и подъячеек требует $total байт при лимите $max_bytes"))
    return (;version=1,extra_bytes=Int(extra))
end

function _modular_joint_admit(base,inherited,q,result,check_pairs;cell_candidate_limit::Int=4096)
    _modular_la_profile(q.model) && get(q,:la_sampling,nothing)===:resolved &&
        hasproperty(q,:la_plan) && !hasproperty(q,:block) &&
        q.storage==inherited.storage && q.max_bytes==inherited.max_bytes ||
        throw(ArgumentError("нужны согласованные унаследованная и уточнённая LA на БДД M5…M8 или S"))
    cell = _modular_subcell_admit(base,inherited,result,check_pairs;cell_candidate_limit)
    # Память подцентров уже учтена в storage. Прямой вызов
    # Solver учитывает только рабочие данные. Журналы добавляет Runner.
    (;nz,ne,nk,step) = inherited.op
    required_bytes = Int(big(q.storage.required_bytes)+cell.extra_bytes)
    plan = (;nz,ne,nk,step,q.storage.matrix,required_bytes,inherited.offgrid,cell,la_sampling=q.la_plan)
    return linked_modular_joint_plan(plan;q.max_bytes)
end

"""
    linked_modular_joint_control(base,inherited,q,result;check_pairs=true,cell_candidate_limit=4096)

Сопоставить меру LA и интегрирование внутри каждой из 3 или 5 подъячеек
на одном полном входе БДД M5…M8 или S. `inherited` сохраняет старые передачи в
единицах нового шага. В `q=linked_modular_resolved_la(inherited,p;la_options)`
частоты и кинематические маски LA заново разрешены на этой же оси.
Нужен шаг `result` при `quadrature=:adaptive` и `check_pairs=true`.
Для `:resonance` передайте тот же `cell_candidate_limit`, что и в шаге.

Все сравнения `linked_modular_resolved_control` относятся к прямым центрам
`result.cells.direct`. Опора `held` использует средние G,L,P из `result`
с унаследованной LA. В `info` добавлены три перехода на общей паре n,p.

* `within` идёт от прямых центров к средним с уточнённой LA.
* `within_inherited` идёт от `retained` к `held` с прежней LA.
* `exchange_integrated` идёт от `held` к `result` на общих средних.

Знак изменения числа берётся от начала к концу. Мощность в этих разностях
определена по произведениям средних кинетик и пересобранных источников
в Вт/см². Для среднего произведений по фазам см. `result.cells.info.energy`.
При нуле внутри подъячейки n,p постоянны. Проверка теплового заполнения
на действительной энергии и следующая подстановка проводятся отдельно.
"""
function linked_modular_joint_control(base,inherited,q,result;check_pairs::Bool=true,
        cell_candidate_limit::Int=4096)
    _modular_joint_admit(base,inherited,q,result,check_pairs;cell_candidate_limit)
    _modular_subcell_pair(inherited,result)
    old = linked_modular_resolved_control(base,inherited,q,result.cells.direct;check_pairs)
    within = _modular_subcell_within(q,result)
    held = _modular_complete_step(inherited,result.used,result.data;check_pairs)
    _modular_resolved_shared(held,result)
    within_inherited = _modular_offgrid_gap(inherited,old.retained,held,1)
    exchange_integrated = _modular_offgrid_gap(q,held,result,1)
    shared = (:number,:profile,:current,:potential,:G,:L,:P,:used_n,:used_p)
    all(isfinite,within_inherited) && all(isfinite,exchange_integrated) &&
        all(k->within[k]==within_inherited[k] && iszero(exchange_integrated[k]),shared) ||
        throw(ArgumentError("замена LA изменила общие наблюдаемые или вход подъячеек"))
    info = (;old.info...,within,within_inherited,exchange_integrated)
    return (;old.centres,old.transfer,old.rebuilt,old.retained,held,info)
end
