export linked_modular_radial_integral

# На данном состоянии поиск повторяется для всего класса, включая
# внешнюю дисперсию. В отсутствие сертификата всей матрицы переходим
# на обычный Гаусс. Состояние из предыдущего шага здесь недоступно.
function _modular_radial_rules(q,x,sigma,plan)
    (;radial_rule,radial_order,radial_nodes,radial_rank,control_order) = plan
    faces = q.radial.faces
    return map(1:q.op.nk) do k
        lo,hi = faces[k],faces[k+1]
        # Информация на гранях вычисляется до поиска и выборки. Даже
        # пустое кольцо по эрмитовой части проверяется на двух половинах.
        checks = if get(plan,:radial_inertia,false)
            inertia = _modular_radial_inertia(q,x,sigma,k;max_rank=radial_rank)
            (;inertia,subdivided=_modular_radial_subdivided(lo,hi,radial_order))
        else
            NamedTuple()
        end
        if radial_rule===:rational
            s = _modular_radial_poles(q,x,sigma,k;max_rank=radial_rank,max_bytes=plan.pole_bytes)
            search = (;s.complete,s.reason,s.maximum_rank,count=length(s.poles),
                measured=isfinite(s.residual),residual=isfinite(s.residual) ? s.residual : 0.)
            poles = s.poles
        else
            search = (;complete=false,reason=:disabled,maximum_rank=plan.rank,
                count=0,measured=false,residual=0.)
            poles = ComplexF64[]
        end
        rule = _modular_radial_rule(lo,hi,poles;order=radial_order,method=radial_rule,
            complete=search.complete,max_nodes=radial_nodes)
        # Второй порядок берётся на том же кольце, без найденных полюсов.
        control = _modular_radial_rule(lo,hi,ComplexF64[];order=control_order,
            method=:gauss,complete=false,max_nodes=control_order)
        return (;search,rule,control,checks...)
    end
end

function _modular_radial_view(q,r)
    powers = NamedTuple{q.op.channels}(Tuple(v.power for v in r.channels))
    return (;r.data,energy=(;r.moments.balance,powers))
end

function _modular_radial_inspection(rings,change)
    allclasses = Iterators.flatten(r.inertia for r in rings)
    return (;classes=sum(r->length(r.inertia),rings),
        ambiguous=count(c->c.reason!==:ok,allclasses),
        finite_width=count(c->!c.zero,allclasses),
        hits=count(c->c.count>0,allclasses),
        poles=sum(c->max(0,c.count),allclasses),
        zero_hits=count(c->c.zero && c.count>0,allclasses),change)
end

function _modular_radial_gates(method,fallback,change,inertia=nothing)
    gates = Symbol[]
    method===:rational && fallback>0 && push!(gates,:radial_fallback)
    _modular_cell_agree(change) || push!(gates,:radial_order)
    if !isnothing(inertia)
        (inertia.ambiguous>0 || inertia.zero_hits>0) && push!(gates,:radial_inertia)
        _modular_cell_agree(inertia.change) || push!(gates,:radial_subdivided)
    end
    return gates
end

function _modular_radial_quadrature(q,x,plan;check_pairs=false,preparing=false)
    _modular_validate_state(q,x)
    sigma = linked_modular_sigma(x.n,x.p;q.pad,q.workers,q.max_bytes)
    rings = _modular_radial_rules(q,x,sigma,plan)
    rules = [r.rule for r in rings]
    secondary = [r.control for r in rings]
    main = _modular_radial_response(q,x,sigma,rules;balance=!preparing)
    other = _modular_radial_response(q,x,sigma,secondary;balance=!preparing)
    fallback = count(r->r.mode===:direct,rules)
    evaluations = maximum(r->length(r.nodes),rules)+plan.control_order
    split = if get(plan,:radial_inertia,false)
        evaluations += plan.subdivided_order
        _modular_radial_response(q,x,sigma,[r.subdivided for r in rings];balance=!preparing)
    end
    if preparing
        change = _modular_cell_distance(q,(;data=main),(;data=other))
        inertia = if !isnothing(split)
            err = _modular_cell_distance(q,(;data=main),(;data=split))
            _modular_radial_inspection(rings,err)
        end
        gates = _modular_radial_gates(plan.radial_rule,fallback,change,inertia)
        info = (;evaluations,fallback,change,gates,coverage_verified=false)
        isnothing(inertia) || (info=(;info...,inertia))
        return (;sigma,data=main,rules,info)
    end
    raw = linked_modular_green(q.line,x.U,sigma,x.n,x.p;balance=true)
    result = _modular_complete_step(q,x,main;check_pairs)
    original = _modular_complete_step(q,x,raw;check_pairs)
    control = _modular_complete_step(q,x,other;check_pairs)
    reference = _modular_radial_view(q,result)
    change = _modular_cell_distance(q,reference,_modular_radial_view(q,control))
    direct = _modular_cell_distance(q,reference,_modular_radial_view(q,original))
    subdivided = isnothing(split) ? nothing : _modular_complete_step(q,x,split;check_pairs)
    inertia = if !isnothing(subdivided)
        err = _modular_cell_distance(q,reference,_modular_radial_view(q,subdivided))
        _modular_radial_inspection(rings,err)
    end
    gates = _modular_radial_gates(plan.radial_rule,fallback,change,inertia)
    info = (;evaluations=evaluations+1,fallback,change,direct,gates,coverage_verified=false)
    radial = (;info,rings,original,control)
    isnothing(inertia) || (radial=(;radial...,info=(;info...,inertia),subdivided))
    return (;result...,radial)
end

# Никакого повторного поиска по фиктивной паре в направлении коррекции.
# Заморожены одновременно Σ, U и все меры реальной подстановки.
function _modular_radial_prepare(q,x,mode,plan;capture=nothing)
    (;sigma,data,rules,info) = _modular_radial_quadrature(q,x,plan;preparing=true)
    if mode===:thermal
        fresh,m = _modular_thermal(q,x;response=data,capture)
    elseif mode in (:charge,:transfer)
        direction(n,p) = _modular_radial_response(q,(;n,p,x.U,x.mu),sigma,rules;balance=false)
        fresh,m = _modular_charge_trial(q,x;extend=mode===:transfer,response=data,direction,capture)
    else
        fresh,m = _modular_damped_response(q,x,data;capture)
    end
    return fresh,m,info
end

"""
    linked_modular_radial_integral(q,x; radial_rule=:rational,radial_order=8,
        radial_nodes=256,radial_rank=256,radial_inertia=false,check_pairs=false)

Одна подстановка по площади кольца на центрах энергетических ячеек.
Исходные ядра, кольца и входные n,p фиксированы. Внутри кольца меняется
только поперечная энергия электронов. Полные G,L,P, потоки и локальные
балансы интегрируются одной мерой. Свежие инжекции вычисляются уже на
средних L и P по исходным кольцам. Обмен на паре колец включает все
сочетания радиальных узлов входа и выхода.

В `radial` входят правила, сведения о поиске полюсов, полный результат
исходной подстановки `original` и обычного Гаусса удвоенного порядка
`control`. Незавершённый поиск, исчерпание бюджета правила или расхождение
с прямой опорой препятствуют зачёту свободного шага. Даже совпадение
двух порядков само по себе не подтверждает полноту энергетического окна.
При `radial_inertia=true` для каждого класса на гранях кольца считаются
положительные собственные значения эрмитовой части обратной функции.
При Γ>0 пересечение только указывает на возможную линию. Неоднозначность
счёта и вещественный полюс при Γ=0 блокируют зачёт. Во всех кольцах
добавляется независимый прямой контроль на двух половинах.
"""
function linked_modular_radial_integral(q,x;radial_rule::Symbol=:rational,radial_order::Int=8,
        radial_nodes::Int=256,radial_rank::Int=256,radial_inertia::Bool=false,check_pairs::Bool=false)
    plan = _modular_radial_selection(q,radial_rule,radial_order,radial_nodes,radial_rank,nothing,:none,radial_inertia)
    isnothing(plan) && throw(ArgumentError("выберите :gauss или :rational"))
    return _modular_radial_quadrature(q,x,plan;check_pairs)
end
