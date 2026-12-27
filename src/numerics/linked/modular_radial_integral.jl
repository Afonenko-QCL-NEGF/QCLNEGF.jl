export linked_modular_radial_integral

# На данном состоянии поиск повторяется для всего класса, включая
# внешнюю дисперсию. В отсутствие сертификата всей матрицы переходим
# на обычный Гаусс. Состояние из предыдущего шага здесь недоступно.
function _modular_radial_rules(q,x,sigma,plan)
    (;radial_rule,radial_order,radial_nodes,radial_rank,control_order) = plan
    faces = q.radial.faces
    return map(1:q.op.nk) do k
        lo,hi = faces[k],faces[k+1]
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
        return (;search,rule,control)
    end
end

function _modular_radial_view(q,r)
    powers = NamedTuple{q.op.channels}(Tuple(v.power for v in r.channels))
    return (;r.data,energy=(;r.moments.balance,powers))
end

function _modular_radial_gates(method,fallback,change)
    gates = Symbol[]
    method===:rational && fallback>0 && push!(gates,:radial_fallback)
    _modular_cell_agree(change) || push!(gates,:radial_order)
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
    if preparing
        change = _modular_cell_distance(q,(;data=main),(;data=other))
        gates = _modular_radial_gates(plan.radial_rule,fallback,change)
        info = (;evaluations,fallback,change,gates,coverage_verified=false)
        return (;sigma,data=main,rules,info)
    end
    raw = linked_modular_green(q.line,x.U,sigma,x.n,x.p;balance=true)
    result = _modular_complete_step(q,x,main;check_pairs)
    original = _modular_complete_step(q,x,raw;check_pairs)
    control = _modular_complete_step(q,x,other;check_pairs)
    reference = _modular_radial_view(q,result)
    change = _modular_cell_distance(q,reference,_modular_radial_view(q,control))
    direct = _modular_cell_distance(q,reference,_modular_radial_view(q,original))
    gates = _modular_radial_gates(plan.radial_rule,fallback,change)
    info = (;evaluations=evaluations+1,fallback,change,direct,gates,coverage_verified=false)
    return (;result...,radial=(;info,rings,original,control))
end

# Никакого повторного поиска по фиктивной паре в направлении коррекции.
# Заморожены одновременно Σ, U и все меры реальной подстановки.
function _modular_radial_prepare(q,x,mode,plan)
    (;sigma,data,rules,info) = _modular_radial_quadrature(q,x,plan;preparing=true)
    if mode===:thermal
        fresh,m = _modular_thermal(q,x;response=data)
    elseif mode in (:charge,:transfer)
        direction(n,p) = _modular_radial_response(q,(;n,p,x.U,x.mu),sigma,rules;balance=false)
        fresh,m = _modular_charge_trial(q,x;extend=mode===:transfer,response=data,direction)
    else
        fresh,m = _modular_damped_response(q,x,data)
    end
    return fresh,m,info
end

"""
    linked_modular_radial_integral(q,x; radial_rule=:rational,radial_order=8,
        radial_nodes=256,radial_rank=256,check_pairs=false)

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
"""
function linked_modular_radial_integral(q,x;radial_rule::Symbol=:rational,radial_order::Int=8,
        radial_nodes::Int=256,radial_rank::Int=256,check_pairs::Bool=false)
    plan = _modular_radial_selection(q,radial_rule,radial_order,radial_nodes,radial_rank,nothing,:none)
    isnothing(plan) && throw(ArgumentError("выберите :gauss или :rational"))
    return _modular_radial_quadrature(q,x,plan;check_pairs)
end
