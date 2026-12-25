# Один узел t для всех энергий. Не складываем вклады разных энергий до
# сравнения квадратур. Сохраняем обе линии и обе кинетики как матрицы.
function _annular_group_member(pair,t)
    (;lo,hi,F,Fy)=pair
    (;G,L,P,seams)=_annular_sample(lo,t;fields=true)
    H=_annular_sample(hi,t;retarded=true)
    v=_annular_observables(lo,G,L,P,seams,lo.energy)
    project(A)=lo.frame'*A*lo.frame/(2π)
    charge=-2lo.scale/lo.p.target_dimless
    T=charge.*imag.(Fy.*diag(H))
    FA=charge*F.*imag.(diag(G))
    # Дефект замыкания контролируется до проекции в раму. В частности
    # он не может сократиться между соседними энергиями.
    closure=im*(G-G')-L-P
    return (;v...,G=project(G),L=project(L),P=project(P),upper=project(H),T,FA,
        closure=norm(closure)/(2π))
end

function _annular_group_sample(pairs,t)
    data=map(b->_annular_group_member(b,t),pairs)
    value=NamedTuple{keys(first(data))}(map(keys(first(data))) do key
        stack([x[key] for x in data])
    end)
    # Спектральное тождество не заменяем проверкой сходимости самого
    # интеграла дефекта. Допуск для него абсолютный.
    err=map(_->0.,value)
    return _ResonanceSample(value,(;err...,closure=norm(value.closure)))
end

"""
    linked_annular_group(ctx, X, k, indices; κ, method=:auto, kwargs...)

Общий положительный интеграл по площади кольца на фиксированных
`X.r,n,p,h,U` для заданной группы связанных энергий. Индексы от единицы
без запаса, последняя ось каждого поля результата соответствует `indices`.
Вызывающая сторона задаёт всю проверяемую группу, включая сдвинутые пары.
В `value` поля `G,upper,L,P` включают вес dt/(4π) на спин, t = κ².
`T,FA,profile` включают шаг энергии и нормированы на N₀. Ток в А/см²
и мощность в Вт/см² за период относятся к действительной оси.

Узлы, положительные веса dt/2 и фактический выбор метода доступны в
`nodes,weights,method`. Прямое разбиение контролирует и полюсное правило.
Если набор кандидатов неполон, остаётся прямое разбиение. При отказе
контроля узлы для переноса не выдаются. Значение `accepted` относится
только к переданной группе, без пересборки источников и проверки всей полосы.
"""
function linked_annular_group(ctx,X,k,indices;κ,method=:auto,depth=24,radius=2.5,
        pole_tolerance=1.e-8,kwargs...)
    w=ctx.w
    js=collect(indices)
    !isempty(js) && allunique(js) && all(j->j isa Int && 1<=j<=length(w.centre),js) ||
        throw(ArgumentError("неверная группа энергий"))
    hasproperty(X,:h) && size(X.h)==size(X.r) ||
        throw(DimensionMismatch("верхняя линия БДД"))
    for j in js
        e=w.centre[j]
        real(w.lower[e])==real(w.upper[e]) && isreal(w.lower[e]) &&
            isfinite(w.upper[e]) && imag(w.upper[e])>0 ||
            throw(ArgumentError("несогласованные линии БДД"))
    end
    pairs=map(js) do j
        lo=_annular_cell(ctx,X,k,j,κ,:k2)
        hi=_annular_cell(ctx,X,k,j,κ,:k2;upper=true)
        e=w.centre[j]
        (;lo,hi,F=w.F[e],Fy=w.Fy[e])
    end
    (;lo,hi)=first(pairs).lo
    probes=NamedTuple[]
    if method===:auto
        for pair in pairs,cell in (pair.lo,pair.hi)
            push!(probes,_annular_poles(cell.blocks,cell.d,cell.hop,lo,hi;
                depth,radius,tol=pole_tolerance))
        end
    end
    poles=unique!(ComplexF64[z for p in probes for z in p.poles])
    hints=Float64[real(v.p) for p in probes for v in p.rejected if lo<real(v.p)<hi]
    unresolved=sum(p->p.unresolved,probes;init=0)
    result=linked_resonance_integral(t->_annular_group_sample(pairs,t),lo,hi;
        axis=:k2,method,poles,hints,unresolved,kwargs...)
    nodes,weights=Float64[],Float64[]
    if result.accepted
        rules=result.method===:poles ? (result.candidate,) : result.panels
        for rule in rules
            append!(nodes,rule.nodes)
            append!(weights,rule.weights)
        end
        all(>(0),weights) && isapprox(sum(weights),(hi-lo)/2;rtol=1.e-9) ||
            error("нарушена общая мера кольца")
    end
    return (;result...,k,indices=js,nodes,weights,probes,physical_validation=:pending)
end
