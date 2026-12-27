export linked_modular_cell_support_plan, linked_modular_cell_support

struct _ModularCellSupportPlan
    bounds::Vector{Float64}
    drift::Float64
end

"""
    linked_modular_cell_support_plan(rule)

Подготовить открытые промежутки общей меры по φ=(E−Eᵢ)/h. Узлы
`rule.nodes` лежат строго между −½ и ½, веса `rule.weights` положительны
и в сумме дают единицу. Перестановка пар не влияет на результат.
План не содержит состояния. Границы ячейки добавляются только для
контроля зазоров, вычислять отклик на них не нужно.
"""
function linked_modular_cell_support_plan(rule)
    nodes,weights = rule.nodes,rule.weights
    n = length(nodes)
    n==length(weights)>0 || throw(ArgumentError("не совпали размеры меры ячейки"))
    valid(x) = x isa Real && !(x isa Bool) && isfinite(x)
    all(valid,nodes) && all(valid,weights) ||
        throw(ArgumentError("нужны конечные вещественные узлы и веса"))
    p = sort!(Float64[iszero(x) ? 0. : x for x in nodes])
    w = sort!(Float64[x for x in weights])
    # Одинаковая последовательность сложений для независимого чтения.
    drift = abs(foldl(+,w;init=0.)-1.)
    -.5<first(p) && last(p)<.5 && all(i->p[i-1]<p[i],2:n) &&
        first(w)>0 && drift<2.e-13 || throw(ArgumentError("неверная мера ячейки"))
    return _ModularCellSupportPlan([-.5;p;.5],drift)
end

_modular_support_tol(x) = 128eps(Float64)*max(1.,abs(x))

function _modular_support_real(x,s)
    x isa Number && !(x isa Bool) || throw(ArgumentError("нужен скалярный отклик"))
    a,b = Float64(real(x))/s,Float64(imag(x))/s
    isfinite(a) && abs(b)<=_modular_support_tol(a) ||
        throw(ArgumentError("нечисловая или комплексная диагональ отклика"))
    return a
end

function _modular_support_scalars(m,s)
    return map(v->_modular_support_real(v,s),(m.mass,m.m1,m.m2))
end

function _modular_support_invalid(m)
    m0,m1,m2 = m
    tol = _modular_support_tol(maximum(abs,m))
    # M₀−M₂ ≥ 0 и неотрицательна матрица Ханкеля с поправкой tol·I.
    return m0 < -tol || m2 < -tol || m2-m0>tol ||
        abs(m1)>sqrt(m0+tol)*sqrt(m2+tol)
end

function _modular_support_gap(plan,h,d,component)
    m0,m1,m2 = h
    # S/M₀=(μ−a)(b−μ)−var. Для положительной меры только промежуток
    # с μ внутри может дать S>0. При совпадении с узлом берём левый.
    mean = m0>0 ? clamp(m1/m0,-1.,1.)/2 : 0.
    x = plan.bounds
    j = clamp(searchsortedfirst(x,mean),2,length(x))
    left,right = x[j-1],x[j]
    a,b = 2left,2right
    value = ((a+b)*m1-m2)-(a*b)*m0
    uncertainty = d[3]+abs(a+b)*d[2]+abs(a*b)*d[1]+
        4*_modular_support_tol(maximum(abs,h))
    # При ширине меньше разрешения нулевой квадрат зазора не делим.
    width2 = (right-left)^2
    flag = value>uncertainty && width2>0
    lower = flag ? (value-uncertainty)/width2 : 0.
    all(isfinite,(value,uncertainty,lower)) || throw(ArgumentError("переполнение оценки зазора"))
    return (;flag,value,uncertainty,lower,left,right,component)
end

function _modular_support_mass(plan,m0,d0,lo,hi,component)
    lo<=hi || throw(ArgumentError("перепутаны экстремумы отклика"))
    above = m0-hi>=lo-m0
    bound = above ? hi : lo
    value = above ? m0-hi : lo-m0
    uncertainty = d0+_modular_support_tol(max(abs(bound),abs(m0)))+plan.drift*abs(bound)
    flag = value>uncertainty
    lower = flag ? value-uncertainty : 0.
    all(isfinite,(lo,hi,value,uncertainty,lower)) ||
        throw(ArgumentError("переполнение оценки достижимости массы"))
    side = flag ? (above ? :above : :below) : :none
    return (;flag,value,uncertainty,lower,side,minimum=lo,maximum=hi,component)
end

function _modular_support_result(gap,mass,arc_difference,invalid_low,invalid_high,invalid_values)
    valid = !(invalid_low || invalid_high || invalid_values)
    isfinite(arc_difference) || throw(ArgumentError("переполнение разности дуг"))
    if !valid
        gap = merge(gap,(;flag=false,lower=0.))
        mass = merge(mass,(;flag=false,lower=0.,side=:none))
    end
    return (;gap,mass,arc_difference,valid,invalid_low,invalid_high,invalid_values,
        coverage_verified=false)
end

function _modular_support_one(plan,l,h,lo,hi,component)
    d = map((a,b)->abs(a-b),l,h)
    gap = _modular_support_gap(plan,h,d,component)
    mass = _modular_support_mass(plan,h[1],d[1],lo,hi,component)
    return _modular_support_result(gap,mass,maximum(d),_modular_support_invalid(l),
        _modular_support_invalid(h),lo < -_modular_support_tol(lo))
end

function _modular_support_matrix(a,n,s)
    a isa AbstractMatrix && size(a)==(n,n) ||
        throw(ArgumentError("различаются размеры матриц отклика"))
    m = Matrix{ComplexF64}(a)./s
    tol = n*_modular_support_tol(norm(m))
    isfinite(tol) && norm(m-m')<=tol ||
        throw(ArgumentError("требуется конечная эрмитова матрица"))
    return m
end

function _modular_support_matrices(m,n,s)
    a,b,c = map(x->_modular_support_matrix(x,n,s),(m.mass,m.m1,m.m2))
    tol = n*_modular_support_tol(max(norm(a),norm(b),norm(c)))
    invalid = eigmin(Hermitian(a-c)) < -tol || eigmin(Hermitian([a b;b c])) < -tol
    return (a,b,c),invalid
end

_modular_support_entry(a,i) = real(iszero(i) ? tr(a) : a[i,i])

# Прямой малый контроль. Помимо диагоналей обязательно измеряем след
# каждого отдельного отсчёта до поиска экстремумов. Сумма максимумов
# разных диагоналей может оказаться недостижимой ни при одной фазе.
function _modular_support_full(low,high,plan,values,s)
    n = size(high.mass,1)
    n>0 || throw(ArgumentError("пустая матрица спектра"))
    l,invalid_low = _modular_support_matrices(low,n,s)
    h,invalid_high = _modular_support_matrices(high,n,s)
    lo,hi = fill(Inf,n+1),fill(-Inf,n+1)
    invalid_values = false
    for v in values
        m = _modular_support_matrix(v,n,s)
        invalid_values |= eigmin(Hermitian(m)) < -n*_modular_support_tol(norm(m))
        for i in 0:n
            x = _modular_support_entry(m,i)
            lo[i+1] = min(lo[i+1],x)
            hi[i+1] = max(hi[i+1],x)
        end
    end
    check(i) = _modular_support_one(plan,map(a->_modular_support_entry(a,i),l),
        map(a->_modular_support_entry(a,i),h),lo[i+1],hi[i+1],i)
    # При равенстве оценок сохраняем первую диагональ, след проверяем последним.
    first = check(1)
    gap,mass,arc = first.gap,first.mass,first.arc_difference
    invalid_low |= first.invalid_low
    invalid_high |= first.invalid_high
    invalid_values |= first.invalid_values
    for j in 2:n+1
        r = check(j==n+1 ? 0 : j)
        r.gap.lower>gap.lower && (gap=r.gap)
        r.mass.lower>mass.lower && (mass=r.mass)
        arc = max(arc,r.arc_difference)
        invalid_low |= r.invalid_low
        invalid_high |= r.invalid_high
        invalid_values |= r.invalid_values
    end
    return _modular_support_result(gap,mass,arc,invalid_low,invalid_high,invalid_values)
end

"""
    linked_modular_cell_support(low, high, plan, values; scale=1., component=1)

Проверить достижимость моментов одной ячейки и кольца на общей опоре
из `linked_modular_cell_support_plan`. Оба порядка дуги имеют поля
`mass, m1, m2` с интегралами (2φ)ʲ A dE/(2π), j=0,1,2.
По узлам передаются **невзвешенные** значения hA/(2π), h — полный
энергетический шаг. Все величины делятся на один масштаб `scale`
(обычно ‖Π‖). Для скаляра вместо вектора отсчётов допустимы готовые
`(;minimum,maximum)`. Экстремумы собираются заново на всех узлах
при каждом изменении опоры, U или источников. Для малой задачи допустим
вектор квадратных матриц и матричные моменты. Тогда независимо сравниваются
диагонали и след (`component=0`), возвращается максимум `lower`.

`gap.value` — интеграл (t−a)(b−t) dM для t=2φ, a=2left, b=2right.
На узлах он неположителен. `mass.value` — знаковый выход M₀ за пределы
отсчётов. `uncertainty` учитывает разность дуг и округление.
`flag` указывает на превышение, `lower` оценивает массу зазора либо
величину превышения после вычитания неопределённости. Общая ошибка
двух дуг неизвестна. При нарушенной положительности `valid=false`,
обе отметки отключаются. Молчание проверок не доказывает полноту.
"""
function linked_modular_cell_support(low,high,plan::_ModularCellSupportPlan,values;
        scale::Real=1.,component::Int=1)
    s = Float64(scale)
    !(scale isa Bool) && 0<s<Inf && component>=0 ||
        throw(ArgumentError("неверный масштаб или номер компоненты"))
    if values isa NamedTuple
        lo = _modular_support_real(values.minimum,s)
        hi = _modular_support_real(values.maximum,s)
    else
        values isa AbstractVector && length(values)==length(plan.bounds)-2 ||
            throw(ArgumentError("число отсчётов не совпадает с опорой"))
        high.mass isa AbstractMatrix && return _modular_support_full(low,high,plan,values,s)
        lo,hi = extrema(x->_modular_support_real(x,s),values)
    end
    return _modular_support_one(plan,_modular_support_scalars(low,s),
        _modular_support_scalars(high,s),lo,hi,component)
end
