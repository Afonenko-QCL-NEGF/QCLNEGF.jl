# Обе меры считаются интегралами, не средними. Одна и та же положительная
# формула действует на все компоненты ответа и на обе кинетики.
_resonance_scale(y,w) = map(v->w*v,y)
_resonance_add(y,z) = map(+,y,z)
_resonance_sub(y,z) = map(-,y,z)
function _resonance_norm(y)
    return NamedTuple{keys(y)}(map(keys(y)) do name
        v = y[name]
        name===:profile ? norm(v,1) : name===:current ? norm(v,Inf) : norm(v)
    end)
end

function _resonance_limit(v,atol,rtol)
    a = atol isa Real ? map(_->atol,v) : atol
    a isa NamedTuple && keys(a)==keys(v) && all(x->isfinite(x) && x>0,a) ||
        throw(ArgumentError("нужен положительный допуск для каждой величины"))
    return map((x,y)->x+rtol*y,a,_resonance_norm(v))
end

_resonance_score(err,limit) = maximum(map(/,err,limit))

# Вложенные узлы Кленшоу–Кёртиса с обоими краями. Веса на [0,1]
# получаем из интегралов T_{2m} по мере dx. Чётность n произвольна.
function _resonance_cc(n)
    nodes = [(1-cospi(j/n))/2 for j in 0:n]
    weights = map(0:n) do j
        v = 1.
        for m in 1:n÷2
            c = 2m==n ? 1 : 2
            v -= c*cospi(2m*j/n)/(4m^2-1)
        end
        return v/(j==0 || j==n ? 2n : n)
    end
    return (;nodes,weights)
end

# У отдельного узла БДД есть независимая оценка численного незамыкания.
# Модули суммируются теми же положительными весами до сложения по панелям.
struct _ResonanceSample{V,E}
    value::V
    numerical_error::E
end

function _resonance_sum(y,weights)
    weighted(i) = _ResonanceSample(_resonance_scale(y[i].value,weights[i]),
        _resonance_scale(y[i].numerical_error,weights[i]))
    return mapreduce(weighted,_resonance_join,eachindex(y,weights))
end

function _resonance_join(a,b)
    return _ResonanceSample(_resonance_add(a.value,b.value),
        _resonance_add(a.numerical_error,b.numerical_error))
end

function _resonance_compare(high,low,other)
    signed = _resonance_sub(high.value,low.value)
    shift = _resonance_sub(high.value,other.value)
    discrepancy = map(max,_resonance_norm(signed),_resonance_norm(shift))
    numerical_error = map(+,high.numerical_error,
        map(max,low.numerical_error,other.numerical_error))
    error = map(+,discrepancy,numerical_error)
    return (;high.value,signed,shift,error,numerical_error)
end

# Независимый поиск экстремумов до сравнения порядков. У лоренциана
# обратная высота квадратична. Кандидата ищем даже в первой и последней
# половине шага, где внутреннего локального максимума может не быть.
# Гипотеза о форме пика определяет лишь разбиение, никогда его площадь.
function _resonance_scan(f,a,b,scan)
    x = collect(range(a,b,length=2scan+1))
    samples = f.(x)
    y = [_resonance_norm(t.value) for t in samples]
    h = (b-a)/(2scan)
    peaks = Float64[]
    for name in keys(first(y)), i in 2:length(x)-1
        l,m,r = y[i-1][name],y[i][name],y[i+1][name]
        m>=max(l,r) || (i==2 && l>m) || (i==length(x)-1 && r>m) || continue
        if min(l,m,r)>0
            l,r = m/l,m/r
            c = l+r-2
            if isfinite(c) && c>0
                t = (l-r)/(2c)
                width2 = 2/c-t^2
                if abs(t)<=1 && -sqrt(eps())<=width2<1
                    push!(peaks,clamp(x[i]+t*h,a,b))
                end
            end
        elseif m>0
            push!(peaks,x[i])
        end
    end
    return (;peaks=unique!(peaks),nodes=x,samples)
end

# Когда обязательные панели не вмещаются в бюджет, сохраняем оценку
# трапециями по всему интервалу. Допуск в этой ветви никогда не выдаётся.
function _resonance_preliminary(pilot,scale)
    (;nodes,samples) = pilot
    a,b = extrema(nodes)
    function trap(n)
        w = fill((b-a)*scale/n,n+1)
        w[1] *= .5
        w[end] *= .5
        return w
    end
    n = length(nodes)-1
    weights = trap(n)
    high = _resonance_sum(samples,weights)
    low = _resonance_sum(samples[1:2:end],trap(n÷2))
    state = _resonance_compare(high,low,low)
    return (;state...,lo=a,hi=b,depth=0,nodes,weights,shift=nothing)
end

function _resonance_panel(f,a,b,depth,scale,low,high,gl)
    h = b-a
    nodes = @. a+h*high.nodes
    nodes[1],nodes[end] = a,b
    weights = high.weights*(scale*h)
    y = f.(nodes)
    fine = _resonance_sum(y,weights)
    small = _resonance_sum(y[1:2:end],low.weights*(scale*h))
    # Сдвинутая граница не совпадает с серединой или делением следующего уровня.
    mid = a+h*7/16
    function gauss(u,v)
        c = (v-u)/2
        t = @. u+c*(1+gl.nodes)
        return _resonance_sum(f.(t),gl.weights*(scale*c))
    end
    other = _resonance_join(gauss(a,mid),gauss(mid,b))
    state = _resonance_compare(fine,small,other)
    return (;lo=a,hi=b,depth,state...,nodes,weights)
end

function _resonance_direct(f,cuts,scale,order,max_depth,budget,atol,rtol,pilot)
    low,high,gl = _resonance_cc(order),_resonance_cc(2order),gauss_rule(order+1)
    cost = length(high.nodes)+2length(gl.nodes)
    count = 0
    panels = NamedTuple[]
    if length(cuts)-1>budget÷cost
        p = _resonance_preliminary(pilot,scale)
        return (;panels=[p],evaluations=count,accepted=false,reason=:budget,
            p.value,p.error,p.signed,p.numerical_error,shift=nothing,rule=:trapezoid)
    end
    for (a,b) in zip(cuts[1:end-1],cuts[2:end])
        push!(panels,_resonance_panel(f,a,b,0,scale,low,high,gl))
        count += cost
    end
    while true
        total(k) = mapreduce(p->p[k],_resonance_add,panels)
        value,error = total(:value),total(:error)
        limit = _resonance_limit(value,atol,rtol)
        numerical_error = total(:numerical_error)
        score(p) = _resonance_score(p.error,limit)
        accepted = _resonance_score(error,limit)<=1
        idx = argmax([q.depth<max_depth ? score(q) : -1. for q in panels])
        old = panels[idx]
        mid = old.lo+(old.hi-old.lo)/2
        reason = accepted ? :tolerance :
            _resonance_score(numerical_error,limit)>1 ? :numerical_error :
            old.depth>=max_depth ? :depth :
            !(old.lo<mid<old.hi) ? :resolution :
            count+2cost>budget ? :budget : :refine
        if reason!==:refine
            return (;panels,evaluations=count,accepted,reason,value,error,numerical_error,
                signed=total(:signed),shift=total(:shift),rule=:clenshaw_curtis)
        end
        left = _resonance_panel(f,old.lo,mid,old.depth+1,scale,low,high,gl)
        right = _resonance_panel(f,mid,old.hi,old.depth+1,scale,low,high,gl)
        panels[idx] = left
        insert!(panels,idx+1,right)
        count += 2cost
    end
end

"""
    linked_resonance_integral(f, lo, hi; axis=:energy, poles=[], unresolved=0,
        method=:auto, order=8, scan=4, max_depth=16, max_evaluations=4096,
        atol=1e-10, rtol=1e-8, hints=[])

Положительный интеграл `f(t)::NamedTuple` по `dE` либо `d(κ²)/2` (`axis=:k2`).
В каждом поле ответа ожидаются скаляр, вектор или матрица. Абсолютный
допуск задаётся числом или именованным кортежем. Для `profile` используется
L¹, для `current` максимум по граням, для матриц норма Фробениуса.

`poles` содержит комплексные положения пиков. Дополнительные вещественные
границы можно передать в `hints`. При неполном наборе
(`unresolved>0`) или `method=:direct` возвращается результат прямого
разбиения. Успех требует независимой проверки вложенного порядка и сдвига.
`accepted=false` означает неопределённость. При недостаточном бюджете
для начальных панелей сохраняется предварительная сумма трапеций.
При бюджете меньше трёх узлов `value` и `error` равны `nothing`.
"""
function linked_resonance_integral(f,lo,hi;axis=:energy,poles=ComplexF64[],unresolved=0,
        method=:auto,order=8,scan=4,max_depth=16,max_evaluations=4096,
        atol=1.e-10,rtol=1.e-8,hints=Float64[])
    a,b = Float64(lo),Float64(hi)
    h = b-a
    isfinite(h) && h>0 && axis in (:energy,:k2) && (axis!==:k2 || a>=0) &&
        method in (:auto,:direct) && order isa Int && 2<=order<=32 &&
        scan isa Int && 1<=scan<=1024 && max_depth isa Int && 0<=max_depth<=64 &&
        max_evaluations isa Int && max_evaluations>=0 &&
        unresolved isa Int && unresolved>=0 && 0<=rtol<1 && all(t->t isa Real && isfinite(t),hints) &&
        (atol isa Real || atol isa NamedTuple) && all(x->isfinite(x) && x>0,atol) &&
        all(z->isfinite(z) && !iszero(imag(z)),poles) ||
        throw(ArgumentError("неверная мера, порядок, бюджет или полюсы"))
    scale = axis===:k2 ? .5 : 1.
    params = (;axis,lo=a,hi=b,order,scan,max_depth,max_evaluations,atol,rtol,
        unresolved,poles,hints,requested=method)
    if max_evaluations<3
        return (;params...,method=:direct,accepted=false,reason=:budget,evaluations=0,
            value=nothing,error=nothing,signed=nothing,shift=nothing,panels=NamedTuple[],
            peaks=Float64[],candidate=nothing,fallback=:budget,numerical_error=nothing,rule=:none)
    end
    function sample(x)
        y = f(x)
        v = y isa _ResonanceSample ? y.value : y
        v isa NamedTuple && !isempty(v) && all(u->all(isfinite,u),v) ||
            throw(ArgumentError("неконечная или пустая подынтегральная величина"))
        if y isa _ResonanceSample
            all(t->isfinite(t) && t>=0,y.numerical_error) ||
                throw(ArgumentError("неверная оценка численного незамыкания"))
            return y
        end
        return _ResonanceSample(v,map(_->0.,v))
    end
    steps = min(scan,(max_evaluations-1)÷2)
    pilot = _resonance_scan(sample,a,b,steps)
    _resonance_limit(first(pilot.samples).value,atol,rtol)
    peaks = pilot.peaks
    marks = [a;b;peaks;hints]
    for z in poles
        imag_width = abs(imag(z))
        imag_width<h/4 && a<real(z)<b && push!(marks,real(z))
    end
    unresolved>0 && append!(marks,a .+ h.*[3/16,7/16,11/16,15/16])
    # Сохраняем края, даже когда несколько индикаторов дали один экстремум.
    cuts = Float64[a]
    tol = 32eps(Float64)*max(abs(a),abs(b))
    for t in sort!(marks)
        t-last(cuts)>tol && t<b-tol && push!(cuts,t)
    end
    push!(cuts,b)
    count = length(pilot.nodes)
    direct = _resonance_direct(sample,cuts,scale,order,max_depth,
        max_evaluations-count,atol,rtol,pilot)
    count += direct.evaluations
    base = (;params...,direct...,method=:direct,evaluations=count,peaks,candidate=nothing)
    method===:direct && return (;base...,fallback=:requested)
    unresolved>0 && return (;base...,fallback=:incomplete_poles)
    isempty(poles) && return (;base...,fallback=:no_poles)
    length(poles)>=order && return (;base...,fallback=:too_many_poles)
    direct.accepted || return (;base...,fallback=:control)
    count+3order<=max_evaluations || return (;base...,fallback=:candidate_budget)
    # Отражение относительно вещественной оси не меняет |D|².
    z = [complex(real(p)-a,abs(imag(p))) for p in poles]
    rules = try
        (_annular_gauss(z,0.,h,order),_annular_gauss(z,0.,h,2order))
    catch ex
        ex isa ArgumentError || rethrow()
        return (;base...,fallback=:pole_rule)
    end
    nodes = a .+ rules[2].nodes
    weights = (scale*h)*rules[2].weights
    r = _resonance_sum(sample.(a .+ rules[1].nodes),(scale*h)*rules[1].weights)
    fine = _resonance_sum(sample.(nodes),weights)
    check = _resonance_compare(fine,r,_ResonanceSample(direct.value,map(zero,direct.error)))
    error = map(+,direct.error,check.error)
    numerical_error = map(+,direct.numerical_error,check.numerical_error)
    candidate = (;check...,nodes,weights)
    out = (;base...,candidate,evaluations=count+3order)
    _resonance_score(error,_resonance_limit(fine.value,atol,rtol))<=1 ||
        return (;out...,fallback=:disagreement)
    return (;out...,method=:poles,fallback=:none,rule=:gauss,check.value,error,
        check.signed,check.shift,numerical_error)
end
