# Порядок и допуск совпадают с _annular_gauss. На выходе повторяем
# проверку в фактически представимых узлах t, после переноса и нормировки.
const _MODULAR_RADIAL_TOL = 1.e-9

function _modular_radial_check(x,w,λ,degree)
    err = maximum(abs(sum(w[i]*x[i]^j for i in eachindex(x))-1/(j+1))
        for j in 0:degree)
    isempty(λ) && return err
    g,K = _annular_factors(λ,0.,1.)
    V = inv.(λ .- transpose(x))
    # Не нормируем всю матрицу на самый высокий пик. Иначе он может
    # скрыть ошибку другой линии или смешанного члена в G Σ G†.
    defect(y,z) = abs(y-z)/max(1.,abs(z))
    return max(err,maximum(defect.(V*w,g)),maximum(defect.((V.*transpose(w))*V',K)))
end

# Для кратного полюса нужны также положительные моменты |λ-x|^(-2r).
# Убираем узкую линию заменой θ=atan((x-a)/b). Для внешнего полюса
# берём дополнительный угол, чтобы не вычитать два числа вблизи π/2.
# Масштаб s = min |λ-x| ограничивает степени единицей. Эта скалярная
# проверка не требует дополнительных обращений Грина.
function _modular_radial_repeated(x,w,z,m,ref)
    a,b = real(z),abs(imag(z))
    d = abs(a-clamp(a,0.,1.))
    s = hypot(d,b)
    f = @. (s/abs(z-x))^2
    if b<=sqrt(eps(Float64)/m)*d
        # Строго внешний полюс. При m(b/d)² ≤ eps даже высший момент
        # совпадает с вещественным пределом до округления.
        exact(r) = -d*expm1(-(2r-1)*log1p(1/d))/(2r-1)
        return all(r->abs(sum(w.*f.^r)/exact(r)-1)<=_MODULAR_RADIAL_TOL,2:m)
    end
    span = atan(b,a*(a-1)+b*b)
    start = iszero(d) ? atan(-a,b) : atan(b,d+1)
    θ = @. start + (span/2)*(1+ref.nodes)
    c = iszero(d) ? cos.(θ).^2 : (sin.(θ)./(b/s)).^2
    scale = s^2*(span/b)/2
    for r in 2:m
        expected = scale*sum(ref.weights.*c.^(r-1))
        abs(sum(w.*f.^r)/expected-1)<=_MODULAR_RADIAL_TOL || return false
    end
    return true
end

# Отбор по эллипсу не разрешает терять хвосты соседних линий. Для всех
# не вошедших в знаменатель кандидатов сверяем обе скалярные первообразные.
# В отличие от _annular_factors здесь не нужна матрица размера всего спектра.
function _modular_radial_tail(x,w,z)
    a,b = real(z),abs(imag(z))
    g = abs(z)>2 ? -log1p(-inv(z)) : log(z)-log(z-1)
    d = abs(a-clamp(a,0.,1.))
    k = b<=sqrt(eps(Float64))*d ? inv(a*(a-1)) : atan(b,a*(a-1)+b*b)/b
    v,h = zero(ComplexF64),0.
    for i in eachindex(x)
        u = inv(z-x[i])
        v += w[i]*u
        h += w[i]*abs2(u)
    end
    return abs(v-g)<=_MODULAR_RADIAL_TOL*abs(g) && abs(h-k)<=_MODULAR_RADIAL_TOL*k
end

function _modular_radial_panel(a,b,width,poles,order,offset,probe=nothing)
    h = b-a
    !isempty(poles) && isnothing(probe) && (probe=gauss_rule(32))
    rule = _annular_gauss(poles,a,b,order;probe)
    (;nodes,degree) = rule
    a<nodes[1]<nodes[end]<b && all(>(0),diff(nodes)) ||
        throw(ArgumentError("непредставимые узлы кольца"))
    weights = rule.weights*((h/width)/sum(rule.weights))
    all(t->isfinite(t) && t>0,weights) && abs(sum(weights)-h/width)<=2.e-13 ||
        throw(ArgumentError("непредставимые веса кольца"))
    x,w = (nodes .- a)./h,weights.*(width/h)
    λ = (poles .- a)./h
    check = _modular_radial_check(x,w,λ,degree)
    check<=_MODULAR_RADIAL_TOL || throw(ArgumentError("нарушены моменты кольца"))
    panel = (;lo=a,hi=b,first=offset+1,last=offset+order,poles,degree,check)
    return (;nodes,weights,panel,x,w)
end

"""
    _modular_radial_rule(lo,hi,poles; order,complete,method=:rational,max_nodes=256)

Общая положительная мера на родительском кольце для всех связанных энергий
и обеих кинетик при одних U и Σ. `nodes` заданы в t=(k∥ L₀)², `weights`
усредняют по dt/(hi-lo). Площадь исходного кольца учитывает вызывающий код.
В `poles` на входе нужен весь спектр с кратностями. На выходе остаются
множители знаменателей по панелям в том же t. В каждой панели `first:last`
указывает её узлы и веса в общей мере, `degree` относится к полиномам.

`check` проверяет моменты формулы, без утверждения о разрешении кинетик.
Неполный список, срыв контроля или исчерпание бюджета отменяют выбор на
всём кольце. В этом случае `:direct` возвращает исходный GL(order) с причиной
отказа. Его точность требует отдельного прямого сравнения.
"""
function _modular_radial_rule(lo,hi,poles;order::Int,complete::Bool,
        method::Symbol=:rational,max_nodes::Int=256)
    lo,hi = Float64(lo),Float64(hi)
    0<=lo<hi && isfinite(hi) && 2<=order<=64 && max_nodes>=order &&
        method in (:gauss,:rational) || throw(ArgumentError("неверная мера, метод или бюджет кольца"))
    width = hi-lo
    function plain(reason)
        p = _modular_radial_panel(lo,hi,width,ComplexF64[],order,0)
        mode = reason===:requested ? :gauss : :direct
        return (;p.nodes,p.weights,poles=p.panel.poles,mode,reason,check=p.panel.check,
            panels=[p.panel])
    end
    method===:gauss && return plain(:requested)
    complete || return plain(:incomplete_poles)
    spectrum = ComplexF64[z for z in poles]
    for z in spectrum
        isfinite(z) || return plain(:invalid_poles)
        if imag(z)<=0
            lo<=real(z)<=hi && return plain(:invalid_poles)
            imag(z)>=-128eps(Float64)*max(1.,abs(z)) || return plain(:invalid_poles)
        end
        abs(z-clamp(real(z),lo,hi))/width>=128eps(Float64) || return plain(:resolution)
    end
    sort!(spectrum;by=z->(real(z),imag(z)))
    nodes,weights,used = Float64[],Float64[],ComplexF64[]
    panels = NamedTuple[]
    pending = [(lo,hi)]
    # Вспомогательные узлы скалярной меры одни на все панели. Обычный
    # Гаусс не требует ни опоры Стилтьеса, ни интеграла кратного полюса.
    probe,ref = nothing,nothing
    while !isempty(pending)
        a,b = pop!(pending)
        h = b-a
        # Сумма расстояний до фокусов на [0,1] равна (ρ+1/ρ)/2.
        # Как в _annular_poles, ρ=2.5. Включаем и соседей через край.
        near(z) = imag(z)>0 && abs(z-a)+abs(z-b)<=1.45h
        selected = filter(near,spectrum)
        if length(selected)<order
            !isempty(selected) && isnothing(probe) && (probe=gauss_rule(32))
            p = try
                _modular_radial_panel(a,b,width,selected,order,length(nodes),probe)
            catch ex
                ex isa ArgumentError || (ex isa LinearAlgebra.LAPACKException && ex.info>0) ||
                    rethrow()
                return plain(:moments)
            end
            resolved = true
            i = 1
            while i<=length(spectrum)
                z = spectrum[i]
                j = i+1
                while j<=length(spectrum) && spectrum[j]==z
                    j += 1
                end
                λ = (z-a)/h
                isfinite(λ) || return plain(:resolution)
                m = j-i
                if !near(z) && !_modular_radial_tail(p.x,p.w,λ)
                    resolved = false
                    break
                end
                if m>1
                    isnothing(ref) && (ref=gauss_rule(64))
                    if !_modular_radial_repeated(p.x,p.w,λ,m,ref)
                        near(z) && return plain(:moments)
                        resolved = false
                        break
                    end
                end
                i = j
            end
            if resolved
                append!(nodes,p.nodes)
                append!(weights,p.weights)
                append!(used,selected)
                push!(panels,p.panel)
                continue
            end
        end
        # Ни одна панель не занимает узлы, зарезервированные соседями.
        length(panels)+length(pending)+2<=max_nodes÷order || return plain(:budget)
        mid = a+h/2
        if length(selected)>=order
            j = length(selected)÷2
            left,right = real(selected[j]),real(selected[j+1])
            mid = clamp(left+(right-left)/2,a+h/4,b-h/4)
        end
        a<mid<b || return plain(:resolution)
        push!(pending,(mid,b),(a,mid))
    end
    abs(sum(weights)-1)<=2.e-13 || return plain(:moments)
    mode,reason = isempty(used) ? (:gauss,:no_poles) : (:rational,:ok)
    check = maximum(p->p.check,panels)
    return (;nodes,weights,poles=used,mode,reason,check,panels)
end
