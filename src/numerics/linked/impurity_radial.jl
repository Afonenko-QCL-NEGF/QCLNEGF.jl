# Площадь пересечения двух дисков на расстоянии q. Углы от 0 до π,
# включая внутреннее касание при разных радиусах.
function _annular_lens(r,s,q)
    (iszero(min(r,s)) || q>=r+s) && return zero(q)
    q<=abs(r-s) && return one(q)*π*min(r,s)^2
    y = sqrt((r+s-q)*(r+s+q)*(q-r+s)*(q+r-s))
    x = (r-s)*(r+s)
    return r^2*atan(y,q^2+x) + s^2*atan(y,q^2-x) - y/2
end

function _annular_area(a,b,c,d,q)
    area = (_annular_lens(b,d,q)-_annular_lens(a,d,q)) -
        (_annular_lens(b,c,q)-_annular_lens(a,c,q))
    # Вблизи касания пересчитать маленькую разность площадей, сохраняя знак.
    if area<=2e-8*max(b^2,d^2)
        A,B,C,D,Q = map(BigFloat,(a,b,c,d,q))
        area = Float64((_annular_lens(B,D,Q)-_annular_lens(A,D,Q)) -
                       (_annular_lens(B,C,Q)-_annular_lens(A,C,Q)))
    end
    return area
end

function _annular_faces(grids)
    κ,w = grids.κ,grids.wᵏ
    Base.require_one_based_indexing(κ,w)
    length(w)==length(κ)>0 || throw(DimensionMismatch("радиальная мера"))
    all(t->isfinite(t) && t>0,w) && all(isfinite,κ) && first(κ)>=0 &&
        all(>(0),diff(κ)) || throw(ArgumentError("неверные радиальные узлы или веса"))
    faces = sqrt.(4π .* [0.;cumsum(w)])
    tol = 64eps(Float64)*max(1.,last(faces))
    isfinite(last(faces)) && all(>(0),diff(faces)) &&
        all(faces[i]-tol<=κ[i]<=faces[i+1]+tol for i in eachindex(κ)) ||
        throw(ArgumentError("радиальный узел вне ячейки своей меры"))
    return faces
end

# Две равномерные площади A и B. Плотность модуля разности импульсов
# равна 2πq · area(A ∩ (B + q))/(|A|·|B|). Для каждой пары ∫dP = 1.
function _annular_transfer(faces,kin,kout,rule)
    i,j = minmax(kin,kout)
    1<=i<=j<length(faces) || throw(BoundsError(faces,(kin,kout)))
    a,b,c,d = faces[i],faces[i+1],faces[j],faces[j+1]
    lo,hi = max(0.,c-b),b+d
    marks = [lo,hi]
    for r in (a,b), s in (c,d), t in (abs(r-s),r+s)
        lo<t<hi && push!(marks,t)
    end
    # Для узких колец сгущаем разбиение к концам носителя.
    step = min(b-a,d-c)
    step>0 || throw(ArgumentError("вырожденная ячейка импульса"))
    while step<(hi-lo)/2
        push!(marks,lo+step,hi-step)
        step *= 2
    end
    sort!(unique!(marks))
    q,weight = Float64[],Float64[]
    den = π*(b-a)*(b+a)*(d-c)*(d+c)
    for m in 1:length(marks)-1
        left,right = marks[m],marks[m+1]
        right-left<=16eps(hi) && continue
        span = (right-left)/2
        for n in eachindex(rule.nodes)
            h,cx = sincospi(rule.nodes[n]/2)
            v = left+span*(1+h)
            lo<v<hi || throw(ArgumentError("неразрешимый интервал переданного импульса"))
            u = rule.weights[n]*(π/2)*span*cx*(2v*_annular_area(a,b,c,d,v)/den)
            u>0 && isfinite(u) || error("неположительный вес кольцевой меры")
            push!(q,v)
            push!(weight,u)
        end
    end
    A,B,C,D = a^2,b^2,c^2,d^2
    m2 = (A+B+C+D)/2
    m4 = ((A*A+A*B+B*B)+(C*C+C*D+D*D))/3+(A+B)*(C+D)
    err = max(abs(sum(weight)-1),abs(sum(weight.*q.^2)/m2-1),abs(sum(weight.*q.^4)/m4-1))
    err<=2e-10 || error("нарушены моменты 0, 2 или 4 кольцевой меры, ошибка $err")
    return (;q,weight,moment_error=err)
end

# Веса радиальной меры источника учитываются затем в операторе рассеяния.
function _annular_impurity(impurity_at,faces,kin,kout,rule)
    (;q,weight) = _annular_transfer(faces,kin,kout,rule)
    result = first(weight) .* impurity_at(first(q))
    for n in 2:length(q)
        matrix = impurity_at(q[n])
        result .+= weight[n] .* matrix
    end
    all(isfinite,result) || error("неконечная ковариация примесей")
    return result
end
