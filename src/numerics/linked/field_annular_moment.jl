# Первый момент s = (t-m)/h, t = κ². Из (M-tD)G=I и (M-tD)L=N G†
# достаточно центрального блока и двух соседних строк. У N и P нет
# матричных элементов между периодами. Деление на D выполняется слева.
function _annular_moment(cell,matrices)
    (;blocks,rates,d,frame,lo,hi,hop) = cell
    cell.axis===:k2 || throw(ArgumentError("для момента κ² нужно кольцо"))
    h = (hi-lo)/2
    m = lo+h
    h>0 && lo<m<hi && all(>(0),d) ||
        throw(ArgumentError("неразрешимая мера первого момента"))
    rows = 2:length(d)+1
    mid = length(blocks)÷2+1
    B = blocks[mid]-m*Diagonal(d)
    n,p = rates[mid]
    centre(A) = view(A,rows,rows)
    R = centre(matrices.G)
    function linear(A,source)
        Y = B*centre(A)
        @views Y[1,:] .-= hop.*A[1,rows]
        @views Y[end,:] .-= hop.*A[end,rows]
        if isnothing(source)
            for i in axes(Y,1)
                Y[i,i] -= 1
            end
        else
            Y .-= frame*(source*(R*frame)')
        end
        return Y ./ (h.*d)
    end
    mean = (;G=R,L=centre(matrices.L),P=centre(matrices.P))
    moment = (;G=linear(matrices.G,nothing),L=linear(matrices.L,n),P=linear(matrices.P,p))
    return (;mean,moment)
end

_annular_centre(x) = map(A->view(A,2:size(A,1)-1,2:size(A,2)-1),x)

# При постоянной функции момент бывает нулевым. Нормируем отклонение
# масштабом исходной матрицы той же кинетики и проверяем также оба шва.
function _annular_moment_error(cell,reference,a,b)
    matrix = maximum(map((z,x,y)->norm(x-y)/max(norm(z),eps(Float64)),reference,a,b))
    diff = map(-,a,b)
    delta = _annular_centre(diff)
    weight = _annular_measure(cell)
    seams = (cell.hop*imag(diff.L[1,2]),cell.hop*imag(diff.L[end-1,end]))
    raw = _annular_observables(cell,delta.G,delta.L,delta.P,seams,cell.energy)
    errors = _resonance_norm(_resonance_scale(raw,weight))
    h = weight*cell.scale
    profile = h*norm(real.(diag(delta.P)),1)/cell.p.target_dimless
    links = [cell.hop;cell.links;cell.hop]
    current = 2h*cell.p.current_scale*norm(links.*imag.(diag(diff.P,1)),Inf)
    limits = _CONTACT_LIMITS
    ratio = max(matrix/1.e-8,maximum(map(/,errors,limits)),
        profile/limits.profile,current/limits.current)
    return (;matrix,errors,profile_p=profile,current_p=current,ratio)
end

function _annular_moment_check(x)
    function half(sign)
        G,L,P = map((v,u)->(v+sign*u)/2,x.mean,x.moment)
        skew = max(_annular_distance(L,L'),_annular_distance(P,P'))
        A = im*(G-G')
        closure = norm(A-L-P)/max(1.,norm(A))
        psd = min(eigmin(Hermitian((L+L')/2)),eigmin(Hermitian((P+P')/2)))
        return (;skew,closure,psd)
    end
    return (half(-1),half(1))
end

"""
    linked_annular_moment(ctx, X, k, j; κ, at_energy=nothing, degree=1,
        orders=(8,12,16,24), max_dimension=256)

Проверяет среднее и моменты G, L, P в физических координатах
центрального периода при постоянных источниках на кольце. Как в
[`linked_annular_contacts`](@ref), `k,j` задают кольцо и ячейку энергии.
При `t=κ²` на `[lo,hi]` мера среднего равна `dt/(hi-lo)`, координата
`s=(2t-lo-hi)/(hi-lo)`. Поле `mean` содержит ⟨X⟩, `moment` содержит
⟨sX⟩. Для аффинной вершины A+sB среднее её произведения с X равно
A⟨X⟩+B⟨sX⟩. Площадь кольца, спин и вес энергии в матрицы не включены.

Для целого `degree` от 1 до 16 поле `moments[l+1]` содержит ⟨Pₗ(s)X⟩
без множителя 2l+1. Вес Pₗ — полином Лежандра. Сравниваются целое
кольцо и обе половины, токи на всех гранях и положительные веса
(1±Pₗ)/2. При отказе `accepted=false` матрицы результата отсутствуют.
Диагностика не меняет вход и не оценивает ошибку модели с постоянной
Σ или выбора степени приближения конкретной вершины.
"""
function linked_annular_moment(ctx,X,k,j;κ,at_energy=nothing,degree=1,
        orders=(8,12,16,24),max_dimension=256)
    degree isa Int && 1<=degree<=16 || throw(ArgumentError("неверная степень"))
    cell = _annular_cell(ctx,X,k,j,κ,:k2;at_energy)
    (;lo,hi) = cell
    mid = lo+(hi-lo)/2
    lo<mid<hi || throw(ArgumentError("неразрешимое разбиение кольца"))
    pieces = (cell,(;cell...,hi=mid),(;cell...,lo=mid))
    meta = (;k,j,lo,hi,cell.energy,degree,physical_validation=:pending)
    report = NamedTuple[]
    results = Vector[]
    function refused(reason,error=nothing)
        return (;meta...,accepted=false,reason,report,error,mean=nothing,moment=nothing,
            moments=nothing)
    end
    for part in pieces
        val = _annular_contacts(part;orders,max_dimension)
        push!(report,(;part.lo,part.hi,val.accepted,val.reason,val.order,val.method,
            val.fallback,val.closure))
        val.accepted || return refused(:integration,val.error)
        r = try
            _annular_weighted_blocks(part,val,degree)
        catch ex
            ex isa Union{ArgumentError,LinearAlgebra.SingularException} || rethrow()
            return refused(:weights,sprint(showerror,ex))
        end
        all(x->all(v->all(isfinite,v),x),r) || return refused(:nonfinite)
        anchor = _annular_moment_error(part,val.matrices,val.matrices,first(r))
        anchor.ratio<=1 || return refused(:anchor,anchor)
        push!(results,r)
    end
    whole,left,right = results
    joined = _annular_join_polynomials(left,right)
    split = map((a,b)->_annular_moment_error(cell,whole[1],a,b),whole,joined)
    mean,moment = split[1:2]
    all(v->v.ratio<=1,split) || return refused(:split,(;mean,moment,split))
    function check(x,l)
        return _annular_moment_check((;mean=_annular_centre(x[1]),moment=_annular_centre(x[l+1])))
    end
    positive = [[check(x,l) for x in results] for l in 1:degree]
    error = (;mean,moment,checks=positive[1],split,positive)
    for level in positive, pair in level, test in pair
        max(test.skew,test.closure)<=1.e-8 || return refused(:identity,error)
        test.psd>=-1.e-10 || return refused(:positivity,error)
    end
    moments = map(_annular_centre,whole)
    return (;meta...,accepted=true,reason=:tolerance,report,error,
        mean=moments[1],moment=moments[2],moments)
end
