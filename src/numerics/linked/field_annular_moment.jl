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

# Приводим два локальных момента к общему центру и ширине. При s=0
# или постоянной функции момент бывает нулевым, поэтому нормируем его
# погрешность масштабом исходной матрицы той же кинетики.
function _annular_join_moments(left,right)
    mean = map((x,y)->(x+y)/2,left.mean,right.mean)
    moment = map((l,r,u,v)->((r-l)+(u+v))/4,
        left.mean,right.mean,left.moment,right.moment)
    return (;mean,moment)
end

function _annular_moment_error(cell,reference,a,b)
    matrix = maximum(map((z,x,y)->norm(x-y)/max(norm(z),eps(Float64)),reference,a,b))
    delta = map(-,a,b)
    weight = _annular_measure(cell)
    raw = _annular_observables(cell,delta.G,delta.L,delta.P,(0.,0.),cell.energy)
    errors = _resonance_norm(_resonance_scale(raw,weight))
    # У второй кинетики собственный профиль и ток. Момент на швах здесь
    # не вычисляется, поэтому сравниваются только внутренние грани.
    h = weight*cell.scale
    profile = h*norm(real.(diag(delta.P)),1)/cell.p.target_dimless
    current = 2h*cell.p.current_scale*norm(cell.links.*imag.(diag(delta.P,1)),Inf)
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
    linked_annular_moment(ctx, X, k, j; κ, at_energy=nothing,
        orders=(8,12,16,24), max_dimension=256)

Проверяет среднее и первый момент G, L, P в физических координатах
центрального периода при постоянных источниках на кольце. Как в
[`linked_annular_contacts`](@ref), `k,j` задают кольцо и ячейку энергии.
При `t=κ²` на `[lo,hi]` мера среднего равна `dt/(hi-lo)`, координата
`s=(2t-lo-hi)/(hi-lo)`. Поле `mean` содержит ⟨X⟩, `moment` содержит
⟨sX⟩. Для аффинной вершины A+sB среднее её произведения с X равно
A⟨X⟩+B⟨sX⟩. Площадь кольца, спин и вес энергии в матрицы не включены.

Сравниваются целое кольцо и две его половины, обе кинетики и
положительные веса (1±s)/2. Момент тока на межпериодных швах этим
способом не определяется. При отказе `accepted=false`, обе матрицы
результата отсутствуют. Диагностика не меняет вход и не оценивает
ошибку модели с постоянной Σ или кривизну реальной вершины.
"""
function linked_annular_moment(ctx,X,k,j;κ,at_energy=nothing,
        orders=(8,12,16,24),max_dimension=256)
    cell = _annular_cell(ctx,X,k,j,κ,:k2;at_energy)
    (;lo,hi) = cell
    mid = lo+(hi-lo)/2
    lo<mid<hi || throw(ArgumentError("неразрешимое разбиение кольца"))
    pieces = (cell,(;cell...,hi=mid),(;cell...,lo=mid))
    meta = (;k,j,lo,hi,cell.energy,physical_validation=:pending)
    report = NamedTuple[]
    results = NamedTuple[]
    function refused(reason,error=nothing)
        return (;meta...,accepted=false,reason,report,error,mean=nothing,moment=nothing)
    end
    for part in pieces
        val = _annular_contacts(part;orders,max_dimension)
        push!(report,(;part.lo,part.hi,val.accepted,val.reason,val.order,val.method,
            val.fallback,val.closure))
        val.accepted || return refused(:integration,val.error)
        r = _annular_moment(part,val.matrices)
        all(v->all(isfinite,v),r.moment) || return refused(:nonfinite)
        push!(results,r)
    end
    whole,left,right = results
    joined = _annular_join_moments(left,right)
    mean = _annular_moment_error(cell,whole.mean,whole.mean,joined.mean)
    moment = _annular_moment_error(cell,whole.mean,whole.moment,joined.moment)
    max(mean.ratio,moment.ratio)<=1 || return refused(:split,(;mean,moment))
    checks = map(_annular_moment_check,results)
    error = (;mean,moment,checks)
    for pair in checks, test in pair
        max(test.skew,test.closure)<=1.e-8 || return refused(:identity,error)
        test.psd>=-1.e-10 || return refused(:positivity,error)
    end
    return (;meta...,accepted=true,reason=:tolerance,report,error,whole.mean,whole.moment)
end
