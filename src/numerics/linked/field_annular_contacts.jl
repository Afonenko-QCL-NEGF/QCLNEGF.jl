# Связь между соседними периодами БДД имеет ранг один. В выходную
# строку G входит столбец сопряжённой резольвенты от узла контакта.
# Вначале строим комплексно-сопряжённый базис, используя тот же ход
# исключения, что и при поиске полюсов. Порядок ячеек в обеих цепях прямой.
function _annular_contact_basis(cell,side,order)
    (;blocks,hop,d,lo,hi) = cell
    m,b = length(d),length(blocks)÷2
    periods = side==1 ? (1:b) : (b+2:2b+1)
    port = side==1 ? b*m : 1
    z = lo+(hi-lo)*(.5-.125im)
    action! = _annular_inverse(transpose.(blocks[periods]),d,hop,z)
    V = zeros(ComplexF64,m*b,order)
    V[port,1] = 1.
    tmp = zeros(ComplexF64,order)
    for j in 2:order
        y = view(V,:,j)
        action!(y,view(V,:,j-1))
        scale = norm(y)
        basis = view(V,:,1:j-1)
        w = view(tmp,1:j-1)
        for rep in 1:2
            mul!(w,basis',y)
            mul!(y,basis,w,-1.,1.)
        end
        β = norm(y)
        # Малый вектор сам по себе не доказывает инвариантность подпространства.
        β>128eps(Float64)*scale || return nothing
        y ./= β
    end
    # В метрике D столбцы W ортонормированы, первый точно сохраняет
    # значение на физической границе, у остальных оно равно нулю.
    W = conj!(V)
    W ./= repeat(sqrt.(d),b)
    return (;W,periods,amplitude=real(W[port,1]))
end

# Одна конгруэнция применяется к M, N и P. В частности, первая граница
# левого плеча и последняя правого сохраняют исходные концевые условия.
function _annular_contact_projection(cell,basis)
    (;W,periods,amplitude) = basis
    (;frame,blocks,rates,d,hop) = cell
    m,k = length(d),size(W,2)
    M = zeros(ComplexF64,k,k)
    sources = ntuple(_->zeros(ComplexF64,k,k),length(first(rates)))
    tmp = similar(W,m,k)
    Z = similar(W,size(frame,2),k)
    prod = similar(Z)
    for (l,i) in enumerate(periods)
        q = (l-1)*m
        B = view(W,q+1:q+m,:)
        mul!(tmp,blocks[i],B)
        mul!(M,B',tmp,1.,1.)
        if l>1
            for j in 1:k, a in 1:k
                M[a,j] -= hop*(conj(W[q,a])*W[q+1,j]+conj(W[q+1,a])*W[q,j])
            end
        end
        mul!(Z,frame',B)
        for (src,rate) in zip(sources,rates[i])
            mul!(prod,rate,Z)
            mul!(src,Z',prod,1.,1.)
        end
    end
    return (;M,sources,amplitude)
end

# Вложенные порядки берутся из первых k столбцов уже построенного базиса.
function _annular_contact_matrices(cell,sides,k)
    (;frame,blocks,rates,d,hop) = cell
    m,a = length(d),length(blocks)÷2+1
    n = m+2k
    mid = k+1:k+m
    M = zeros(ComplexF64,n,n)
    M[mid,mid] = blocks[a]
    sources = map(rates[a]) do rate
        A = zeros(ComplexF64,n,n)
        A[mid,mid] = (frame*rate)*frame'
        A
    end
    for (side,part) in enumerate(sides)
        ix = side==1 ? (1:k) : (k+m+1:n)
        j = side==1 ? first(mid) : last(mid)
        M[ix,ix] = view(part.M,1:k,1:k)
        M[j,first(ix)] = M[first(ix),j] = -hop*part.amplitude
        for (dst,src) in zip(sources,part.sources)
            dst[ix,ix] = view(src,1:k,1:k)
        end
    end
    rows = [1;mid;k+m+1]
    amplitudes = [sides[1].amplitude;ones(m);sides[2].amplitude]
    return (;M,sources,rows,amplitudes,d=[ones(k);d;ones(k)])
end

function _annular_contact_integral(cell,pencil;width=:rates)
    E = Matrix{Float64}(I,size(pencil.M))
    return _annular_contact_integral(cell,pencil,E,pencil.sources;width)
end

function _annular_contact_integral(cell,pencil,E,sources;width=:rates)
    (;M,d,rows,amplitudes) = pencil
    avg = _annular_resolvent(M,d,E,sources,rows,cell.lo,cell.hi;
        width,loss_rates=(sources[1],sources[2]))
    back(A) = amplitudes .* A .* transpose(amplitudes)
    return _annular_observe_average(cell,back(avg.G),map(back,avg.kinetics),avg)
end

# У слабосвязанного полюса w†(E N E†)w может потерять точность при
# сложении. Сохраняем E и исходные блочные N, P до действия на каждый
# собственный вектор. Центральный период не входит ни в одно из плеч.
function _annular_contact_frame(cell,bases,k)
    (;frame,rates) = cell
    m,r = size(frame)
    n = length(rates)
    E = zeros(ComplexF64,m+2k,n*r)
    columns(i) = (i-1)*r+1:i*r
    E[k+1:k+m,columns(n÷2+1)] = frame
    for (side,basis) in enumerate(bases)
        rows = side==1 ? (1:k) : (m+k+1:m+2k)
        for (j,i) in enumerate(basis.periods)
            B = view(basis.W,(j-1)*m+1:j*m,1:k)
            mul!(view(E,rows,columns(i)),B',frame)
        end
    end
    return E
end

function _annular_contact_trial(cell,pencil,bases,k,width,limit)
    try
        return _annular_contact_integral(cell,pencil;width),false
    catch ex
        ex isa ArgumentError && width===:rates &&
            length(cell.rates)*size(cell.frame,2)<=limit || rethrow()
    end
    E = _annular_contact_frame(cell,bases,k)
    sources = _annular_period_sources(cell)
    # Прежняя и отложенная конгруэнции должны описывать одну задачу.
    for (rate,src) in zip(sources,pencil.sources)
        norm((E*rate)*E'-src)<=1.e-11*max(norm(src),norm(rate),floatmin(Float64)) ||
            throw(ArgumentError("не совпали источники контактной проекции"))
    end
    return _annular_contact_integral(cell,pencil,E,sources;width),true
end

# Независимый контроль между узлами. В полном операторе используется
# исключение от стенок, в уменьшенном — прямое решение без разложения по полюсам.
function _annular_contact_check(cell,pencil,t,ref)
    (;M,d,sources,rows,amplitudes) = pencil
    rhs = zeros(ComplexF64,size(M,1),length(rows))
    for (j,i) in enumerate(rows)
        rhs[i,j] = amplitudes[j]
    end
    H = ((M-t*Diagonal(d))'\rhs)'
    G = H*rhs
    L,P = map(A->(H*A)*H',sources)
    seams = (cell.hop*imag(L[1,2]),cell.hop*imag(L[end-1,end]))
    inside(A) = view(A,2:size(A,1)-1,2:size(A,2)-1)
    energy = cell.axis===:k2 ? cell.energy : cell.top-t
    v = _annular_observables(cell,inside(G),inside(L),inside(P),seams,energy)
    return _resonance_norm(_resonance_scale(_resonance_sub(v,ref),_annular_measure(cell)))
end

const _CONTACT_LIMITS = (;number=1.e-10,profile=1.e-10,current=1.e-6,spectrum=1.e-6,power=5.e-5)

function _annular_contact_result(a,accepted,reason,order,error,method,fallback)
    return (;accepted,reason,method,order,error,fallback,
        loss=isnothing(a) ? nothing : a.loss,
        value=isnothing(a) ? nothing : a.value,
        matrices=isnothing(a) ? nothing : a.matrices,
        closure=isnothing(a) ? nothing : a.closure,
        conditioning=isnothing(a) ? nothing : a.conditioning,
        back=isnothing(a) ? nothing : a.back,physical_validation=:pending)
end

# Разногласие отдельной кинетики ещё можно проверить прямым
# интегрированием. Для этого нужны согласованные G и спектр, а также
# наблюдаемый дефект эрмитовости. Саму проекцию в таком случае не берём.
function _annular_contact_guard(cell,a,b,distances,rtol)
    maximum(distances)<=rtol && return true
    distances.G<=rtol && _annular_skew(cell,a)>rtol || return false
    x,y = a.matrices,b.matrices
    return _annular_distance(x.L+x.P,y.L+y.P)<=rtol
end

function _annular_contacts(cell;orders=(8,12,16,24),atol=_CONTACT_LIMITS,
        matrix_rtol=1.e-8,max_dimension=256,width=:rates)
    width in (:rates,:eigen) || throw(ArgumentError("неизвестный способ расчёта ширины"))
    m = length(cell.d)
    full = m*length(cell.blocks)
    max_dimension isa Int && max_dimension>0 && 0<matrix_rtol<1 &&
        (orders isa Tuple || orders isa AbstractVector) && length(orders)>=2 &&
        all(k->k isa Int && 0<k<=typemax(Int)÷2,orders) &&
        issorted(orders) && allunique(orders) ||
        throw(ArgumentError("неверная размерность или допуск проекции"))
    limits = _resonance_limit(map(zero,_CONTACT_LIMITS),atol,0.)
    function checked(a,k,err,method,fallback)
        skew = _annular_skew(cell,a)
        if skew<=matrix_rtol
            status = method===:full ? :full : :tolerance
            return _annular_contact_result(a,true,status,k,err,method,fallback)
        end
        q = _annular_positive(cell,a,limits,matrix_rtol)
        if isnothing(q)
            return _annular_contact_result(a,false,:kinetic_skew,k,(;skew,prior=err),method,fallback)
        end
        report = (;q.error...,original_skew=skew,prior=err)
        return _annular_contact_result(q.a,true,:tolerance,q.n,report,:positive,:kinetic_skew)
    end
    function direct(reason,k=0,err=nothing,prev=nothing)
        if full>max_dimension
            return _annular_contact_result(prev,false,reason,k,err,:contacts,:dimension)
        end
        a = _annular_full(cell;width)
        a.closure<=matrix_rtol ||
            return _annular_contact_result(a,false,:closure,k,err,:full,reason)
        return checked(a,k,err,:full,reason)
    end
    # Размер уже доступной полной задачи не увеличиваем проекцией.
    full<=m+2min(first(orders),full) && return direct(:small)
    steps = filter(k->k<=(min(max_dimension,full-1)-m)÷2,orders)
    length(steps)>=2 || return direct(:dimension)
    bases = map(i->_annular_contact_basis(cell,i,last(steps)),(1,2))
    any(isnothing,bases) && return direct(:breakdown)
    sides = map(b->_annular_contact_projection(cell,b),bases)
    t = cell.lo+.6317*(cell.hi-cell.lo)
    ref = _annular_sample(cell,t)
    previous = err = nothing
    rejected = Int[]
    period_sources = Int[]
    previous_period = false
    reason = :order
    for k in steps
        pencil = _annular_contact_matrices(cell,sides,k)
        a,period = try
            _annular_contact_trial(cell,pencil,bases,k,width,max_dimension)
        catch ex
            ex isa Union{ArgumentError,LinearAlgebra.SingularException} || rethrow()
            # Не сопоставляем разные стороны пропущенного порядка.
            # Оба новых последовательных порядка должны пройти заново.
            push!(rejected,k)
            reason = :decomposition
            previous = nothing
            err = (;rejected,period_sources)
            continue
        end
        period && push!(period_sources,k)
        if !isnothing(previous)
            diff = _resonance_norm(_resonance_sub(a.value,previous.value))
            matrices = map(_annular_distance,a.matrices,previous.matrices)
            sampled = _annular_contact_check(cell,pencil,t,ref)
            err = (;diff,matrices,sampled,rejected,period_sources)
            reason = :order
            if max(_resonance_score(diff,limits),_resonance_score(sampled,limits))<=1 &&
                    max(a.closure,previous.closure)<=matrix_rtol &&
                    _annular_contact_guard(cell,a,previous,matrices,matrix_rtol)
                fallback = period || previous_period ? :period_sources : nothing
                probe = checked(a,k,err,:contacts,fallback)
                probe.accepted && return probe
                reason,err = probe.reason,probe.error
            end
        end
        previous = a
        previous_period = period
    end
    return direct(reason,last(steps),err,previous)
end

"""
    linked_annular_contacts(ctx, X, k, j; κ, axis=:k2, at_energy=nothing,
        at_k2=nothing, orders=(8,12,16,24), atol, matrix_rtol=1e-8,
        max_dimension=256, width=:rates)

Локальный интеграл вещественной линии по площади кольца на входе БДД
или при `axis=:energy` по энергетической ячейке исходного радиуса.
Для среза внутри ячейки используйте `at_energy` или `at_k2`, как
в [`linked_annular_resolution`](@ref).
Центральный период целиком сохраняется. Оба плеча проецируются из узлов
их стыков. Для внутренних полюсов `width=:rates` проверяет согласие ширин по
двум наборам собственных векторов, `width=:eigen` использует мнимые
части собственных значений. При отказе разложения с `width=:rates`
повторяем тот же порядок с исходными инжекциями периодов, если число
их столбцов помещается в `max_dimension`. Если для принятой пары
контактных проекций потребовался такой возврат, то
`fallback=:period_sources`. В `error.period_sources` перечислены
порядки с успешным повторным разложением.
Сравниваются два соседних успешных порядка и прямая подстановка
между узлами. После отказа обеих форм сравнение
начинается заново. Исчерпав порядки, используем полную опору, если она помещается
в предел размерности матрицы `max_dimension`. Проверяйте `accepted`.

`value` имеет единицы и меру [`linked_annular_reference`](@ref). В
`matrices` возвращаются средние по выбранной оси `G,L,P` без веса ячейки,
включая по одному узлу за обеими границами центрального периода.
`error` содержит индикаторы изменения проекции до возврата на опору.
Совпадение двух порядков не гарантирует обнаружения скрытой линии.
При потере эрмитовости отдельной кинетики и согласованных G, L+P
и наблюдаемых обе кинетики интегрируются напрямую с положительными
весами на двух порядках. По каждому из источников заново проверяется
матричный допуск. При успехе
`method=:positive`, `order` означает число узлов старшего порядка
на участке. При отказе общей формулы используются участки вокруг
каждого полюса с контролем моментов на представимых узлах.
`error.method` различает `:rational` и `:panels`, `error.calls`
даёт полное число узлов принятого порядка.
При отказе `accepted=false`, `reason=:kinetic_skew`.
"""
function linked_annular_contacts(ctx,X,k,j;κ,axis=:k2,at_energy=nothing,at_k2=nothing,
        kwargs...)
    cell = _annular_cell(ctx,X,k,j,κ,axis;at_energy,at_k2)
    a = _annular_contacts(cell;kwargs...)
    lo,hi = _annular_bounds(cell)
    return (;a...,k,j,lo,hi,cell.energy)
end
