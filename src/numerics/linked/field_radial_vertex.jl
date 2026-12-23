# Прямой контроль отдельной энергии. Сдвиги и вычитание внешних
# переходов линейны. Их можно применить до пространственной вершины.
"""
    linked_radial_lines(ctx, step, lo, k)

Матрицы одного входного радиуса из наблюдателя свободного шага БДД.
Верхняя линия с запасом восстанавливается на том же входе и сверяется
с матрицами шага в рабочей полосе.
Возвращает срезы G, Y, L, P, дисперсии A и H в раме задачи и невязку
скачка. Срезы G, L, P ссылаются на массивы вызывающего кода.
"""
function linked_radial_lines(ctx,step,lo,k)
    k isa Int && 1<=k<=size(lo.green,4) || throw(ArgumentError("неверный входной узел"))
    slice(a) = view(a,:,:,:,k:k)
    part = (;ctx...,G=slice(ctx.G),Y=slice(ctx.Y),a=slice(ctx.a),b=slice(ctx.b))
    low = (;green=slice(lo.green),kinetics=map(a->(;green=slice(a.green)),lo.kinetics))
    (;chain,basis,w,workers) = ctx
    used = step.used
    single = (;chain...,diagonal=chain.diagonal[:,k:k])
    high = _field_chain(single,basis,w.upper,slice(used.h),used.U,w.step,w.stride,workers;
        projected_only=true)
    for (x,y) in ((high.green,step.data.Y),(low.green,step.data.G),
            (low.kinetics[1].green,step.data.L),(low.kinetics[2].green,step.data.P))
        actual,original = view(x,:,:,w.centre,1),view(y,:,:,:,k)
        isapprox(actual,original;rtol=1.e-11) || throw(ArgumentError("матрицы не совпали с шагом БДД"))
    end
    a = _field_analytic(part,low,high)
    row(x) = selectdim(x,4,1)
    return (;G=row(low.green),Y=row(high.green),L=row(low.kinetics[1].green),
        P=row(low.kinetics[2].green),A=row(a.real_axis),H=row(a.upper),a.jump_error)
end

"""
    linked_radial_weights(ctx, lines, j)

Матричные аргументы пяти каналов на выходной энергии j, без множителя
площади. Оси каждого из r,n,p,h — две моды и группа сдвига от LA₀ до LO.
Для примесей, сплава и интерфейсов берётся первая группа. При ненулевом
поле исключает непарные переходы у границ вместе с их дисперсией.
"""
@views function linked_radial_weights(ctx,lines,j)
    (;w,scatter,disp,chain) = ctx
    (;shifts,t) = scatter
    (;G,Y,L,P,A,H) = lines
    n,m,r = length(w.centre),length(w.lower),size(chain.frame,2)
    j isa Int && 1<=j<=n || throw(ArgumentError("энергия вне рабочего окна"))
    all(x->size(x)==(r,r,m),(G,Y,L,P,A,H)) && m==disp.n==n+2maximum(shifts) &&
        w.centre==(maximum(shifts)+1:m-maximum(shifts)) && length(shifts)==length(t) ||
        throw(DimensionMismatch("матрицы радиального входа и сдвиги"))
    depth = min(maximum(shifts),(chain.periods÷2)*abs(w.stride))
    # K уже делится на размер дополненной FFT. Берём обе строки
    # причинного оператора для одиночного скачка без верхнего входа.
    kernel = N.FFTW.bfft(disp.K[:,3,:],1)
    a,b,c,d = ntuple(_->zeros(ComplexF64,r,r,length(shifts)),4)
    e = w.centre[j]
    for g in eachindex(shifts), s in (-1,1)
        shift = s*shifts[g]
        u = e+shift
        z = s*t[g]
        f,h = .5*(1+z),.5*(1-z)
        a[:,:,g] .+= .5 .* G[:,:,u] .+ z .* A[:,:,u]
        d[:,:,g] .+= .5 .* Y[:,:,u] .+ z .* H[:,:,u]
        if 1<=j+shift<=n || !(1-depth<=j+shift<=n+depth)
            b[:,:,g] .+= f .* L[:,:,u]
            c[:,:,g] .+= h .* P[:,:,u]
        end
        # Внешний вход при выходе q снимается и с остальных энергий
        # посредством интеграла Коши от удалённой ширины.
        edge = s<0 ? ((1-shift-depth):(-shift)) : ((n+1-shift):(n+depth-shift))
        for q in intersect(edge,1:n)
            v = w.centre[q]+shift
            l = mod1(j-q+1,disp.count)
            for y in 1:r, x in 1:r
                width = f*L[x,y,v]+h*P[x,y,v]
                a[x,y,g] -= kernel[l,1]*width
                d[x,y,g] -= kernel[l,2]*width
            end
        end
    end
    for g in eachindex(shifts)
        R = a[:,:,g]
        R .= (R+R')/2
    end
    result = (;r=a,n=b,p=c,h=d)
    all(x->all(isfinite,x),result) || throw(ArgumentError("нечисловой матричный вес"))
    return (;result...,j,energy=real(w.lower[e]))
end

_radial_matrices(W) = (;W.r,W.n,W.p,W.h)

"""
    linked_radial_vertex(op, W, ki, ko; subtract=nothing)

Действие вершины от входа ki к выходу ko на матричный вес
[`linked_radial_weights`](@ref) или его интеграл. При заданном индексе
`subtract` использует разность вершин V(ki,ko)−V(subtract,ko).
Возвращает отдельные r,n,p,h пяти каналов без умножения на площадь.
Для обратного перехода поменяйте индексы и передайте вес другого входа.
"""
@views function linked_radial_vertex(op,W,ki,ko;subtract=nothing)
    (;frame,probes,shifts,covariance,interfaces,alloy) = op
    nz,r = size(frame)
    ng,nk = length(shifts),length(op.wk)
    valid(k) = k isa Int && 1<=k<=nk
    valid(ki) && valid(ko) && (isnothing(subtract) || valid(subtract)) ||
        throw(ArgumentError("узел вне оператора рассеяния"))
    matrices = _radial_matrices(W)
    ng>=2 && size(covariance)==(nz,nz,ng+1,nk*(nk+1)÷2) &&
        all(x->size(x)==(r,r,ng),matrices) ||
        throw(DimensionMismatch("оси групп и мод вершины"))
    pair = _la_pair(ki,ko)
    direct = isnothing(subtract)
    weights = covariance[:,:,:,pair]
    C = direct ? weights : weights .- covariance[:,:,:,_la_pair(subtract,ko)]
    local_ifr = get(op,:interface_covariance,nothing)
    V = interfaces[ki,ko] - (direct ? 0. : interfaces[subtract,ko])
    function apply(x)
        lift(g) = frame*x[:,:,g]*frame'
        B = lift(1)
        la = C[:,:,1].*B
        for g in 2:ng-1
            la .+= C[:,:,g].*lift(g)
        end
        reduce(M) = frame'*M*frame
        LO = reduce(C[:,:,ng].*lift(ng))
        impurity = reduce(C[:,:,ng+1].*B)
        IFR = if iszero(V)
            zero(LO)
        elseif !isnothing(local_ifr)
            V.*reduce(local_ifr.*B)
        elseif isempty(probes)
            zero(LO)
        else
            V.*(probes'*Diagonal(diag(probes*x[:,:,1]*probes'))*probes)
        end
        mixed = direct ? reduce(Diagonal(alloy.*diag(B))) : zero(LO)
        return (;LO,acoustic=reduce(la),impurity,IFR,alloy=mixed)
    end
    parts = map(apply,matrices)
    all(a->all(b->all(isfinite,b),a),parts) || throw(ArgumentError("нечисловая вершина"))
    return NamedTuple{COLLISION_CHANNELS}(map(c->map(x->x[c],parts),COLLISION_CHANNELS))
end

"""
    linked_radial_product(op, W, nodes, measure, ko; anchor, reference=nothing)

Сравнить прямую сумму произведений с суммой опорного члена и остатка
разностной вершины. Входы `nodes` перечисляют индексы радиусов в op,
`measure` — положительные веса dt/(4π) на один спин, `W` — матрицы
[`linked_radial_weights`](@ref) для одной энергии в том же порядке.
`anchor` задаёт индекс опорной вершины, который может отсутствовать
среди входов. Возвращает также интеграл матриц до применения вершины.
Равенство двух сумм проверяет алгебру, точность меры проверяют отдельно.

Передайте в `reference` результат [`linked_annular_reference`](@ref)
с `matrices=true` на том же входе и энергии. Тогда `corrected` заменяет
матричный интеграл нулевого сдвига на нижней линии на опорный, сохраняя
разностный остаток и все остальные группы. Это односторонняя диагностика
при фиксированном выходе. Не используйте её как самосогласованную Σ.
"""
function linked_radial_product(op,W,nodes,measure,ko;anchor,reference=nothing)
    nodes isa AbstractVector{Int} && !isempty(nodes) && allunique(nodes) &&
        measure isa AbstractVector{<:Real} && all(x->isfinite(x) && x>0,measure) ||
        throw(ArgumentError("неверные входы или площади радиальной квадратуры"))
    axes(nodes)==axes(W)==axes(measure) || throw(DimensionMismatch("узлы и площади"))
    anchor isa Int || throw(ArgumentError("нужен индекс опорной вершины"))
    (;j,energy) = first(W)
    all(x->x.j==j && x.energy==energy,W) ||
        throw(ArgumentError("разные выходные энергии в квадратуре"))
    function sum_vertex(base)
        function term(i)
            vertex = linked_radial_vertex(op,W[i],nodes[i],ko;subtract=base)
            return map(c->_resonance_scale(c,measure[i]),vertex)
        end
        return mapreduce(term,(a,b)->map(_resonance_add,a,b),eachindex(nodes))
    end
    direct = sum_vertex(nothing)
    weighted(i) = _resonance_scale(_radial_matrices(W[i]),measure[i])
    integral = mapreduce(weighted,_resonance_add,eachindex(nodes))
    leading = linked_radial_vertex(op,integral,anchor,ko)
    remainder = sum_vertex(anchor)
    result = (;integral,direct,leading,remainder,physical_validation=:pending)
    isnothing(reference) && return result
    (;lo,hi,closure) = reference
    hasproperty(reference,:integral) && iszero(first(op.shifts)) &&
        reference.j==j && reference.energy==energy &&
        isapprox(sum(measure),(hi-lo)/(4π);rtol=1.e-12) && closure<=1.e-9 ||
        throw(ArgumentError("не согласована опора интеграла кольца"))
    (;G,L,P) = reference.integral
    size(G)==size(L)==size(P)==size(integral.n)[1:2] ||
        throw(DimensionMismatch("рама опорного интеграла"))
    norm(im*(G-G')-L-P)<=1.e-9*max(1.,norm(L+P)) ||
        throw(ArgumentError("не замкнулись матричные интегралы кольца"))
    exact = map(copy,integral)
    exact.r[:,:,1] .= (G+G')/2
    exact.n[:,:,1] .= L
    exact.p[:,:,1] .= P
    base = linked_radial_vertex(op,exact,anchor,ko)
    corrected = map(_resonance_add,base,remainder)
    return (;result...,corrected)
end
