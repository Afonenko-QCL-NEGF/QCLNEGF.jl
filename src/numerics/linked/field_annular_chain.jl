# Один вход БДД. Исходные r,n,p постоянны внутри каждой ячейки.
# Индекс по энергии отсчитывается от первой физической ячейки без запаса.
function _annular_cell(ctx,X,k,j,κ,axis;padded=false,rule=nothing,
        at_energy=nothing,at_k2=nothing)
    (;chain,w,p) = ctx
    (;periods,diagonal,links,x,frame,left,right,hop) = chain
    axis in (:energy,:k2) || throw(ArgumentError("неизвестная ось"))
    nz,r = size(frame)
    n,nk = length(w.centre),length(p.wk)
    size(X.r)==size(X.n)==size(X.p)==(r,r,n,nk) &&
        size(diagonal)==(nz,nk) && length(X.U)==length(x)==nz &&
        length(links)==nz-1 && nz>=2 && isodd(periods) && periods>=3 ||
        throw(DimensionMismatch("матрицы на входе проверки кольца"))
    index = padded ? first(w.centre)+j-1 : w.centre[j]
    1<=k<=nk && 1<=index<=length(w.lower) || throw(BoundsError(X.r,(:,:,j,k)))
    grid = isnothing(rule) ? _field_annular_rule(chain,κ,p.wk,0) : rule
    slope = (diagonal[:,end]-diagonal[:,1])./last(κ)^2
    energy = real(w.lower[index])
    voltage = w.voltage
    w.step>0 && isfinite(energy) && voltage==w.stride*w.step &&
        all(>(0),(p.target_dimless,p.current_scale,p.energy_scale_eV,p.spin_degeneracy)) ||
        throw(ArgumentError("неверные сдвиг или масштабы"))
    # Для E используем неотрицательный параметр t = E_max - E,
    # тогда у обеих осей один и тот же знак при D в M - tD.
    radial = axis===:k2
    lo,hi = radial ? (grid.faces[k]^2,grid.faces[k+1]^2) : (0.,w.step)
    d = radial ? slope : ones(nz)
    base = radial ? diagonal[:,1] : diagonal[:,k]
    if !isnothing(at_energy)
        radial || throw(ArgumentError("при интегрировании по энергии задайте at_k2"))
        energy = _annular_slice(at_energy,energy-.5w.step,energy+.5w.step)
    end
    if !isnothing(at_k2)
        radial && throw(ArgumentError("при интегрировании по кольцу задайте at_energy"))
        t = _annular_slice(at_k2,grid.faces[k]^2,grid.faces[k+1]^2)
        # Сдвиг общий для всех периодов. Источник и вес относятся к
        # исходному кольцу даже на его границе с соседним кольцом.
        t==κ[k]^2 || (base = diagonal[:,1] .+ slope.*t)
    end
    top = radial ? energy : energy+.5w.step
    H = SymTridiagonal(base+X.U+voltage*(.5 .- x),links)
    blocks = Matrix{ComplexF64}[]
    rates = NTuple{2,Matrix{ComplexF64}}[]
    for l in -(periods÷2):periods÷2
        e = j+l*w.stride
        A = Matrix{ComplexF64}((top+l*voltage)*I-H)
        if 1<=e<=n
            N,P = X.n[:,:,e,k],X.p[:,:,e,k]
            A .-= frame*(X.r[:,:,e,k]-.5im*(N+P))*frame'
        else
            N,P = zeros(ComplexF64,r,r),zeros(ComplexF64,r,r)
        end
        push!(blocks,A)
        push!(rates,(N,P))
    end
    blocks[1][1,1] -= left
    blocks[end][end,end] -= right
    # В интеграле по t = κ² уже есть dt/2. Для энергии вес кольца
    # уже включает 1/(2π). Спектральная матрица нормирована на одно кольцо.
    density = radial ? w.step/(2π) : p.wk[k]
    scale = p.spin_degeneracy*density/(2π)
    mass = density/(2π*p.wk[k])
    return (;blocks,rates,frame,hop,d,lo,hi,axis,top,energy,voltage,links,p,scale,mass)
end

function _annular_slice(x,lo,hi)
    x isa Real && !(x isa Bool) && isfinite(x) && lo<=x<=hi ||
        throw(ArgumentError("координата среза вне исходной ячейки"))
    return Float64(x)
end

# Прямая подстановка в полные блоки БДД, без диагонализации и вычетов.
# Из внешнего периода нужна только выходная строка обратной матрицы.
function _annular_block!(A,block,t,d)
    copyto!(A,block)
    for i in eachindex(d)
        A[i,i] -= t*d[i]
    end
    return A
end

function _annular_side(cell,t,side,A)
    (;blocks,rates,d,frame,hop) = cell
    n,m = length(blocks),length(d)
    entry,exit = side==1 ? (1,m) : (m,1)
    rows = side==1 ? (1:n÷2) : (n:-1:n÷2+2)
    tail = zero(ComplexF64)
    feeds = map(_->0.,first(rates))
    port = zero(ComplexF64)
    injection = feeds
    rhs = zeros(ComplexF64,m)
    rhs[exit] = 1.
    for i in rows
        _annular_block!(A,blocks[i],t,d)
        A[entry,entry] -= tail
        y = transpose(lu!(A))\rhs
        v = frame'*conj.(y)
        injection = ntuple(length(feeds)) do c
            real(dot(v,rates[i][c],v))+abs2(y[entry])*feeds[c]
        end
        port = y[exit]
        feeds = map(q->hop^2*q,injection)
        tail = hop^2*port
    end
    # До умножения на hop² нужны сами внешние контактные строки.
    # Восстанавливать их делением нельзя при разомкнутой связи.
    return (;tail,feeds,port,injection)
end

function _annular_sample(cell,t;check=false)
    (;blocks,rates,d,frame) = cell
    i = length(blocks)÷2+1
    A = similar(blocks[i])
    a,b = _annular_side(cell,t,1,A),_annular_side(cell,t,2,A)
    _annular_block!(A,blocks[i],t,d)
    A[1,1] -= a.tail
    A[end,end] -= b.tail
    G = inv(A)
    W = G*frame
    edges = G[:,[1,end]]
    L,P = ntuple(2) do c
        Y = Diagonal([a.feeds[c],b.feeds[c]])
        (W*rates[i][c])*W'+(edges*Y)*edges'
    end
    flow(side,j) = imag(conj(side.tail)*real(L[j,j])+side.feeds[1]*G[j,j])
    seams = (-flow(a,1),flow(b,length(d)))
    energy = cell.axis===:k2 ? cell.energy : cell.top-t
    if hasproperty(cell,:total)
        # Спектр одной инжекции равен L_c+P_c. Для мощности в вершине
        # остаются обе полные скорости, чтобы сумма давала тот же баланс.
        value = _annular_observables(cell.total,-.5im*(L+P),L,P,seams,energy)
        check || return value
        error = _annular_sample(cell.total,t;check=true).numerical_error
        return _ResonanceSample(value,error)
    end
    value = _annular_observables(cell,G,L,P,seams,energy)
    check || return value
    # Для точной подстановки D=0. Величина D измеряет расхождение
    # двух оценок L и P по отдельности. Она не корректирует ни одну из них.
    D = im*(G-G')-L-P
    boundary(side,j) = abs(imag(side.tail)*real(D[j,j])) +
        abs((side.feeds[1]+side.feeds[2]+2imag(side.tail))*imag(G[j,j]))
    seam_error = (-boundary(a,1),boundary(b,length(d)))
    change = _annular_observables(cell,-.5im*D,D,D,seam_error,energy)
    return _ResonanceSample(value,_resonance_norm(change))
end

function _annular_observables(cell,G,L,P,seams,energy)
    (;p,frame,scale,rates,voltage,links,mass) = cell
    profile = (scale/p.target_dimless)*real.(diag(L))
    flow = [seams[1];links.*imag.(diag(L,1));seams[2]]
    current = (2scale*p.current_scale)*flow
    spectrum = (im*mass)*(frame'*(G-G')*frame)
    n,h = rates[length(rates)÷2+1]
    collision = real(dot(n,frame'*P*frame)-dot(h,frame'*L*frame))
    power = scale*p.current_scale*p.energy_scale_eV*(energy-voltage/2)*collision
    return (;number=sum(profile),profile,current,spectrum,power)
end

"""
    linked_annular_resolution(ctx, X, k, j; κ, axis=:k2, at_energy=nothing,
        at_k2=nothing, depth=24, radius=2.5, pole_tolerance=1e-8, method=:auto, kwargs...)

Проверка одной ячейки вещественной оси БДД при фиксированных `U,r,n,p`.
`k,j` — индексы с единицы в матрицах источников, `κ` — исходные
безразмерные радиусы. При `axis=:k2` энергия фиксирована в центре,
при `axis=:energy` фиксирован радиус исходного узла. Срез внутри этой
же ячейки можно задать безразмерной энергией `at_energy` в первом
случае или квадратом безразмерного радиуса `at_k2` во втором. Возвращает
вклад в число и профиль в долях N₀, ток на всех гранях в А/см²,
спектральную матрицу кольца и мощность в Вт/см² за период.
`kwargs` передаются в [`linked_resonance_integral`](@ref).
"""
function linked_annular_resolution(ctx,X,k,j;κ,axis=:k2,at_energy=nothing,at_k2=nothing,
        depth=24,radius=2.5,pole_tolerance=1.e-8,method=:auto,kwargs...)
    cell = _annular_cell(ctx,X,k,j,κ,axis;at_energy,at_k2)
    return _annular_integrate(ctx,cell,k,j;depth,radius,pole_tolerance,method,kwargs...)
end

function _annular_integrate(ctx,cell,k,j;depth=24,radius=2.5,
        pole_tolerance=1.e-8,method=:auto,kwargs...)
    (;blocks,d,hop,lo,hi,top,axis) = cell
    if method===:auto
        probe = _annular_poles(blocks,d,hop,lo,hi;depth,radius,tol=pole_tolerance)
        poles,unresolved = probe.poles,probe.unresolved
        # Отклонённые кандидаты не входят в знаменатель формулы.
        # Их координаты служат дополнительными границами прямой проверки.
        hints = [real(v.p) for v in probe.rejected if lo<real(v.p)<hi]
    else
        probe = nothing
        poles,unresolved,hints = ComplexF64[],0,Float64[]
    end
    if axis===:energy
        z = top .- poles
        result = linked_resonance_integral(E->_annular_sample(cell,top-E;check=true),top-hi,top;
            axis,method,poles=z,hints=top .- hints,unresolved,kwargs...)
    else
        result = linked_resonance_integral(t->_annular_sample(cell,t;check=true),lo,hi;
            axis,method,poles,hints,unresolved,kwargs...)
    end
    index = hasproperty(ctx,:rule) ? ctx.rule.first+j-1 : nothing
    return (;result...,k,j,index,cell.energy,probe,physical_validation=:pending)
end

"""
    linked_annular_reference(ctx, X, k, j; κ, axis=:k2, at_energy=nothing,
        at_k2=nothing, max_dimension=2048, width=:rates)

Независимый интеграл по одной оси на полной матрице конечной
цепи. Требует устойчивого разложения и памяти порядка квадрата числа
ячеек всей цепи. Сохраняет полюсы, обусловленность, невязку разложения
и замыкание спектральной меры. Внутренние ширины проверяются по
обеим кинетикам. `width=:eigen` воспроизводит исходную диагонализацию.
По умолчанию интегрирует по площади кольца при заданной энергии.
При `axis=:energy` интегрирует по энергии при заданном радиусе.
Координата среза `at_energy` или `at_k2` задаётся так же, как в
[`linked_annular_resolution`](@ref). Сохраняется полный вес второй оси.
Границы `lo,hi` и полюсы возвращаются в координатах выбранной оси.
"""
function linked_annular_reference(ctx,X,k,j;κ,axis=:k2,at_energy=nothing,at_k2=nothing,
        max_dimension=2048,width=:rates)
    n,m = ctx.chain.periods,size(ctx.chain.frame,1)
    max_dimension isa Int && 0<n*m<=max_dimension ||
        throw(ArgumentError("превышен бюджет размерности матричной опоры"))
    cell = _annular_cell(ctx,X,k,j,κ,axis;at_energy,at_k2)
    a = _annular_full(cell;width)
    poles = axis===:k2 ? a.poles : cell.top .- a.poles
    lo,hi = _annular_bounds(cell)
    return (;a.value,poles,a.back,a.conditioning,a.closure,a.loss,k,j,lo,hi,cell.energy)
end

_annular_bounds(c) = c.axis===:k2 ? (c.lo,c.hi) : (c.top-c.hi,c.top-c.lo)
_annular_measure(c) = c.axis===:k2 ? (c.hi-c.lo)/2 : c.hi-c.lo

function _annular_period_sources(cell)
    (;frame,rates) = cell
    n,r = length(rates),size(frame,2)
    sources = map(_->zeros(ComplexF64,n*r,n*r),first(rates))
    for i in 1:n
        cols = (i-1)*r+1:i*r
        for (A,R) in zip(sources,rates[i])
            A[cols,cols] = R
        end
    end
    return sources
end

function _annular_full_pencil(cell)
    (;frame,blocks,hop,d) = cell
    n,m = length(blocks),length(d)
    M = zeros(ComplexF64,n*m,n*m)
    sources = _annular_period_sources(cell)
    for i in 1:n
        offset = (i-1)*m
        rows = offset+1:offset+m
        M[rows,rows] = blocks[i]
        if i>1
            M[offset,offset+1] = M[offset+1,offset] = -hop
        end
    end
    E = kron(Matrix{Float64}(I,n,n),frame)
    start = (n÷2)*m
    return (;M,d=repeat(d,n),E,sources,rows=start:start+m+1)
end

function _annular_full(cell;width=:rates)
    (;M,d,E,sources,rows) = _annular_full_pencil(cell)
    avg = _annular_resolvent(M,d,E,sources,rows,cell.lo,cell.hi;
        width,loss_rates=(sources[1],sources[2]))
    return _annular_observe_average(cell,avg.G,avg.kinetics,avg)
end

_annular_blocks(G,L,P) = (;G,L,P)
_annular_blocks(G,L,P,L2,P2) = (;G,L,P,L2,P2)

# При t = E₊ - E и (M - tI)G = I первый момент T = G X G† равен
# ⟨(E - V/2)T⟩ = ((E₊ - V/2)I - M)⟨T⟩ + X⟨G†⟩.
# В строках центрального периода M за пределами блока нужны только два
# элемента -hop. Инжекция X локальна по периодам и постоянна в ячейке.
function _annular_energy_power(cell,G,L,P)
    (;blocks,rates,frame,hop,top,voltage,scale,p) = cell
    mid = length(blocks)÷2+1
    n,h = rates[mid]
    B = (top-voltage/2)*I-blocks[mid]
    rows = 2:size(G,1)-1
    D = frame'*view(G,rows,rows)*frame
    function moment(T,X)
        Y = B*view(T,rows,rows)
        @views Y[1,:] .+= hop.*T[1,rows]
        @views Y[end,:] .+= hop.*T[end,rows]
        return frame'*(Y*frame+frame*(X*D'))
    end
    value = real(dot(n,moment(P,h))-dot(h,moment(L,n)))
    return scale*p.current_scale*p.energy_scale_eV*value
end

# Физические строки в порядке «левый сосед, центр целиком, правый сосед».
# Среднее матриц не содержит вес площади, вклад в наблюдаемые содержит.
function _annular_observe_average(cell,G,kinetics,avg)
    (;hop,energy) = cell
    L,H = kinetics
    seams = (hop*imag(L[1,2]),hop*imag(L[end-1,end]))
    inside(A) = view(A,2:size(A,1)-1,2:size(A,2)-1)
    v = _annular_observables(cell,inside(G),inside(L),inside(H),seams,energy)
    if cell.axis===:energy
        v = (;v...,power=_annular_energy_power(cell,G,L,H))
    end
    spectrum = im*(G-G')
    closure = norm(spectrum-L-H)/max(1.,norm(spectrum))
    return (;value=_resonance_scale(v,_annular_measure(cell)),avg.poles,avg.back,
        avg.conditioning,avg.loss,closure,matrices=_annular_blocks(G,kinetics...))
end
