# Скалярные веса Pₗ(s), s = (t-m)/h. Сдвиг аргумента и полуширина
# интервала нужны также при переносе локальных моментов двух половин.
function _annular_legendre(s,degree)
    B = ones(length(s),degree+1)
    degree==0 && return B
    B[:,2] = s
    @views for l in 2:degree
        B[:,l+1] .= ((2l-1).*s.*B[:,l] .- (l-1).*B[:,l-1])./l
    end
    return B
end

# gₗ(a) = ⟨Pₗ(s)/(a-t)⟩, Kₗ(a,b) = ⟨Pₗ(s)/((a-t)(b*-t))⟩.
# Для близких полюсов s/(a-t) = z/(a-t) - 1/h, z=(a-m)/h.
# В паре достаточно применить рекурсию к одному близкому полюсу.
# Так сохраняется узкая линия без деления на разность двух полюсов.
# Переданные функции visit массивы используются повторно.
function _annular_legendre_factors(visit,poles,lo,hi,degree)
    degree isa Int && 0<=degree<=16 || throw(ArgumentError("неверная степень"))
    g,K = _annular_factors(poles,lo,hi)
    visit(0,g,K)
    degree==0 && return
    h = (hi-lo)/2
    z = (poles .- lo)./h .- 1
    # Сумма расстояний до фокусов ρ+1/ρ. При ρ ≤ 4/3 рост
    # лишнего решения за 16 шагов ограничен множителем порядка 100.
    inner = abs.(z .- 1) .+ abs.(z .+ 1) .<= 25/12
    near,far = findall(inner),findall(!,inner)
    prev,now = zero(g),g
    lastrow,row = zeros(ComplexF64,length(near),length(g)),K[near,:]
    # Обе оставшиеся линии гладкие. У совпавших внешних полюсов
    # интегрируем произведение непосредственно. Нормировка равна dt/(2h).
    rule = gauss_rule(96)
    B = _annular_legendre(rule.nodes,degree)
    B .*= rule.weights./2
    points = lo .+ h.*(1 .+ rule.nodes)
    H = inv.(poles[far] .- transpose(points))
    for l in 1:degree
        next = similar(now)
        if !isempty(far)
            w = view(B,:,l+1)
            next[far] = H*w
            K[far,far] = (H .* transpose(w))*H'
        end
        for (i,p) in enumerate(near)
            a = z[p]
            v = a*now[p] - (l==1 ? inv(h) : 0.)
            next[p] = ((2l-1)*v - (l-1)*prev[p])/l
            for q in eachindex(now)
                u = a*row[i,q]-conj(now[q])/h
                K[p,q] = ((2l-1)*u - (l-1)*lastrow[i,q])/l
                lastrow[i,q] = K[p,q]
            end
            for q in far
                K[q,p] = conj(K[p,q])
            end
        end
        all(isfinite,next) && all(isfinite,K) ||
            throw(ArgumentError("нечисловой вес полинома"))
        visit(l,next,K)
        prev,now = now,next
        lastrow,row = row,lastrow
    end
    return nothing
end

# Взять матрицы той же проекции, которая прошла контроль среднего.
# При расчёте весов сохраняем обе кинетики до самого конца.
function _annular_weighted_pencil(cell,val)
    if val.method===:full
        p = _annular_full_pencil(cell)
        return (;p...,amplitudes=ones(length(p.rows)))
    end
    val.method===:contacts || throw(ArgumentError("нет разложения для заданной опоры"))
    k = val.order
    bases = map(i->_annular_contact_basis(cell,i,k),(1,2))
    any(isnothing,bases) && throw(ArgumentError("отказ повторного построения плеча"))
    sides = map(b->_annular_contact_projection(cell,b),bases)
    p = _annular_contact_matrices(cell,sides,k)
    if k in val.error.period_sources
        E = _annular_contact_frame(cell,bases,k)
        return (;p...,E,sources=_annular_period_sources(cell))
    end
    return (;p...,E=Matrix{Float64}(I,size(p.M)))
end

function _annular_weighted_modes(p,lo,hi,degree)
    (;M,d,E,sources,rows,amplitudes) = p
    (;poles,Y,T,Z) = _annular_decomposition(M,d,E,sources,rows,lo,hi)
    rates = map(A->(Z*A)*Z',sources)
    results = NamedTuple{(:G,:L,:P),NTuple{3,Matrix{ComplexF64}}}[]
    back(A) = amplitudes .* A .* transpose(amplitudes)
    _annular_legendre_factors(poles,lo,hi,degree) do _,g,K
        G = (Y .* transpose(g))*T
        a = map(A->back(Y*(K .* A)*Y'),rates)
        push!(results,_annular_blocks(back(G),a...))
    end
    return results
end

function _annular_weighted_positive(cell,val,degree)
    (;lo,hi) = cell
    (;poles,method) = val.error
    # Дополнительная степень требует дополнительных узлов. Проверка
    # целого интервала и половин остаётся общей для всех способов.
    rule = method===:rational ?
        _annular_gauss(poles,lo,hi,min(64,val.order+cld(degree,2))) :
        _annular_panel_rule(poles,lo,hi,32)
    rule.check<=1.e-8 || throw(ArgumentError("ошибка положительной меры"))
    s = 2 .* (rule.nodes .- lo) ./ (hi-lo) .- 1
    B = _annular_legendre(s,degree)
    out = [map(zero,val.matrices) for _ in 0:degree]
    for (i,(t,w)) in enumerate(zip(rule.nodes,rule.weights))
        sample = _annular_port_point(cell,t)
        for l in eachindex(out), (u,v) in zip(out[l],sample)
            u .+= (w*B[i,l]).*v
        end
    end
    return out
end

function _annular_weighted_blocks(cell,val,degree)
    val.accepted && cell.axis===:k2 || throw(ArgumentError("нет проверенного кольца"))
    val.method===:positive && return _annular_weighted_positive(cell,val,degree)
    p = _annular_weighted_pencil(cell,val)
    return _annular_weighted_modes(p,cell.lo,cell.hi,degree)
end

# Разложить Pₗ((s±1)/2) по Pⱼ(s) на двух половинах. На каждом
# подынтервале вес dT/(hi-lo) равен половине его собственной меры.
function _annular_join_polynomials(left,right)
    n = length(left)
    n==length(right) && n>=2 || throw(DimensionMismatch("несогласованные моменты"))
    rule = gauss_rule(n)
    s = rule.nodes
    B = _annular_legendre(s,n-1)
    W = B .* (rule.weights./4) .* transpose(1:2:2n-1)
    out = [map(zero,m) for m in left]
    for (side,parts) in ((-1,left),(1,right))
        C = _annular_legendre((s .+ side)./2,n-1)'*W
        for i in 1:n, j in 1:i, (dest,src) in zip(out[i],parts[j])
            dest .+= C[i,j].*src
        end
    end
    return out
end
