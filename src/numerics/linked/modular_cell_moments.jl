# На вещественной фазе t=2(E−Eᵢ)/ΔE=2φ. Мера dE/(2π) входит в
# аккумуляторы ровно один раз. L и P остаются раздельными до сравнения.
function _modular_cell_moment_shape(L,P)
    Base.require_one_based_indexing(L,P)
    size(L)==size(P) && ndims(L) in (3,4) && all(>(0),size(L)) &&
        (ndims(L)==3 || size(L,1)==size(L,2)) ||
        throw(DimensionMismatch("для моментов нужны L,P на осях (z,E,k) или (z,z,E,k)"))
    return size(L)
end

function _modular_cell_moment_arrays(first)
    (;L,P) = first
    _modular_cell_moment_shape(L,P)
    return (;real_L1=zero(L),real_L2=zero(L),real_P1=zero(P),real_P2=zero(P))
end

function _modular_cell_moment_axes(arrays,shape)
    for a in (arrays.real_L1,arrays.real_L2,arrays.real_P1,arrays.real_P2)
        Base.require_one_based_indexing(a)
        size(a)==shape || throw(DimensionMismatch("различаются оси моментов кинетики"))
    end
    return nothing
end

function _modular_cell_moment_add!(arrays,data,phase,weight,step)
    (;L,P) = data
    _modular_cell_moment_axes(arrays,_modular_cell_moment_shape(L,P))
    -.5<phase<.5 && 0<weight<Inf && 0<step<Inf ||
        throw(ArgumentError("неверная фаза, вес или шаг моментов ячейки"))
    t = 2phase
    a = weight*step/(2π)
    isfinite(a) || throw(ArgumentError("переполнение веса моментов ячейки"))
    a1,a2 = a*t,a*t^2
    arrays.real_L1 .+= a1 .* L
    arrays.real_L2 .+= a2 .* L
    arrays.real_P1 .+= a1 .* P
    arrays.real_P2 .+= a2 .* P
    return arrays
end

function _modular_cell_moment_contour(arc,shape,ne,nk)
    Base.require_one_based_indexing(arc.m1,arc.m2,arc.edge)
    size(arc.m1)==size(arc.m2)==shape && size(arc.edge)==(ne,nk) ||
        throw(DimensionMismatch("нужны полные матричные моменты и края каждой ячейки"))
    0<arc.edge_height<Inf && all(x->0<=x<Inf,arc.edge) ||
        throw(ArgumentError("неверный краевой отклик или высота дуги"))
    return nothing
end

# Нормы Фробениуса берём до суммирования по энергии. Даже для
# компактных L,P между дугами сравниваем полные физические матрицы.
function _modular_cell_moment_order!(buffer,L,P,high,low,scale)
    nz,_,ne,nk = size(high)
    rings,guard_rings = zeros(nk),zeros(nk)
    peak = (;e=1,k=1,value=-1.)
    compact = ndims(L)==3
    work = compact ? view(buffer,:,1) : buffer
    @views for k in 1:nk, e in 1:ne
        buffer .= high[:,:,e,k] .- low[:,:,e,k]
        guard_rings[k] += norm(buffer)/scale
        if compact
            for i in 1:nz
                work[i] = L[i,e,k]+P[i,e,k]-high[i,i,e,k]
            end
        else
            work .= L[:,:,e,k] .+ P[:,:,e,k] .- high[:,:,e,k]
        end
        value = norm(work)/scale
        rings[k] += value
        value>peak.value && (peak=(;e,k,value))
    end
    all(isfinite,rings) && all(isfinite,guard_rings) ||
        throw(ArgumentError("нечисловая разность моментов ячейки"))
    return (;contour=maximum(guard_rings),kinetic=maximum(rings),peak,rings,guard_rings)
end

# Индикатор по двум ближайшим к граням узлам верхней дуги.
# Это отдельная проверка концентрации у края, без гарантии полноты.
function _modular_cell_moment_edge(low,high,scale)
    low_height,high_height = low.edge_height,high.edge_height
    ne,nk = size(high.edge)
    rings = zeros(nk)
    peak = (;e=1,k=1,value=-1.)
    for k in 1:nk, e in 1:ne
        value = 2*high.edge[e,k]/scale
        rings[k] += value
        value>peak.value && (peak=(;e,k,value))
    end
    all(isfinite,rings) || throw(ArgumentError("переполнение краевого отклика"))
    return (;risk=maximum(rings),peak,low_height,high_height,rings)
end

# При совпадении L+P обе кинетики могут измениться в противоположных
# направлениях. Сравнение по отдельности сохраняет это расхождение.
function _modular_cell_moment_error!(buffer,A,B,scale)
    compact = ndims(A)==3
    work = compact ? view(buffer,:,1) : buffer
    ne,nk = size(A,ndims(A)-1),size(A,ndims(A))
    worst = 0.
    @views for k in 1:nk
        total = 0.
        for e in 1:ne
            if compact
                work .= A[:,e,k] .- B[:,e,k]
            else
                work .= A[:,:,e,k] .- B[:,:,e,k]
            end
            total += norm(work)/scale
        end
        isfinite(total) || throw(ArgumentError("нечисловая разность моментов кинетики"))
        worst = max(worst,total)
    end
    return worst
end

function _modular_cell_moment_report(q,control,high,low,other)
    (;nz,ne,nk) = q.op
    scale = control.guard.scale
    0<scale<Inf || throw(ArgumentError("нужна конечная положительная норма проектора"))
    full = (nz,nz,ne,nk)
    a = high.moments
    shape = _modular_cell_moment_shape(a.real_L1,a.real_P1)
    shape==full || shape==(nz,ne,nk) ||
        throw(DimensionMismatch("ось моментов не совпадает с физическими ячейками"))
    for sample in (high,low,other)
        _modular_cell_moment_axes(sample.moments,shape)
    end
    for arc in (control.high,control.low)
        _modular_cell_moment_contour(arc,full,ne,nk)
    end

    # Одна рабочая матрица на все энергии, кольца и порядки.
    buffer = Matrix{ComplexF64}(undef,nz,nz)
    m1 = _modular_cell_moment_order!(buffer,a.real_L1,a.real_P1,control.high.m1,control.low.m1,scale)
    m2 = _modular_cell_moment_order!(buffer,a.real_L2,a.real_P2,control.high.m2,control.low.m2,scale)
    edge = _modular_cell_moment_edge(control.low,control.high,scale)
    function difference(b)
        err(A,B) = _modular_cell_moment_error!(buffer,A,B,scale)
        return (;L1=err(a.real_L1,b.real_L1),L2=err(a.real_L2,b.real_L2),
            P1=err(a.real_P1,b.real_P1),P2=err(a.real_P2,b.real_P2))
    end
    return (;m1,m2,edge,nested=difference(low.moments),shifted=difference(other.moments))
end

function _modular_cell_moment_gates(m)
    (;m1,m2,edge,nested,shifted) = m
    all(x->0<=x<Inf,(m1.contour,m1.kinetic,m2.contour,m2.kinetic,edge.risk,
        nested.L1,nested.L2,nested.P1,nested.P2,shifted.L1,shifted.L2,shifted.P1,shifted.P2)) ||
        throw(ArgumentError("неверные ошибки спектральных моментов"))
    bad = Symbol[]
    m1.contour>1.e-5 && push!(bad,:contour_m1)
    m1.kinetic+m1.contour>1.e-3 && push!(bad,:moment_1)
    m2.contour>1.e-5 && push!(bad,:contour_m2)
    m2.kinetic+m2.contour>1.e-3 && push!(bad,:moment_2)
    edge.risk>1.e-3 && push!(bad,:edge_risk)
    maximum(nested)>1.e-3 && push!(bad,:kinetic_nested)
    maximum(shifted)>1.e-3 && push!(bad,:kinetic_shifted)
    return bad
end
