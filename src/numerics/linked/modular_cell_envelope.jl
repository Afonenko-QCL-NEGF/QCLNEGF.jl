export linked_modular_cell_envelope

# Каждый накопитель принадлежит одной вещественной опоре и одному входу
# U,n,p. Последняя строка предназначена для следа в той же фазе.
function _modular_envelope(nz,ne,nk)
    all(x->x isa Int && x>0,(nz,ne,nk)) &&
        16*(big(nz)+1)*ne*nk<=typemax(Int) ||
        throw(ArgumentError("неверные размеры накопителя спектральной массы"))
    return (;minimum=fill(Inf,nz+1,ne,nk),maximum=fill(-Inf,nz+1,ne,nk))
end

function _modular_envelope_axes(pair,shape)
    lo,hi = pair.minimum,pair.maximum
    Base.require_one_based_indexing(lo,hi)
    lo isa AbstractArray{Float64,3} && hi isa AbstractArray{Float64,3} &&
        size(lo)==size(hi)==shape && first(shape)>1 && all(>(0),shape) ||
        throw(DimensionMismatch("для экстремумов нужны оси (nz+1,ne,nk)"))
    return nothing
end

function _modular_envelope_update!(dest,z,e,k,value)
    isfinite(value) || throw(ArgumentError("нечисловая спектральная масса узла"))
    dest.minimum[z,e,k] = min(dest.minimum[z,e,k],value)
    dest.maximum[z,e,k] = max(dest.maximum[z,e,k],value)
    return nothing
end

function _modular_envelope_diagonal(A,z,e,k)
    x = ndims(A)==3 ? A[z,e,k] : A[z,z,e,k]
    return _modular_support_real(x,1.)
end

function _modular_envelope_add!(dest,data,step)
    (;L,P) = data
    shape = _modular_cell_moment_shape(L,P)
    nz,ne,nk = shape[1],shape[end-1],shape[end]
    _modular_envelope_axes(dest,(nz+1,ne,nk))
    step isa Real && !(step isa Bool) || throw(ArgumentError("нужен шаг энергетической оси"))
    a = Float64(step)/(2π)
    0<a<Inf || throw(ArgumentError("неверный шаг энергетической оси"))
    for k in 1:nk, e in 1:ne
        trace = 0.
        for z in 1:nz
            x = a*(_modular_envelope_diagonal(L,z,e,k)+_modular_envelope_diagonal(P,z,e,k))
            _modular_envelope_update!(dest,z,e,k,x)
            trace += x
        end
        _modular_envelope_update!(dest,nz+1,e,k,trace)
    end
    return dest
end

function _modular_envelope_merge!(dest,from)
    shape = size(dest.minimum)
    _modular_envelope_axes(dest,shape)
    _modular_envelope_axes(from,shape)
    for i in eachindex(dest.minimum,dest.maximum,from.minimum,from.maximum)
        lo,hi = from.minimum[i],from.maximum[i]
        -Inf<lo<=hi<Inf || throw(ArgumentError("не заполнены экстремумы объединяемой меры"))
        dest.minimum[i] = min(dest.minimum[i],lo)
        dest.maximum[i] = max(dest.maximum[i],hi)
    end
    return dest
end

function _modular_envelope_shapes(low,high,arrays)
    shape = size(high.mass)
    length(shape)==4 && shape[1]==shape[2] && all(>(0),shape) ||
        throw(DimensionMismatch("нужны моменты ячеек на осях (nz,nz,ne,nk)"))
    for arc in (low,high), m in (arc.mass,arc.m1,arc.m2)
        Base.require_one_based_indexing(m)
        size(m)==shape || throw(DimensionMismatch("различаются размеры моментов двух дуг"))
    end
    nz,_,ne,nk = shape
    h = (;minimum=arrays.high_min,maximum=arrays.high_max)
    u = (;minimum=arrays.union_min,maximum=arrays.union_max)
    _modular_envelope_axes(h,(nz+1,ne,nk))
    _modular_envelope_axes(u,(nz+1,ne,nk))
    for i in eachindex(h.minimum,h.maximum,u.minimum,u.maximum)
        -Inf<u.minimum[i]<=h.minimum[i]<=h.maximum[i]<=u.maximum[i]<Inf ||
            throw(ArgumentError("неверные границы наблюдаемой массы или её объединения"))
    end
    return h,u
end

function _modular_envelope_moments(arc,z,e,k)
    return map(a->_modular_envelope_diagonal(a,z,e,k),(arc.mass,arc.m1,arc.m2))
end

function _modular_envelope_summary(low,high,scale,plan,extremes)
    rows,ne,nk = size(extremes.minimum)
    nodes = length(plan.bounds)-2
    components = length(extremes.minimum)
    invalid_low = invalid_high = invalid_values = gaps = unreachable = 0
    gap = mass = nothing
    for k in 1:nk, e in 1:ne
        lt = ht = (0.,0.,0.)
        for z in 1:rows
            if z==rows
                l,h,component = lt,ht,0
            else
                l = _modular_envelope_moments(low,z,e,k)
                h = _modular_envelope_moments(high,z,e,k)
                lt,ht = map(+,lt,l),map(+,ht,h)
                component = z
            end
            # Сначала берём след в исходной мере, затем делим и диагональ,
            # и след на одну родительскую норму. Не накапливаем отчёты ячеек.
            a = (;mass=l[1],m1=l[2],m2=l[3])
            b = (;mass=h[1],m1=h[2],m2=h[3])
            v = (;minimum=extremes.minimum[z,e,k],maximum=extremes.maximum[z,e,k])
            r = linked_modular_cell_support(a,b,plan,v;scale,component)
            invalid_low += r.invalid_low
            invalid_high += r.invalid_high
            invalid_values += r.invalid_values
            g,m = r.gap,r.mass
            gaps += g.flag
            unreachable += m.flag
            # В отсутствие отметок сохраняется первая тройка с её знаком.
            if isnothing(gap) || (g.flag && (!gap.flag || g.lower>gap.lower))
                gap = (;e,k,component,g.flag,g.value,g.uncertainty,g.lower,g.left,g.right)
            end
            if isnothing(mass) || (m.flag && (!mass.flag || m.lower>mass.lower))
                mass = (;e,k,component,m.flag,m.value,m.uncertainty,m.lower,m.side,m.minimum,m.maximum)
            end
        end
    end
    return (;nodes,components,invalid_low,invalid_high,invalid_values,gaps,unreachable,
        gap,mass,coverage_verified=false)
end

"""
    linked_modular_cell_envelope(low, high, scale, rule, shifted, arrays)

Сопоставить две дуги и достижимость спектральной массы на вещественных
узлах всех ячеек. На входе `low, high` содержат матрицы `mass, m1, m2`
с мерой dE/(2π) и степенями t=2φ на осях (nz,nz,ne,nk).
`rule, shifted` заданы парами `nodes, weights` по фазе φ.

`arrays.high_min, high_max, union_min, union_max` — экстремумы
ΔE·(L+P)/(2π) до умножения на вес узла, на осях (nz+1,ne,nk).
Последняя строка относится к следу на каждом узле. У `high` учитывается
только основная мера. У `combined` добавляются центр и сдвинутая мера.
Вложенные узлы уже входят в основную. Тензоры нужно собрать заново
на том же входе, что и обе дуги.

Сводки по всем диагоналям и следам сохраняют только худшие примеры
с единым делителем `scale`. `component=0` обозначает след. Отсутствие
отметок не доказывает полноту опоры или точность обеих кинетик.
"""
function linked_modular_cell_envelope(low,high,scale::Real,rule,shifted,arrays)
    s = Float64(scale)
    !(scale isa Bool) && 0<s<Inf || throw(ArgumentError("неверная родительская норма"))
    main,combined = _modular_envelope_shapes(low,high,arrays)
    p = linked_modular_cell_support_plan(rule)
    q = linked_modular_cell_support_plan(shifted)
    # Канонический нуль в обоих планах. Никакого слияния близких фаз.
    nodes = unique!(sort!([0.;p.bounds[2:end-1];q.bounds[2:end-1]]))
    n = length(nodes)
    union_plan = linked_modular_cell_support_plan((;nodes,weights=fill(1/n,n)))
    return (;high=_modular_envelope_summary(low,high,s,p,main),
        combined=_modular_envelope_summary(low,high,s,union_plan,combined))
end

function _modular_envelope_failures(support)
    both = (support.high,support.combined)
    bad = Symbol[]
    any(r->max(r.invalid_low,r.invalid_high,r.invalid_values)>0,both) &&
        push!(bad,:support_invalid)
    any(r->r.gaps>0,both) && push!(bad,:support_gap)
    any(r->r.unreachable>0,both) && push!(bad,:support_mass)
    return bad
end
