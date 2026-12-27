# Для каждой неупорядоченной пары групп оставляем номера ненулевых
# передач в исходном порядке. Ядра не копируем. Расписание живёт только
# на время вызова, так что смена ковариации не оставляет устаревших рёбер.
function _modular_diagonal_schedule(op,t)
    C = t.covariance
    isnothing(t.probes) && size(C,2)==1 ||
        throw(ArgumentError("для компактной свёртки нужна диагональ без амплитудных зондов"))
    groups = length(t.rings.blocks)
    length(t.rings.group)==op.nk && all(i->1<=i<=groups,t.rings.group) &&
        size(C)==(op.nz,1,length(t.shifts),_modular_pairs(groups)) &&
        length(t.emission)==length(t.absorption)==length(t.shifts) ||
        throw(DimensionMismatch("оси диагонального ядра"))
    all(>=(0),t.shifts) && all(isfinite,t.emission) && all(isfinite,t.absorption) ||
        throw(ArgumentError("неверная передача диагонального ядра"))
    starts = Vector{Int}(undef,size(C,4)+1)
    active = Int[]
    for pair in axes(C,4)
        starts[pair] = length(active)+1
        for r in eachindex(t.shifts)
            m = t.shifts[r]
            m<op.ne || continue
            m>0 && iszero(t.emission[r]) && iszero(t.absorption[r]) && continue
            iszero(view(C,:,1,r,pair)) || push!(active,r)
        end
    end
    starts[end] = length(active)+1
    return (;t,starts,active)
end

# В каждой выходной ячейке порядок умножений и сложений совпадает
# с _modular_pair!. Векторизуем только независимые координаты.
@inline function _modular_diagonal_add!(out,L,P,C,r,pair,ko,ki,lo,hi,shift,wn,wp)
    @inbounds for e in lo:hi
        @simd for z in axes(C,1)
            c = C[z,1,r,pair]
            out.n[z,e,ko] += wn*c*L[z,e+shift,ki]
            out.p[z,e,ko] += wp*c*P[z,e+shift,ki]
        end
    end
    return nothing
end

function _modular_diagonal_block!(out,op,plan,L,P,block,lo,hi)
    ko = first(block)
    for (;t,starts,active) in plan
        C = t.covariance
        a = t.rings.group[ko]
        # Усреднение ядра уже выполнено при сборке t. Мера каждого
        # входного кольца нужна ровно один раз, даже внутри одной группы.
        for ki in 1:op.nk
            pair = _la_pair(a,t.rings.group[ki])
            w = op.wk[ki]
            for i in starts[pair]:starts[pair+1]-1
                r = active[i]
                m = t.shifts[r]
                if iszero(m)
                    _modular_diagonal_add!(out,L,P,C,r,pair,ko,ki,lo,hi,0,w,w)
                else
                    em,ab = w*t.emission[r],w*t.absorption[r]
                    _modular_diagonal_add!(out,L,P,C,r,pair,ko,ki,lo,min(hi,op.ne-m),m,em,ab)
                    _modular_diagonal_add!(out,L,P,C,r,pair,ko,ki,max(lo,m+1),hi,-m,ab,em)
                end
            end
        end
    end
    # Остальные выходные кольца блока совпадают для каждого механизма.
    @inbounds for k in ko+1:last(block), e in lo:hi, z in 1:op.nz
        out.n[z,e,k] = out.n[z,e,ko]
        out.p[z,e,k] = out.p[z,e,ko]
    end
    return nothing
end

"""
    _modular_diagonal_scatter(op,L,P; workers=1)

Суммарные инжекции `(;n,p)` в E₀ на физических диагоналях (z,E,k)
типа Float64. Обе входные линии в 1/E₀. Допускаются подписанные
направления. Только для каналов с диагональной ковариацией без зондов.
"""
function _modular_diagonal_scatter(op::LinkedModularKernels,L,P;workers::Int=1)
    workers>0 || throw(ArgumentError("число работников должно быть положительным"))
    (;nz,ne,nk) = op
    Base.require_one_based_indexing(L,P)
    size(L)==size(P)==(nz,ne,nk) || throw(DimensionMismatch("ожидались диагонали (z,E,k)"))
    eltype(L)===Float64 && eltype(P)===Float64 && all(isfinite,L) && all(isfinite,P) ||
        throw(ArgumentError("нужны конечные диагонали Float64"))
    plan = map(t->_modular_diagonal_schedule(op,t),op.terms)
    # Общее разбиение выходной оси для разных группировок LO и LA.
    blocks = UnitRange{Int}[]
    start = 1
    for k in 2:nk
        if any(t->t.rings.group[k]!=t.rings.group[k-1],op.terms)
            push!(blocks,start:k-1)
            start = k
        end
    end
    push!(blocks,start:nk)
    out = (;n=zeros(nz,ne,nk),p=zeros(nz,ne,nk))
    count = ne*length(blocks)
    slots = min(workers,Threads.nthreads(:default),count)
    N._production_worker_ranges!(count,slots;nested=true) do _,lo,hi
        # Один работник целиком отвечает за блок на данной энергии.
        # Небольшой отрезок E сохраняет обе выходные линии в кэше.
        while lo<=hi
            first_e = mod1(lo,ne)
            last_e = min(ne,first_e+31,first_e+hi-lo)
            block = blocks[cld(lo,ne)]
            _modular_diagonal_block!(out,op,plan,L,P,block,first_e,last_e)
            lo += last_e-first_e+1
        end
    end
    all(isfinite,out.n) && all(isfinite,out.p) ||
        throw(ArgumentError("неконечная диагональная инжекция"))
    return out
end
