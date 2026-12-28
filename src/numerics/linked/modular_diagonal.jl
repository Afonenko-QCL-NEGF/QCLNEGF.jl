# Для подготовки в координатах достаточно диагоналей двух кинетик.
# На срезе поверхности храним g=u/v, l=n/|v|², pₛ=p/|v|².
# Однородная запись позволяет пройти через полюс отдельной полуцепи
# без сдвига энергии и без добавления искусственной ширины.
struct _ModularDiagonalEnd
    u::ComplexF64
    v::ComplexF64
    n::Float64
    p::Float64
end

const _MODULAR_DIAGONAL_FREE = _ModularDiagonalEnd(0.,1.,0.,0.)

# Локальный элемент B=E−H−Σ обозначен a, t2 — квадрат связи с
# присоединённой стороной. Перенос G и двух инжекций независим.
@inline function _modular_diagonal_extend(y,a,t2,n,p)
    u = y.v
    v = a*u-t2*y.u
    scale = max(abs(real(u)),abs(imag(u)),abs(real(v)),abs(imag(v)))
    isfinite(scale) && scale>0 || error("вырожденная поверхность диагональной цепи")
    w = abs2(u)
    l = ((n*w+t2*y.n)/scale)/scale
    h = ((p*w+t2*y.p)/scale)/scale
    return _ModularDiagonalEnd(u/scale,v/scale,l,h)
end

# Заданная ячейка уже включена слева. Справа участвует только
# оставшаяся часть цепи. При t=0 справа остаётся свободная граница.
@inline function _modular_diagonal_join(left,right,t2)
    d = abs2(left.v*right.v-t2*left.u*right.u)
    isfinite(d) && d>0 || error("полюс полной диагональной цепи, требуется прямой контроль")
    a,b = abs2(right.v),t2*abs2(left.u)
    return (a*left.n+b*right.n)/d,(a*left.p+b*right.p)/d
end

# Одна лента на рабочий диапазон, только для измеряемых центров.
# Трёхдиагональные H общие для классов одной длины на одном кольце.
# Исходные Σ,n,p,U и сама q оплачены вызывающей стороной.
function _modular_diagonal_bytes(q)
    (;nz,nk,M,slots,counts,spaces) = q.line
    outputs = 2sizeof(Float64)*big(nz)*M*nk
    tape = sizeof(_ModularDiagonalEnd)*big(nz)*maximum(counts)*slots
    cells = sum(s->big(s.periods),spaces)
    hamiltonians = 2sizeof(Float64)*big(nz)*(nk*cells+maximum(s->s.periods,spaces)+3)
    return outputs+tape+hamiltonians
end

function _modular_diagonal_check(q,sigma,n,p,U)
    (;line,op,pad) = q
    (;nz,ne,nk) = op
    q.model.representation===:bdd_coordinates && line.backend===:band &&
        op.covariance===:diagonal &&
        all(t->isnothing(t.probes) && size(t.covariance,2)==1,op.terms) ||
        throw(ArgumentError("нужны координатная БДД, полосный путь и диагональные источники"))
    iszero(line.margin) && line.N==line.M==ne && line.nz==nz && line.nk==nk &&
        line.z==op.en && line.step==op.step && line.voltage==line.shift*op.step &&
        line.d==(iszero(line.shift) ? ne : abs(line.shift)) && pad>=0 ||
        throw(ArgumentError("для диагонального шага нужна общая сетка без внешних центров"))
    for s in line.spaces
        iszero(s.plan.modes) && s.plan.block==nz && isone(s.kernel) &&
            all(isone,s.metric.diag) && all(iszero,s.metric.lower) && all(iszero,s.metric.upper) ||
            throw(ArgumentError("неединичная координатная рама или метрика БДД"))
    end
    sigma isa AbstractArray{ComplexF64,3} && size(sigma)==(nz,ne+2pad,nk) &&
        n isa AbstractArray{Float64,3} && p isa AbstractArray{Float64,3} &&
        size(n)==size(p)==(nz,ne,nk) && U isa AbstractVector{<:Real} && length(U)==nz ||
        throw(DimensionMismatch("ожидались диагонали Σ(z,E+2pad,k), n(z,E,k), p(z,E,k) и U(z)"))
    Base.require_one_based_indexing(sigma,n,p,U)
    _modular_diagonal_bytes(q)<=q.max_bytes ||
        throw(ArgumentError("недостаточно памяти для диагонального отклика"))
    all(A->all(isfinite,A),(sigma,n,p,U)) ||
        throw(ArgumentError("неконечные входы диагональной цепи"))
    # Совпадает с проверкой эрмитовости внешних блоков linked_modular_green.
    # Внутри окна n+p может отличаться от Γ для вспомогательной пары.
    for k in 1:nk,j in 1:pad,e in (j,ne+pad+j)
        a = view(sigma,:,e,k)
        2sqrt(sum(x->abs2(imag(x)),a))<=1.e-12*max(1.,norm(a)) ||
            throw(ArgumentError("внешняя дисперсия не должна содержать ширину"))
    end
    return nothing
end

@inline function _modular_diagonal_source(sigma,n,p,i,e,k,pad)
    j = e+pad
    a = j in axes(sigma,2) ? sigma[i,j,k] : zero(ComplexF64)
    e in axes(n,2) && return a,n[i,e,k],p[i,e,k]
    return a,0.,0.
end

function _modular_diagonal_class!(L,P,tape,line,H,sigma,n,p,pad,lane,k,seam=nothing)
    (;M,shift,nz,h,spaces,counts,z,voltage) = line
    (;origin,centres) = _modular_class(M,shift,lane)
    block = length(centres)-first(counts)+1
    space = spaces[block]
    B = H[block,k]
    E = z[origin]
    stop = space.periods-h
    left = _MODULAR_DIAGONAL_FREE
    for j in 1:stop
        e = origin+space.offsets[j]*shift
        base = (j-1)*nz
        for i in 1:nz
            a,b,c = _modular_diagonal_source(sigma,n,p,i,e,k,pad)
            row = base+i
            t2 = row==1 ? 0. : abs2(B.ev[row-1])
            left = _modular_diagonal_extend(left,(E-B.dv[row])-a,t2,b,c)
            j>h && (tape[row-h*nz] = left)
        end
    end
    right = _MODULAR_DIAGONAL_FREE
    for j in space.periods:-1:h+1
        m = space.offsets[j]
        e = origin+m*shift
        base = (j-1)*nz
        if j<=stop
            abs(E+m*voltage-z[e])<=256eps(Float64)*max(1.,abs(z[e]),abs(E)) ||
                error("сдвиг класса изменил физическую энергию")
            if !isnothing(seam)
                t = B.ev[base+nz]
                seam[e,k] = 2*(t*imag(_modular_cell_scalar_seam(tape[base+nz-h*nz],right,t)))
            end
        end
        for i in nz:-1:1
            row = base+i
            t2 = row==length(B.dv) ? 0. : abs2(B.ev[row])
            if j<=stop
                L[i,e,k],P[i,e,k] = _modular_diagonal_join(tape[row-h*nz],right,t2)
            end
            row==h*nz+1 && break
            a,b,c = _modular_diagonal_source(sigma,n,p,i,e,k,pad)
            right = _modular_diagonal_extend(right,(E-B.dv[row])-a,t2,b,c)
        end
    end
    return nothing
end

# Срезы для приготовления на фиксированной комплексной Σ. При нулевом
# сдвиге один и тот же индекс энергии повторяется во всех периодах.
# На поле вне окна инжекции отсутствуют, ReΣ остаётся до заданного pad.
# Отдельные элементы G, токи, балансы и свободный шаг требуют полного пути.
function _modular_diagonal_green(q,sigma,n,p,U;seam=nothing)
    _modular_diagonal_check(q,sigma,n,p,U)
    (;line,pad) = q
    (;nz,nk,M,d,slots,spaces,counts,voltage) = line
    if !isnothing(seam)
        line.h>=1 && size(seam)==(M,nk) && eltype(seam)===Float64 ||
            throw(ArgumentError("неверный массив для потока через границу периода"))
        Base.require_one_based_indexing(seam)
    end
    H = [_modular_open_hamiltonian(space,k,U,voltage) for space in spaces,k in 1:nk]
    L = fill(NaN,nz,M,nk)
    P = copy(L)
    N._production_worker_ranges!(d*nk,slots;nested=true) do _,lo,hi
        tape = Vector{_ModularDiagonalEnd}(undef,nz*maximum(counts))
        for index in lo:hi
            lane,k = mod1(index,d),cld(index,d)
            _modular_diagonal_class!(L,P,tape,line,H,sigma,n,p,pad,lane,k,seam)
        end
    end
    all(isfinite,L) && all(isfinite,P) || error("неполный или нечисловой диагональный отклик")
    return (;L,P)
end
