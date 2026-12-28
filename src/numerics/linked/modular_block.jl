# Координатная БДД с полной локальной кинетикой. В прямом проходе
# исключаем предыдущие периоды. На обратном проходе достаточно элемента
# (1,1) выбранного правого блока, поскольку шов соединяет две ячейки.
struct _ModularBlockSurface
    g::ComplexF64
    a::ComplexF64
    n::ComplexF64
    p::ComplexF64
end
_ModularBlockSurface(g,n,p) = _ModularBlockSurface(g,conj(g),n,p)
const _MODULAR_BLOCK_FREE = _ModularBlockSurface(0.,0.,0.)

# Блоки внешних периодов в выход не попадают. Сохраняем у них только
# четыре угловых элемента до завершения обратного прохода.
struct _ModularBlockCorners
    aa::ComplexF64
    ab::ComplexF64
    ba::ComplexF64
    bb::ComplexF64
end
_modular_block_corners(A) = _ModularBlockCorners(A[1,1],A[1,end],A[end,1],A[end,end])

function _modular_block_workspace(line)
    (;nz,h,counts) = line
    count = maximum(counts)
    mat(a,b) = Matrix{ComplexF64}(undef,a,b)
    return (;B=mat(nz,nz),tmp=mat(nz,nz),spare=mat(nz,nz),
        inverse=N._ProductionInverseWorkspace(nz),
        columns=mat(nz,count),edge=mat(2,count),
        outer=Vector{NTuple{3,_ModularBlockCorners}}(undef,h),
        u=Vector{ComplexF64}(undef,nz),v=Vector{ComplexF64}(undef,nz),
        ends=mat(2,nz+2),feed=zeros(2))
end

# Входы и q уже есть у вызывающей стороны. Включены оба полных выхода,
# ленты по классам, буферы LAPACK и общие трёхдиагональные H.
function _modular_block_bytes(q)
    (;nz,nk,M,slots,counts,spaces,h) = q.line
    z = big(nz)
    outputs = 2sizeof(ComplexF64)*z^2*M*nk
    work = sizeof(ComplexF64)*(3z^2+68z+4+(z+2)*maximum(counts)) +
        sizeof(LinearAlgebra.BlasInt)*(z+1) + 2sizeof(Float64) + 3sizeof(_ModularBlockCorners)*h
    cells = sum(s->big(s.periods),spaces)
    hamiltonians = 2sizeof(Float64)*z*(nk*cells+maximum(s->s.periods,spaces)+3)
    return outputs+slots*work+hamiltonians
end

# Те же нормы и допуски, что у _modular_check_blocks и linked_modular_green.
# Проверка треугольника не создаёт временную матрицу на каждом узле.
function _modular_block_injections(X)
    nz = size(X,1)
    for k in axes(X,4), e in axes(X,3)
        scale = defect = 0.
        @inbounds for j in 1:nz, i in 1:j
            a,b = X[i,j,e,k],X[j,i,e,k]
            scale = max(scale,abs(a),abs(b))
            defect = max(defect,abs(a-conj(b)))
        end
        isfinite(scale) && defect<=64eps(Float64)*nz*scale ||
            throw(ArgumentError("неэрмитова или неконечна инжекция при индексах ($e,$k)"))
    end
end

function _modular_block_check(q,sigma,n,p,U)
    (;line,op,pad) = q
    (;nz,ne,nk) = op
    q.model.representation===:bdd_coordinates && line.backend===:band ||
        throw(ArgumentError("для блочной подготовки нужна полосная координатная БДД"))
    iszero(line.margin) && line.N==line.M==ne && line.nz==nz && line.nk==nk &&
        line.z==op.en && line.step==op.step && line.voltage==line.shift*op.step &&
        line.d==(iszero(line.shift) ? ne : abs(line.shift)) && 0<line.d<=ne &&
        0<line.slots<=line.d*nk && line.h>=1 && pad>=0 &&
        line.counts==unique([fld(ne,line.d),cld(ne,line.d)]) &&
        length(line.counts)==length(line.spaces) ||
        throw(ArgumentError("для блочного шага нужна общая сетка без внешних центров"))
    for (count,s) in zip(line.counts,line.spaces)
        s.periods==count+2line.h && s.offsets==(-fld(s.periods,2):cld(s.periods,2)-1) &&
            iszero(s.plan.modes) && s.plan.block==s.nz==nz && isone(s.kernel) &&
            all(isone,s.metric.diag) && all(iszero,s.metric.lower) && all(iszero,s.metric.upper) ||
            throw(ArgumentError("изменились торцы, координатная рама или метрика БДД"))
    end
    sigma isa AbstractArray{ComplexF64,4} && size(sigma)==(nz,nz,ne+2pad,nk) &&
        n isa AbstractArray{ComplexF64,4} && p isa AbstractArray{ComplexF64,4} &&
        size(n)==size(p)==(nz,nz,ne,nk) && U isa AbstractVector{<:Real} && length(U)==nz ||
        throw(DimensionMismatch("ожидались Σ(z,z,E+2pad,k), n(z,z,E,k), p(z,z,E,k) и U(z)"))
    Base.require_one_based_indexing(sigma,n,p,U)
    _modular_block_bytes(q)<=q.max_bytes ||
        throw(ArgumentError("недостаточно памяти для блочного отклика"))
    all(isfinite,sigma) && all(isfinite,U) ||
        throw(ArgumentError("неконечная самоэнергия или потенциал БДД"))
    _modular_block_injections(n)
    _modular_block_injections(p)
    if pad>0
        tmp = Matrix{ComplexF64}(undef,nz,nz)
        for k in 1:nk,j in 1:pad,e in (j,ne+pad+j)
            a = view(sigma,:,:,e,k)
            tmp .= a .- a'
            norm(tmp)<=1.e-12*max(1.,norm(a)) ||
                throw(ArgumentError("внешняя дисперсия не должна содержать ширину"))
        end
    end
    return nothing
end

# H уже содержит наклон, сдвиг каждого периода и обе поправки Дирихле.
# Вне окна дисперсию читаем ровно до pad. Инжекций там при V≠0 нет.
function _modular_block_matrix!(B,H,E,sigma,j,e,k,pad)
    nz = size(B,1)
    base = (j-1)*nz
    if e+pad in axes(sigma,3)
        B .= .-view(sigma,:,:,e+pad,k)
    else
        fill!(B,0.)
    end
    @inbounds for i in 1:nz
        B[i,i] += E-H.dv[base+i]
        i==nz && break
        t = H.ev[base+i]
        B[i,i+1] -= t
        B[i+1,i] -= t
    end
    return B
end

function _modular_block_inverse!(ws)
    _field_inverse!(ws)
    all(isfinite,ws.B) || error("нечисловая поверхность БДД, требуется прямой контроль")
    return ws.B
end

# g (X + x |1⟩⟨1| + y |z⟩⟨z|) g†. Для пустого внешнего периода
# справа передаётся только предыдущая левая инжекция ранга один.
function _modular_block_local!(Y,ws,X,e,k,x,y)
    G = ws.B
    if !(e in axes(X,3))
        a,b = G[1,1],G[end,1]
        return _ModularBlockCorners((a*x)*conj(a),(a*x)*conj(b),(b*x)*conj(a),(b*x)*conj(b))
    end
    copyto!(Y,view(X,:,:,e,k))
    Y[1,1] += x
    Y[end,end] += y
    mul!(ws.tmp,G,Y)
    mul!(Y,ws.tmp,G')
    return _modular_block_corners(Y)
end

function _modular_block_finish!(Y)
    for j in axes(Y,2), i in 1:j
        value = .5*(Y[i,j]+conj(Y[j,i]))
        Y[i,j],Y[j,i] = value,conj(value)
    end
    return nothing
end

# Восстановление выбранного блока в точности по _modular_band_adjacent.
# u=t g[:,z] G₊, v=t(g[:,z] L₊ + l[:,z] G₊ᴬ). Поправка равна
# u t l[z,:] + v t g[:,z]†. Для P та же формула со своим источником.
function _modular_block_restore!(Y,ws,column,right,feed,t)
    (;u,v) = ws
    @inbounds for i in eachindex(column)
        a = t*column[i]
        u[i] = a*right.g
        v[i] = a*feed+(t*Y[i,end])*right.a
    end
    @inbounds for j in eachindex(column)
        x,y = t*Y[end,j],t*conj(column[j])
        for i in eachindex(column)
            Y[i,j] += u[i]*x+v[i]*y
        end
    end
    # Правый сосед следующего периода использует обе исходные ориентации.
    first = Y[1,1]
    _modular_block_finish!(Y)
    return first
end

@inline function _modular_block_previous(aa,ab,ba,right,n,p,t)
    g = aa + ((t*ab)*right.g)*(t*ba)
    a = conj(aa) + ((t*conj(ba))*right.a)*(t*conj(ab))
    return _ModularBlockSurface(g,a,n,p)
end

@inline function _modular_block_outer(corners,right,t)
    G,L,P = corners
    a = t*G.ab
    u = a*right.g
    recover(Y,f) = Y.aa + (u*(t*Y.ba) + (a*f+(t*Y.ab)*right.a)*conj(a))
    return _modular_block_previous(G.aa,G.ab,G.ba,right,recover(L,right.n),recover(P,right.p),t)
end

function _modular_block_sweep!(L,P,ws,space,H,E,origin,k,line,sigma,n,p,pad)
    (;h,shift,z,voltage) = line
    t = space.geometry.hop
    stop = space.periods-h
    left = _MODULAR_BLOCK_FREE
    for j in 1:space.periods
        m = space.offsets[j]
        e = origin+m*shift
        B = _modular_block_matrix!(ws.B,H,E,sigma,j,e,k,pad)
        B[1,1] -= (t*left.g)*t
        scale = max(abs(t),opnorm(B,Inf))
        try
            _modular_block_inverse!(ws)
        catch ex
            ex isa SingularException || rethrow()
            return false
        end
        j<space.periods && !_modular_band_stable(scale,B) && return false
        x,y = (t*left.n)*t,(t*left.p)*t
        if h<j<=stop
            abs(E+m*voltage-z[e])<=256eps(Float64)*max(1.,abs(z[e]),abs(E)) ||
                error("сдвиг класса изменил физическую энергию")
            slot = j-h
            copyto!(view(ws.columns,:,slot),view(B,:,size(B,2)))
            ws.edge[1,slot],ws.edge[2,slot] = B[1,1],B[end,1]
            l = _modular_block_local!(view(L,:,:,e,k),ws,n,e,k,x,0.)
            f = _modular_block_local!(view(P,:,:,e,k),ws,p,e,k,y,0.)
        else
            l = _modular_block_local!(ws.spare,ws,n,e,k,x,0.)
            f = _modular_block_local!(ws.spare,ws,p,e,k,y,0.)
            j>stop && (ws.outer[j-stop] = (_modular_block_corners(B),l,f))
        end
        left = _ModularBlockSurface(B[end,end],l.bb,f.bb)
    end
    right = _MODULAR_BLOCK_FREE
    for j in h:-1:1
        right = _modular_block_outer(ws.outer[j],right,t)
    end
    for j in stop:-1:h+1
        e = origin+space.offsets[j]*shift
        slot = j-h
        column = view(ws.columns,:,slot)
        Y,Z = view(L,:,:,e,k),view(P,:,:,e,k)
        sn,sp = maximum(abs,Y),maximum(abs,Z)
        a = _modular_block_restore!(Y,ws,column,right,right.n,t)
        b = _modular_block_restore!(Z,ws,column,right,right.p,t)
        _modular_band_restored(sn,Y) && _modular_band_restored(sp,Z) || return false
        right = _modular_block_previous(ws.edge[1,slot],column[1],ws.edge[2,slot],right,a,b,t)
    end
    return true
end

# Прямой повтор только ненадёжного класса. Учитываем и рабочие
# буферы незавершённых проходов, и полный запас для каждого потока.
function _modular_block_pivoted!(L,P,q,space,H,E,origin,k,sigma,n,p)
    (;line,pad) = q
    (;nz,slots,shift,h) = line
    reserve = maximum(s->s.plan.required_bytes+3big(nz)^2*s.periods*sizeof(ComplexF64),line.spaces)
    _modular_block_bytes(q)+slots*reserve<=q.max_bytes ||
        throw(ArgumentError("не хватает памяти на прямой повтор класса БДД"))
    S,N,P0 = _modular_class_sources(line,space,origin,k,sigma,n,p,pad)
    ops = _modular_coordinate_operators(space,E,H,S,N,P0,nothing,false)
    chosen = _modular_band_pivoted(ops)
    _modular_band_residual(ops,chosen)<=1e-8 || error("невязка прямого повтора БДД выше 10⁻⁸")
    for j in h+1:space.periods-h
        e = origin+space.offsets[j]*shift
        for (out,key) in ((L,:n),(P,:p))
            block = view(out,:,:,e,k)
            copyto!(block,chosen.diag[j][key])
            _modular_block_finish!(block)
        end
    end
    return nothing
end

# При V=0 все периоды без внешних поправок тождественны. Две крайние
# строки одной резольвенты обслуживают обе стороны. Через _field_feed_step!
# в каждый период входят собственные n,p и накопленные внешние инжекции.
function _modular_block_end!(ws,src,e,geometry,h,side)
    G = ws.ends
    g = complex(side==1 ? geometry.left : geometry.right)
    fill!(ws.feed,0.)
    for _ in 1:h
        u = g*G[side,end-2+side]
        # При плохо обусловленном скалярном дополнении вернёмся к
        # исключению периодов целиком без деления на этот знаменатель.
        abs2(1-u)*256^2>=max(1.,abs2(u)) || return nothing
        g = _field_feed_step!(ws.feed,src,geometry,G,e,side,ws.u,g)
        isfinite(g) && all(isfinite,ws.feed) || return nothing
    end
    return _ModularBlockSurface(g,ws.feed[1],ws.feed[2])
end

function _modular_block_zero!(L,P,ws,space,H,E,e,k,line,sigma,n,p)
    (;h,nz) = line
    B = _modular_block_matrix!(ws.B,H,E,sigma,h+1,e,k,0)
    scale = maximum(abs2,B)
    try
        _field_inverse!(ws)
    catch ex
        ex isa SingularException || rethrow()
        return false
    end
    scale*maximum(abs2,B)<=inv(64eps(Float64)) || return false
    for side in 1:2
        i = side==1 ? 1 : nz
        for j in 1:nz
            ws.ends[side,j] = B[i,j]
        end
        ws.ends[side,nz+1],ws.ends[side,nz+2] = B[i,1],B[i,end]
    end
    src = (;n=view(n,:,:,:,k),p=view(p,:,:,:,k))
    left = _modular_block_end!(ws,src,e,space.geometry,h,1)
    isnothing(left) && return false
    right = _modular_block_end!(ws,src,e,space.geometry,h,2)
    isnothing(right) && return false
    _modular_block_matrix!(B,H,E,sigma,h+1,e,k,0)
    B[1,1] -= left.g
    B[end,end] -= right.g
    _modular_block_inverse!(ws)
    for (Y,X,a,b) in ((L,n,left.n,right.n),(P,p,left.p,right.p))
        out = view(Y,:,:,e,k)
        _modular_block_local!(out,ws,X,e,k,a,b)
        _modular_block_finish!(out)
    end
    return true
end

# Только полные физические L,P на фиксированной Σ для подготовки.
# Для потенциала, спектра, токов и проверки свободного шага сохраняется
# исходный linked_modular_green. Знак поля входит через _modular_class и H.
function _modular_block_green(q,sigma,n,p,U)
    _modular_block_check(q,sigma,n,p,U)
    (;line,pad) = q
    (;nz,nk,M,d,slots,spaces,counts,voltage,shift,z) = line
    H = [_modular_open_hamiltonian(space,k,U,voltage) for space in spaces,k in 1:nk]
    L = fill(complex(NaN,NaN),nz,nz,M,nk)
    P = copy(L)
    N._production_worker_ranges!(d*nk,slots;nested=true) do _,lo,hi
        ws = _modular_block_workspace(line)
        for index in lo:hi
            lane,k = mod1(index,d),cld(index,d)
            (;origin,centres) = _modular_class(M,shift,lane)
            block = length(centres)-first(counts)+1
            s,A,E = spaces[block],H[block,k],z[origin]
            if iszero(shift) && iszero(pad) && _modular_block_zero!(L,P,ws,s,A,E,origin,k,line,sigma,n,p)
                continue
            end
            _modular_block_sweep!(L,P,ws,s,A,E,origin,k,line,sigma,n,p,pad) ||
                _modular_block_pivoted!(L,P,q,s,A,E,origin,k,sigma,n,p)
        end
    end
    all(isfinite,L) && all(isfinite,P) || error("неполный или нечисловой блочный отклик БДД")
    return (;L,P)
end
