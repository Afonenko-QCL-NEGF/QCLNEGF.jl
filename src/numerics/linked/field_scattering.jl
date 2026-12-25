# Одни ковариации, меры и сдвиги для обеих кинетик и дисперсии.
# При ненулевом поле транспонирование в общем случае меняет G.
# Передаём полную матрицу двумя эрмитовыми частями только на верхнем контуре.
function _field_scatter_plan(op,rule,z,μ,kT;tile=rule.length)
    tile isa Int && tile>0 || throw(ArgumentError("неверная длина участка свёртки"))
    p = _contour_plan(op,rule,z,μ,kT;workrows=min(tile,rule.length)+2rule.pad)
    length(z)==rule.length+2rule.pad || throw(DimensionMismatch("запас обеих границ"))
    return (;p...,odd=similar(p.work))
end

@views function _field_lift!(p,G,Y,imaginary,workers)
    (;Q,pairs) = p
    nz,r = size(Q)
    ne,nk = size(Y,1),size(Y,2)
    # Каждая пара (кольцо, энергия) записывает только свою строку.
    # Внутри диапазона энергии смежны, рабочие матрицы общие для диапазона.
    slots = _matsubara_resolvent_workers(workers,nk*ne)
    N._production_worker_ranges!(nk*ne,slots;nested=true) do _,lo,hi
        tmp = Matrix{eltype(Q)}(undef,nz,r)
        block = Matrix{eltype(Q)}(undef,nz,nz)
        for row in lo:hi
            k,e = cld(row,ne),mod1(row,ne)
            mul!(tmp,Q,G[:,:,e,k])
            mul!(block,tmp,transpose(Q))
            @inbounds for l in eachindex(pairs)
                i,j = pairs[l]
                a,b = block[i,j],conj(block[j,i])
                Y[e,k,l] = imaginary ? -.5im*(a-b) : .5*(a+b)
            end
        end
    end
end

# При rate=±1 одинаковые энергии читаются с весами ½(1±t).
# При rate=0 в нечётной части имеется независимое слагаемое дисперсии.
# Каждая полоса записывается только после чтения всех её сдвигов.
# Ни один следующий блок не читает уже записанные строки, так как
# минимальный индекс источника равен началу обрабатываемой полосы.
function _field_shift!(p,rate,workers)
    # При полной полосе длина внутреннего вектора известна компилятору.
    # Хвост произвольной длины обрабатывается прежним разбиением.
    n = size(p.work,1)-2maximum(p.shifts)
    if hasproperty(p,:block_size) && p.block_size!=64
        return _field_shift_rows!(p,rate,workers,Val(0),min(2n,p.block_size))
    end
    return _field_shift_rows!(p,rate,workers,Val(iszero(mod(2n,64)) ? 64 : 0))
end

function _field_shift_rows!(p,rate,workers,::Val{full},block=64) where full
    (;C,t,work,odd,shifts) = p
    pad,ng = maximum(shifts),length(shifts)
    m,nk,nt = size(work)
    n = m-2pad
    block isa Int && block>0 && (full===0 || (full===block===64 && iszero(mod(2n,block)))) ||
        throw(ArgumentError("неверная длина полной полосы свёртки"))
    X,D = reinterpret(Float64,vec(work)),reinterpret(Float64,vec(odd))
    N._production_worker_ranges!(nt,min(nt,workers);nested=true) do _,lo,hi
        B = Vector{Float64}(undef,block)
        tile = Matrix{Float64}(undef,block,nk)
        @inbounds for l in lo:hi
            first = (l-1)*nk*2m
            for offset in 0:block:2n-1
                rows = full==0 ? min(block,2n-offset) : full
                fill!(tile,0.)
                for k in 1:nk
                    src = first+offset+(k-1)*2m+2pad
                    for g in 1:ng
                        ix = (k-1)*ng+g
                        h = shifts[g]*2
                        if iszero(h)
                            @simd ivdep for i in 1:rows
                                B[i] = X[src+i]
                            end
                        elseif iszero(rate)
                            a = t[g]
                            @simd ivdep for i in 1:rows
                                B[i] = muladd(a,D[src+h+i]-D[src-h+i],.5*(X[src+h+i]+X[src-h+i]))
                            end
                        else
                            a,c = .5*(1+rate*t[g]),.5*(1-rate*t[g])
                            @simd ivdep for i in 1:rows
                                B[i] = muladd(a,X[src+h+i],c*X[src-h+i])
                            end
                        end
                        for q in 1:nk
                            b = C[ix,q,l]
                            @simd ivdep for i in 1:rows
                                tile[i,q] = muladd(b,B[i],tile[i,q])
                            end
                        end
                    end
                end
                for q in 1:nk
                    dest = first+offset+(q-1)*2m
                    @simd ivdep for i in 1:rows
                        X[dest+i] = tile[i,q]
                    end
                end
            end
        end
    end
end

@views function _field_lower!(S,p,op,G,imaginary,workers)
    (;Q,P,pairs,work) = p
    nz,r = size(Q)
    n,nk = size(S,3),size(S,4)
    pad = maximum(p.shifts)
    N._production_worker_ranges!(n,min(n,workers);nested=true) do _,lo,hi
        tmp = zeros(eltype(Q),nz,r)
        block = zeros(eltype(Q),nz,nz)
        probe = similar(P)
        faces = zeros(Float64,size(P,1),nk)
        F = zeros(eltype(Q),r,r)
        for e in lo:hi
            if !isempty(P)
                for k in 1:nk
                    mul!(probe,P,G[:,:,e+pad,k])
                    for j in axes(P,1)
                        u = dot(P[j,:],probe[j,:])
                        faces[j,k] = op.wk[k]*(imaginary ? imag(u) : real(u))
                    end
                end
            end
            for k in 1:nk
                @inbounds for l in eachindex(pairs)
                    i,j = pairs[l]
                    z = work[e,k,l]
                    block[i,j] = z
                    block[j,i] = conj(z)
                end
                mul!(tmp,block,Q)
                mul!(F,transpose(Q),tmp)
                if !isempty(P)
                    for j in axes(P,1)
                        v = dot(op.interfaces[:,k],faces[j,:])
                        probe[j,:] .= v.*P[j,:]
                    end
                    mul!(F,transpose(P),probe,1.,1.)
                end
                for j in 1:r, i in 1:r
                    a = .5*(F[i,j]+conj(F[j,i]))
                    if imaginary
                        S[i,j,e,k] += im*a
                    else
                        S[i,j,e,k] = a
                    end
                end
            end
        end
    end
end

function _field_scatter(plan,op,G,H,kind,workers)
    kind in (:n,:p,:r,:upper) || throw(ArgumentError("неизвестный источник"))
    rate = kind===:n ? 1 : kind===:p ? -1 : 0
    iszero(rate)==!isnothing(H) || throw(ArgumentError("неверный вход дисперсии"))
    n,nk = size(plan.plus,1),length(op.wk)
    r = size(plan.Q,2)
    size(G)==(r,r,n+2maximum(plan.shifts),nk) && (isnothing(H) || size(G)==size(H)) ||
        throw(DimensionMismatch("источники и рабочий контур"))
    S = Array{ComplexF64}(undef,r,r,n,nk)
    pad = maximum(plan.shifts)
    tile = size(plan.work,1)-2pad
    size(plan.odd)==size(plan.work) && 0<tile<=n || throw(DimensionMismatch("буферы свёртки"))
    if tile==n
        _field_scatter_part!(S,plan,op,G,H,kind,rate,workers)
    else
        # Каждый участок читает по pad значений с двух сторон. Только
        # внутренние строки записываются один раз, с теми же весами.
        for first in 1:tile:n
            last = min(first+tile-1,n)
            m = last-first+1+2pad
            function block(x)
                _,k,l = size(x)
                return reshape(view(vec(x),1:m*k*l),m,k,l)
            end
            active = (;plan...,work=block(plan.work),odd=block(plan.odd))
            rows = first:last+2pad
            target = view(S,:,:,first:last,:)
            a = isnothing(H) ? nothing : view(H,:,:,rows,:)
            _field_scatter_part!(target,active,op,view(G,:,:,rows,:),a,kind,rate,workers)
        end
    end
    all(isfinite,S) || error("нечисловая свёртка в поле")
    return S
end

function _field_scatter_part!(S,plan,op,G,H,kind,rate,workers)
    if get(op,:reduced,false)
        _field_scatter_part!(view(S,:,:,:,1:1),_single_plan(plan,op),_single_op(op),
            _radial_sum(G,op.wk),_radial_sum(H,op.wk),kind,rate,workers)
        return _replicate_radial!(S)
    end
    for imaginary in (false,true)
        _field_lift!(plan,G,plan.work,imaginary,workers)
        iszero(rate) && _field_lift!(plan,H,plan.odd,imaginary,workers)
        _field_shift!(plan,rate,workers)
        _field_lower!(S,plan,op,G,imaginary,workers)
        kind===:upper || break
    end
    return S
end
