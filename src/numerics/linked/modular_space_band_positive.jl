# Для координатных диагональных инжекций X в раме Ванье переносим
# амплитуды Rⱼ†√Xⱼ. Сумма квадратов берётся уже в физических строках.
# Применимость проверяется до извлечения любой диагонали.
function _modular_positive_sources(n,p,frame)
    isnothing(frame) && n isa AbstractArray{<:Number,3} && p isa AbstractArray{<:Number,3} &&
        size(n)==size(p) && size(n,1)==size(n,2)>0 && size(n,3)>0 || return false
    Base.require_one_based_indexing(n,p)
    for X in (n,p), j in axes(X,3), b in axes(X,2), a in axes(X,1)
        v = X[a,b,j]
        if a==b
            isreal(v) && isfinite(v) && real(v)>=0 || return false
        else
            iszero(v) || return false
        end
    end
    return true
end

# Прибавка к обычному плану выбранного обращения. Две стороны, n,p,
# по одной матрице амплитуд на блок, два массива физических масс,
# одна пара блоков для локальных источников и рабочая память QR.
function _modular_positive_bytes(plan,nz)::BigInt
    iszero(plan.modes) && return big(0)
    z,P = big(nz),big(plan.periods)
    span = min(P,2big(plan.tails)+1)
    b = span*plan.width
    cols = 2b+2span*z
    tapes = 4big(plan.rank)*b
    physical = 2P*z^2+2(P+1)
    work = 32b^2+24b*cols+8(z+1)*cols+8(z+1)^2+128b
    return sizeof(ComplexF64)*(tapes+physical+work)+512P
end

# В каждой физической строке R непусты один или два соседних блока.
# Первая и последняя позиции монотонны даже на обрезанных торцах.
function _modular_positive_support(space)
    (;block) = space.plan
    lo = Vector{Int}(undef,space.periods)
    hi = similar(lo)
    for j in eachindex(lo)
        cols,_ = _modular_band_rows(space,j)
        lo[j],hi[j] = cld(first(cols),block),cld(last(cols),block)
        hi[j]-lo[j]<=1 || throw(ArgumentError("опора источника выходит за соседний блок"))
    end
    return (;lo,hi)
end

function _modular_positive_rows(plan,a,b)
    return (a-1)*plan.block+1:min(b*plan.block,plan.rank)
end

# Координаты одного источника могут пересекать границу. Обе части
# относятся к одним и тем же столбцам, то есть к одной случайной амплитуде.
function _modular_positive_local(space,rows,sites,n,p)
    nz = space.nz
    V = zeros(ComplexF64,length(rows),nz*length(sites))
    wn = Vector{Float64}(undef,size(V,2))
    wp = similar(wn)
    offset = first(rows)-1
    for (i,j) in enumerate(sites)
        cols,R = _modular_band_rows(space,j)
        target = (i-1)*nz+1:i*nz
        view(V,cols .- offset,target) .= R'
        for (u,l) in enumerate(target)
            wn[l] = sqrt(real(n[u,u,j]))
            wp[l] = sqrt(real(p[u,u,j]))
        end
    end
    return (;V,wn,wp)
end

# Если Z†=Q R, то ZZ†=R†R. Порогов по рангу и отсечения столбцов нет.
# Положительные и малые вклады остаются в амплитудах до последнего шага.
function _modular_positive_fold(T,previous,localmap,weights)
    Z = hcat(T*previous,localmap .* transpose(weights))
    all(isfinite,Z) || error("нечисловая амплитуда на границе Ванье")
    size(Z,2)<=size(Z,1) && return Z
    return Matrix(qr!(Matrix(Z')).R')
end

# При исключении блока i правая часть в соседе j пополняется на
# Tᵢ fᵢ, Tᵢ=−Bⱼᵢ Fᵢ⁻¹, Fᵢ — соответствующее дополнение Шура.
# Для источника, лежащего на шве, переносим fⱼ+Tᵢ fᵢ до свёртки.
# На левой ленте блока j собраны все источники с началом строго левее
# j, на правой все с концом строго правее j.
function _modular_positive_side(space,ops,n,p,edge,direction)
    plan = space.plan
    a,b = direction==1 ? (1,plan.count) : (plan.count,1)
    left = Vector{Matrix{ComplexF64}}(undef,plan.count)
    other = similar(left)
    F = _modular_band_retarded(ops,a,a)
    left[a] = zeros(ComplexF64,size(F,1),0)
    other[a] = similar(left[a])
    for i in a:direction:b-direction
        j = i+direction
        edge_block = _modular_band_retarded(ops,j,i)
        T = -edge_block*_modular_band_inv((;b=F),i;coupling=opnorm(edge_block,Inf)).b
        rows = _modular_positive_rows(plan,min(i,j),max(i,j))
        offset = first(rows)-1
        from = _modular_positive_rows(plan,i,i) .- offset
        to = _modular_positive_rows(plan,j,j) .- offset
        (;V,wn,wp) = _modular_positive_local(space,rows,searchsorted(edge,i),n,p)
        localmap = T*view(V,from,:)
        localmap .+= view(V,to,:)
        left[j] = _modular_positive_fold(T,left[i],localmap,wn)
        other[j] = _modular_positive_fold(T,other[i],localmap,wp)
        if j!=b
            F = _modular_band_retarded(ops,j,j)+T*_modular_band_retarded(ops,i,j)
        end
    end
    return (;n=left,p=other)
end

function _modular_positive_transfer(G,direct,weights,L,R)
    a = view(G,:,1:size(L,1))*L
    b = view(G,:,size(G,2)-size(R,1)+1:size(G,2))*R
    return hcat(a,direct .* transpose(weights),b)
end

# Возвращаем ровно одну ориентацию шва. Вторая получается из того же
# числа, включая при переходе между разными парами выбранных блоков.
function _modular_positive_store!(out,space,j,rows,Y;accumulate=false)
    (;nz,periods) = space
    cols,R = _modular_band_rows(space,j)
    offset = first(rows)-1
    A = Matrix{ComplexF64}(undef,nz+(j<periods),size(Y,2))
    mul!(view(A,1:nz,:),R,view(Y,cols .- offset,:))
    if j<periods
        next,Q = _modular_band_rows(space,j+1)
        mul!(view(A,nz+1:nz+1,:),view(Q,1:1,:),view(Y,next .- offset,:))
    end
    # В дальних хвостах квадрат нормы может стать субнормальным.
    # Округляем к исходному масштабу после суммирования всего произведения.
    small = 0<maximum(abs,A)<0x1p-420
    small && (A .*= 0x1p384)
    X = A*A'
    small && (X .*= 0x1p-768)
    all(isfinite,X) || error("нечисловая кинетика в физических координатах")
    for i in 1:nz
        X[i,i] = real(X[i,i])
        for k in 1:i-1
            X[i,k] = conj(X[k,i])
        end
    end
    if accumulate
        out.blocks[j] .+= view(X,1:nz,1:nz)
    else
        out.blocks[j] = X[1:nz,1:nz]
    end
    if j<periods
        out.seam[j+1] += space.geometry.hop*imag(X[nz,nz+1])
    end
    return nothing
end

# Прямое решение с перестановками применяется и к амплитудам. Берём
# не больше b физических источников одновременно. Не заменяем сумму
# квадратов амплитуд проекцией готовой матрицы при малых заполнениях.
function _modular_positive_pivoted(space,ops,n,p)
    (;nz,periods,plan) = space
    F = _modular_band_factor(ops,_modular_band_ranges(ops))
    storage() = (;blocks=[zeros(ComplexF64,nz,nz) for _ in 1:periods],seam=zeros(periods+1))
    out = (;n=storage(),p=storage())
    V = Matrix{ComplexF64}(undef,F.n,min(nz,plan.block))
    Y = similar(V)
    for j in 1:periods
        cols,R = _modular_band_rows(space,j)
        for u in 1:plan.block:nz
            src = u:min(u+plan.block-1,nz)
            X = view(V,:,1:length(src))
            fill!(X,0.)
            copyto!(view(X,cols,:),view(R,src,:)')
            _modular_band_solve!(F,X)
            for (dest,source) in ((out.n,n),(out.p,p))
                A = view(Y,:,1:length(src))
                for (i,s) in enumerate(src)
                    @views A[:,i] .= X[:,i] .* sqrt(real(source[s,s,j]))
                end
                for k in 1:periods
                    _modular_positive_store!(dest,space,k,1:F.n,A;accumulate=true)
                end
            end
        end
    end
    return out
end

function _modular_band_positive(space,ops,chosen,n,p,frame)
    (;plan,nz,periods) = space
    !iszero(plan.modes) && _modular_positive_sources(n,p,frame) ||
        throw(ArgumentError("нужна рама Ванье с неотрицательными диагональными физическими инжекциями"))
    size(n)==(nz,nz,periods) || throw(DimensionMismatch("неверное окно инжекций Ванье"))
    if chosen.method===:pivoted
        out = _modular_positive_pivoted(space,ops,n,p)
        return (;out...,chosen.fallback)
    end
    (;lo,hi) = _modular_positive_support(space)
    left,right = try
        (_modular_positive_side(space,ops,n,p,lo,1),_modular_positive_side(space,ops,n,p,hi,-1))
    catch e
        e isa _ModularBandPivot || rethrow()
        out = _modular_positive_pivoted(space,ops,n,p)
        return (;out...,fallback=(;e.index,e.reason,initial=nothing))
    end
    storage() = (;blocks=Vector{Matrix{ComplexF64}}(undef,periods),seam=zeros(periods+1))
    out = (;n=storage(),p=storage())
    for a in 1:plan.count
        targets = searchsorted(lo,a)
        isempty(targets) && continue
        b = min(a+1,plan.count)
        rows = _modular_positive_rows(plan,a,b)
        # Три множества не пересекаются и покрывают все источники.
        # Непосредственно внутри пары используем полные диагональные
        # и обе соседние части Gᴿ, включая швы наблюдения.
        sites = searchsortedfirst(lo,a):searchsortedlast(hi,b)
        (;V,wn,wp) = _modular_positive_local(space,rows,sites,n,p)
        G = _modular_band_slice(space,chosen,:b,rows,rows)
        direct = G*V
        for (dest,weights,L,R) in ((out.n,wn,left.n[a],right.n[b]),(out.p,wp,left.p[a],right.p[b]))
            Y = _modular_positive_transfer(G,direct,weights,L,R)
            for j in targets
                _modular_positive_store!(dest,space,j,rows,Y)
            end
        end
    end
    return (;out...,fallback=nothing)
end

function _modular_positive_population(positive,key,j)
    key in (:n,:p) || throw(ArgumentError("ожидалась кинетика n или p"))
    part = getproperty(positive,key)
    local_block = part.blocks[j]
    density = real.(diag(local_block))
    flow = zeros(length(density)+1)
    flow[1],flow[end] = -part.seam[j],part.seam[j+1]
    flow[2:end-1] .= imag.(diag(local_block,1))
    return (;local_block,density,flow)
end
