# Столбцы Q и два торца достаточны для точного устранения окружения.
# Столбец торца может уже входить в Q. Сохраняем исходную ориентацию Q.
function _field_frame(chain)
    (;frame,diagonal,links,periods,x,hop,left,right) = chain
    nz,r = size(frame)
    1<=r<=nz && nz>=2 && size(diagonal,1)==nz && size(diagonal,2)>0 &&
        length(links)==nz-1 && length(x)==nz || throw(DimensionMismatch("цепь БДД"))
    periods isa Int && isodd(periods) && periods>=3 &&
        all(a->all(isfinite,a),(frame,diagonal,links,x)) &&
        all(isfinite,(hop,left,right,hop^2)) && all(>(0),diff(x)) &&
        0<=minimum(x)<maximum(x)<=1 && norm(frame'*frame-I,Inf)<=1e-12 ||
        throw(ArgumentError("неверные контакты, координаты или рама БДД"))
    Q = copy(frame)
    sites = zeros(nz,2)
    sites[1,1] = sites[end,2] = 1.
    for a in eachcol(sites)
        b = a-Q*(Q'*a)
        b .-= Q*(Q'*b)
        norm(b)<=64eps(Float64)*nz || (Q = hcat(Q,normalize(b)))
    end
    size(Q,2)<=nz && norm(Q'*Q-I,Inf)<=1e-12 && norm(sites-Q*(Q'*sites))<=1e-11 ||
        error("потеря контакта в раме БДД")
    V = nullspace(transpose(Q))
    return (;Q,V,sites,r)
end

function _field_reduce(chain,basis,k,U,v,top)
    (;Q,V,sites,r) = basis
    H = SymTridiagonal(chain.diagonal[:,k]+U+v*(.5 .- chain.x),chain.links)
    # Полюса внутри запрошенной полосы остаются в решаемой части. Для
    # полюса вне полосы резольвента исключённого блока вычисляется явно.
    if isempty(V)
        d = Float64[]
    else
        d,B = eigen(Symmetric(V'*H*V))
        V = V*B
        p = searchsortedlast(d,top+sqrt(eps(Float64))*max(1.,abs(top)))
        if p>0
            Q = hcat(Q,view(V,:,1:p))
            d,V = d[p+1:end],V[:,p+1:end]
        end
    end
    T = zeros(ComplexF64,size(Q,2),r+2)
    for i in 1:r
        T[i,i] = 1.
    end
    T[:,r+1:r+2] .= Q'*sites
    return (;H,Q=complex.(Q),V=complex.(V),d,T,M=complex.(Q'*H*V),h=complex.(Q'*H*Q),r)
end

# У отдельного диапазона свои B и X, матрицы для обеих проекций и
# рабочая память LAPACK. Массивы никогда не привязаны к Threads.threadid().
function _field_chain_workspace(c,nkin)
    a,r,nz = size(c.Q,2),c.r,size(c.Q,1)
    mat(h,w) = Matrix{ComplexF64}(undef,h,w)
    B = similar(c.h)
    inverse = N._ProductionInverseWorkspace(a)
    base = (;B,inverse,X=mat(length(c.d),a),res=Vector{Float64}(undef,length(c.d)))
    isnothing(nkin) && return (;base...,right=mat(a,r+2))
    return (;base...,
        W=similar(c.Q),R=similar(c.Q),C=mat(nz,r),D=mat(r,r),F=mat(r+2,r+2),
        projected=mat(nz,r+2),left=mat(r+2,a),
        Y=mat(r+2,r+2),L=mat(r,r+2),G=mat(r,r),U=mat(nz,r+2),
        feeds=zeros(nkin,2),trial=Vector{ComplexF64}(undef,r))
end

function _field_inverse!(ws)
    # Сохраняем проверку конечности исходного пути lu!(B) до вызова LAPACK.
    LAPACK.chkfinite(ws.B)
    return N._production_inverse!(ws.B,ws.inverse)
end

function _field_marginal!(ws,c,z,σ)
    (;d,M,h,r) = c
    (;B,X,res) = ws
    B .= .-h
    for i in axes(B,1)
        B[i,i] += z
    end
    if !isempty(d)
        if isreal(z)
            @. res = 1. / (real(z)-d)
            X .= transpose(M) .* res
        else
            X .= transpose(M) ./ (z .- d)
        end
        mul!(B,M,X,-1.,1.)
    end
    isnothing(σ) || (view(B,1:r,1:r) .-= σ)
    return B,X
end

# У отдельной проверки вершины остаётся исходное прямое вычисление.
function _field_marginal(c,z,σ)
    (;Q,V,d,T,M,h,r) = c
    B = -h
    for i in axes(B,1)
        B[i,i] += z
    end
    if !isempty(d)
        X = transpose(M) ./ (z .- d)
        mul!(B,M,X,-1.,1.)
    else
        X = transpose(M)
    end
    isnothing(σ) || (view(B,1:r,1:r) .-= σ)
    return B,X
end

# При почти ортогональном источнике сумма слагаемых квадратичной формы
# может терять все разряды. След даёт оценку сверху для положительной A.
function _field_injection(v,A)
    f = real(dot(v,A,v))
    weight = sum(i->abs(real(A[i,i])),axes(A,1))
    abs(f)<64sqrt(eps(Float64))*weight*sum(abs2,v) || return f
    b = Complex{BigFloat}.(v)
    return Float64(real(dot(b,Complex{BigFloat}.(A),b)))
end

# Для левого и правого торцов в центр входят по одному скалярному
# запаздывающему источнику и по одной интенсивности каждой кинетики.
# У обеих строк одно и то же начало энергии и точный целый сдвиг.
function _field_feed_step!(tape,src,chain,G,q,side,trial,g,parts=nothing,m=0)
    r = size(G,2)-2
    i,j = r+side,r+3-side
    # Внешнему периоду достаточно двух строк торцов. У вершины кэш полный.
    ii,jj = size(G,1)-2+side,size(G,1)+1-side
    α = g*G[jj,i]/(1-G[ii,i]*g)
    if !isnothing(src)
        for l in 1:r
            trial[l] = conj(G[jj,l]+α*G[ii,l])
        end
        contact = abs2(G[jj,i]+α*G[ii,i])
        if !isnothing(parts)
            parts .*= contact*chain.hop^2
        end
        inside = 1<=q<=size(src.n,3)
        for p in 1:min(2,length(tape))
            f = 0.
            if inside
                A = p==1 ? src.n : src.p
                f = _field_injection(trial,view(A,:,:,q))
            end
            isnothing(parts) || (parts[m] += chain.hop^2*f)
            tape[p] = chain.hop^2*(contact*tape[p]+f)
            if length(tape)==4
                w = inside ? (p==1 ? src.fb[q] : src.f[q]) : 0.
                tape[p+2] = chain.hop^2*(contact*tape[p+2]+w*f)
            end
        end
    end
    return chain.hop^2*(G[jj,j]+α*G[ii,j])
end

function _field_feeds!(tape,src,chain,cache,a,stride,pad,side,trial,parts=nothing)
    g = complex(side==1 ? chain.left : chain.right)
    v = (2side-3)*stride
    offset = abs(stride)*(chain.periods÷2)
    fill!(tape,0.)
    isnothing(parts) || fill!(parts,0.)
    for m in chain.periods÷2:-1:1
        e = a+v*m
        G = view(cache,:,:,e+offset)
        g = _field_feed_step!(tape,src,chain,G,e-pad,side,trial,g,parts,m)
    end
    return g
end

# Первые r столбцов T — единичные, только два последних требуют
# умножения. Сохраняем исходную последовательность левой и правой проекций.
@views function _field_right!(out,A,T,r)
    out[:,1:r] .= A[:,1:r]
    mul!(out[:,r+1:r+2],A,T[:,r+1:r+2])
    return out
end

function _field_attach!(ws,T,r,tails)
    B = ws.B
    # При потере более восьми разрядов на масштабе периода оставляем
    # торцы в системе. Это тот же оператор B − T*Diagonal(tails)*Tᵀ.
    if maximum(abs2,tails) > 256^2*maximum(abs2,B)
        return _field_bordered!(B,T,r,tails)
    end
    for a in 1:2, j in axes(B,2), i in axes(B,1)
        B[i,j] -= tails[a]*T[i,r+a]*T[j,r+a]
    end
    _field_inverse!(ws)
    return B
end

# Симметричное дополнение Шура. Для малой связи масштабируем её
# строку и столбец, чтобы не делить на малое число. Нулевая связь
# даёт независимую единичную строку. Сопряжения на торцах нет.
function _field_bordered!(B,T,r,tails)
    n = size(B,1)
    A = zeros(ComplexF64,n+2,n+2)
    copyto!(view(A,1:n,1:n),B)
    for (a,t) in enumerate(tails)
        w = sqrt(min(abs(t),1.))
        A[n+a,n+a] = iszero(t) ? 1. : w^2/t
        for i in 1:n
            A[i,n+a] = A[n+a,i] = w*T[i,r+a]
        end
    end
    Z = inv(A)
    return copyto!(B,view(Z,1:n,1:n))
end

function _field_central!(ws,c,z,tails,diag,anti,σ,projected_only)
    (;B,X,R,C,D,F,projected,left,res) = ws
    (;Q,V,d,T,r) = c
    _field_attach!(ws,T,r,tails)
    @views begin
        left[1:r,:] .= B[1:r,:]
        mul!(left[r+1:r+2,:],transpose(T[:,r+1:r+2]),B)
    end
    _field_right!(F,left,T,r)
    projected_only && return F,nothing
    W = isempty(d) ? Q : ws.W
    if !isempty(d)
        mul!(W,V,X)
        W .+= Q
    end
    mul!(R,W,B)
    _field_right!(projected,R,T,r)
    # У производной кинетики нет выходных диагоналей и токов.
    isnothing(diag) && return F,projected
    fill!(diag,0.)
    @inbounds for j in axes(V,2)
        if isreal(z)
            for i in axes(R,1)
                diag[i] += V[i,j]^2*res[j]
            end
        else
            for i in axes(R,1)
                diag[i] += V[i,j]^2/(z-d[j])
            end
        end
    end
    @inbounds for j in axes(R,2), i in axes(R,1)
        diag[i] += R[i,j]*W[i,j]
    end
    # Только σ нарушает транспонированную симметрию. Скалярные торцы
    # и исключённые уровни симметричны. Вычисляем G−Gᵀ=GQ(σ−σᵀ)QᵀGᵀ
    # до вычитания двух больших вкладов на соседних ячейках.
    if isnothing(σ) || issymmetric(σ)
        fill!(anti,0.)
    else
        A = view(R,:,1:r)
        D .= σ .- transpose(σ)
        mul!(C,A,D)
        for i in eachindex(anti)
            u = zero(eltype(C))
            for j in axes(A,2)
                u += C[i,j]*A[i+1,j]
            end
            anti[i] = u
        end
    end
    return F,projected
end

# Сохраняем не только центральный блок G, но и профиль по ячейкам,
# потоки через каждую связь и две внешние грани. Строки 3 и 4 дают
# точные изменения при переносе доли между источниками без изменения Γ.
function _field_populate!(ws,kin,src,F,W,tails,feeds,pad,e,k,tap)
    (;Y,L,G,U) = ws
    r = size(F,1)-2
    q = e-pad
    g = view(F,1:r,:)
    for channel in eachindex(kin)
        out = kin[channel]
        p = mod1(channel,2)
        fill!(Y,0.)
        if 1<=q<=size(src.n,3)
            part = p==1 ? src.n : src.p
            w = channel<=2 ? 1. : p==1 ? src.fb[q] : src.f[q]
            view(Y,1:r,1:r) .= w .* view(part,:,:,q)
        end
        for side in 1:2
            Y[r+side,r+side] = feeds[channel,side]
        end
        mul!(L,g,Y)
        mul!(G,L,g')
        view(out.green,:,:,e,k) .= .5 .* (G .+ G')
        isnothing(W) && continue
        nz = size(W,1)
        occ = view(out.density,:,e,k)
        flux = view(out.flow,:,e,k)
        mul!(U,W,Y)
        if channel==1 && hasproperty(src,:cells) && 1<=q<=size(src.n,3)
            _bdd_cell_source!(src,ws,W,g,U,q)
        end
        isnothing(tap) || _field_window_kinetics!(tap,U,g,e,k,channel)
        for i in 1:nz
            occ[i] = real(dot(view(W,i,:),view(U,i,:)))
            i<nz && (flux[i+1] = imag(dot(view(W,i+1,:),view(U,i,:))))
        end
        for side in 1:2
            i = side==1 ? 1 : nz
            flux[side==1 ? 1 : nz+1] =
                imag(conj(tails[side])*occ[i]+feeds[channel,side]*F[r+side,r+side])
        end
    end
end

# Первый проход готовит ровно один набор торцов на каждое кольцо,
# включая сдвинутые края. Второй читает его после завершения всех диапазонов.
# При nk < workers несколько исполнителей получают разные энергии одного
# кольца. У диапазона своя рабочая память, у результата один писатель.
function _field_chain_ranges!(out,chain,basis,z,S,U,step,stride,pad,workers,sources,transfer=nothing; shared_contacts=false)
    r,nk,m = basis.r,size(S,4),length(z)
    offset = abs(stride)*(chain.periods÷2)
    span = m+2offset
    slots = _matsubara_resolvent_workers(workers,nk*m)
    top = real(last(z))+offset*step
    cells = [_field_reduce(chain,basis,k,U,step*stride,top) for k in 1:nk]
    contacts = Array{ComplexF64}(undef,2,r+2,span,nk)
    nkin = isnothing(transfer) ? length(out.kinetics) : 2
    shared_contacts && !isnothing(transfer) && iszero(stride) &&
        throw(ArgumentError("перенос по классам требует ненулевого сдвига"))
    for cached in (false,true)
        shared = cached && shared_contacts && stride!=0 ?
            _field_shared_contacts(chain,contacts,m,stride,pad,sources,nkin,slots,
                isnothing(transfer) ? nothing : transfer.fraction) : nothing
        width = cached ? m : span
        N._production_worker_ranges!(nk*width,slots;nested=true) do slot,lo,hi
            for k in cld(lo,width):cld(hi,width)
                start = max(1,lo-(k-1)*width)
                stop = min(width,hi-(k-1)*width)
                c = cells[k]
                cache = view(contacts,:,:,:,k)
                if !cached
                    ws = _field_chain_workspace(c,nothing)
                    _field_chain_cache!(ws,c,cache,z,S,k,pad,step,offset,start:stop,
                        nkin>0 && stride!=0 ? chain.frame : nothing)
                else
                    ws = _field_chain_workspace(c,nkin)
                    src = isnothing(sources) ? nothing :
                        (;n=view(sources.n,:,:,:,k),p=view(sources.p,:,:,:,k),sources.f,sources.fb)
                    if hasproperty(sources,:cells)
                        src = (;src...,cells=view(sources.cells,:,k,slot),
                            sigma=view(S,:,:,:,k),Q=c.Q)
                    end
                    _field_chain_values!(ws,c,cache,chain,z,S,k,pad,stride,start:stop,out,src,transfer,shared)
                end
            end
        end
    end
    return nothing
end

# При слабой передаче сквозь период вычитание модальных вкладов
# портит как саму передачу, так и почти ортогональную ей инжекцию.
# Берём две строки в физических координатах, без сопряжения.
function _field_physical_contacts!(rows,H,Q,z,σ)
    A = z*I-complex.(Matrix(H))
    isnothing(σ) || (A .-= Q*σ*transpose(Q))
    sites = zeros(ComplexF64,size(Q,1),2)
    sites[1,1] = sites[end,2] = 1.
    y = transpose(A) \ sites
    r = size(Q,2)
    mul!(view(rows,:,1:r),transpose(y),Q)
    @views rows[:,r+1] .= y[1,:]
    @views rows[:,r+2] .= y[end,:]
    return rows
end

function _field_chain_cache!(ws,c,cache,z,S,k,pad,step,offset,rows,frame=nothing)
    (;B,right) = ws
    for l in rows
        e = l-offset
        σ = 1<=e-pad<=size(S,3) ? view(S,:,:,e-pad,k) : nothing
        t = 1<=e<=length(z) ? z[e] : first(z)+(e-1)*step
        _field_marginal!(ws,c,t,σ)
        _field_inverse!(ws)
        _field_right!(right,B,c.T,c.r)
        rows2 = view(cache,:,:,l)
        mul!(rows2,transpose(view(c.T,:,c.r+1:c.r+2)),right)
        if !isnothing(frame)
            i,j = c.r+1,c.r+2
            if min(abs(rows2[1,j]),abs(rows2[2,i])) <
                    64sqrt(eps(Float64))*max(abs(rows2[1,i]),abs(rows2[2,j]))
                _field_physical_contacts!(rows2,c.H,frame,t,σ)
            end
        end
    end
end

function _field_chain_values!(ws,c,cache,chain,z,S,k,pad,stride,rows,out,src,transfer,shared=nothing)
    (;feeds,trial) = ws
    projected_only = isnothing(transfer) && isnothing(out.diagonal)
    full = isnothing(transfer) && !projected_only
    for e in rows
        if isnothing(shared)
            tails = ntuple(a->_field_feeds!(view(feeds,:,a),src,chain,cache,e,stride,pad,a,trial,
                isnothing(transfer) ? nothing : view(transfer.fraction,:,a,e,k)),2)
        else
            tails = (shared.tails[1,e,k],shared.tails[2,e,k])
            copyto!(feeds,view(shared.feeds,:,:,e,k))
        end
        σ = 1<=e-pad<=size(S,3) ? view(S,:,:,e-pad,k) : nothing
        _field_marginal!(ws,c,z[e],σ)
        diag = full ? view(out.diagonal,:,e,k) : nothing
        anti = full ? view(out.anti,:,e,k) : nothing
        F,W = _field_central!(ws,c,z[e],tails,diag,anti,σ,projected_only)
        if !isnothing(transfer)
            _field_directions!(ws,transfer,src,F,W,feeds,pad,e,k)
            continue
        end
        isnothing(out.tap) || _field_window_resolvent!(out.tap,F,c.r,e,k)
        view(out.green,:,:,e,k) .= view(F,1:c.r,1:c.r)
        isempty(out.kinetics) || _field_populate!(ws,out.kinetics,src,F,W,tails,feeds,pad,e,k,out.tap)
    end
    return nothing
end

# Для полной верхней линии длина массива Σ совпадает с длиной кэша
# торцов. Его индекс l=e+offset покрывает и оба последних обращения.
function _field_upper_span(m,stride,periods)
    return Base.checked_add(m,Base.checked_mul(abs(stride),periods-1))
end

function _field_chain(chain,basis,z,S,U,step,stride,workers;
        sources=nothing,fit=false,projected_only=false,monitor=false,shared_contacts=false,
        complete_upper=false)
    r,nz,nk,m,n = basis.r,size(chain.frame,1),size(chain.diagonal,2),length(z),size(S,3)
    complete_upper isa Bool || throw(ArgumentError("неверный режим верхней линии"))
    iseven(m-n) && m>0 && n>0 && (complete_upper || m>=n) && length(U)==nz && size(S)==(r,r,n,nk) ||
        throw(DimensionMismatch("несогласованные матрицы периода БДД"))
    tol = 128eps(Float64)*max(1.,maximum(abs,z))
    stride isa Int && -m<=stride<=m && isfinite(step) && step>0 &&
        all(isfinite,U) && all(isfinite,z) && imag(first(z))>=0 &&
        all(x->abs(x-step)<=tol,diff(z)) ||
        throw(ArgumentError("неверная сдвинутая сетка БДД"))
    shared_contacts isa Bool && !(shared_contacts && stride!=0 && monitor) ||
        throw(ArgumentError("неверный режим общих границ БДД"))
    if complete_upper
        n==_field_upper_span(m,stride,chain.periods) ||
            throw(DimensionMismatch("полная верхняя линия должна покрывать кэш торцов"))
        y = imag(first(z))
        y>0 && all(t->imag(t)==y,z) && isnothing(sources) && !fit && !monitor &&
            all(isfinite,S) || throw(ArgumentError("требуется верхняя линия без источников"))
    end
    # Отрицательный pad допустим только без источников, когда l=e-pad.
    pad = (m-n)÷2
    nkin = isnothing(sources) ? 0 : fit ? 4 : 2
    if nkin>0
        all(isreal,z) && size(sources.n)==size(S)==size(sources.p) &&
            length(sources.f)==n==length(sources.fb) ||
            throw(DimensionMismatch("источники кинетики на вещественной оси"))
    end
    # При подготовке нулевой линии и проверке r_K используются только
    # матрицы в раме. В основных проходах обязательны все локальные поля.
    local_output(T,n) = projected_only ? nothing : Array{T}(undef,n,m,nk)
    valid(A) = isnothing(A) || all(isfinite,A)
    kin = ntuple(nkin) do a
        (;green=Array{ComplexF64}(undef,r,r,m,nk),density=local_output(Float64,nz),
            flow=local_output(Float64,nz+1))
    end
    monitor && projected_only && throw(ArgumentError("для строк контакта нужен полный проход"))
    tap = monitor ? _field_window_tap(r,m,nk,nkin) : nothing
    out = (;tap,green=Array{ComplexF64}(undef,r,r,m,nk),diagonal=local_output(ComplexF64,nz),
        anti=local_output(ComplexF64,nz-1),kinetics=kin)
    _field_chain_ranges!(out,chain,basis,z,S,U,step,stride,pad,workers,sources;shared_contacts)
    all(isfinite,out.green) && valid(out.diagonal) && valid(out.anti) &&
        all(x->all(isfinite,x.green) && valid(x.density) && valid(x.flow),kin) ||
        error("нечисловая подстановка цепи БДД")
    return out
end
