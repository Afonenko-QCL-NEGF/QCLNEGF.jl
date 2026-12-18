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
    return (;Q=complex.(Q),V=complex.(V),d,T,M=complex.(Q'*H*V),h=complex.(Q'*H*Q),r)
end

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

# Для левого и правого торцов в центр входят по одному скалярному
# запаздывающему источнику и по одной интенсивности каждой кинетики.
# У обеих строк одно и то же начало энергии и точный целый сдвиг.
function _field_feeds!(tape,src,chain,cache,a,stride,pad,side,trial,parts=nothing)
    r = size(cache,1)-2
    i,j = r+side,r+3-side
    g = complex(side==1 ? chain.left : chain.right)
    v = (2side-3)*stride
    offset = abs(stride)*(chain.periods÷2)
    fill!(tape,0.)
    isnothing(parts) || fill!(parts,0.)
    for m in chain.periods÷2:-1:1
        e = a+v*m
        G = view(cache,:,:,e+offset)
        α = g*G[j,i]/(1-G[i,i]*g)
        if !isnothing(src)
            for l in 1:r
                trial[l] = conj(G[j,l]+α*G[i,l])
            end
            contact = abs2(G[j,i]+α*G[i,i])
            if !isnothing(parts)
                parts .*= contact*chain.hop^2
            end
            q = e-pad
            inside = 1<=q<=size(src.n,3)
            for p in 1:2
                f = 0.
                if inside
                    A = p==1 ? src.n : src.p
                    f = real(dot(trial,view(A,:,:,q),trial))
                end
                isnothing(parts) || (parts[m] += chain.hop^2*f)
                tape[p] = chain.hop^2*(contact*tape[p]+f)
                if length(tape)==4
                    w = inside ? (p==1 ? src.fb[q] : src.f[q]) : 0.
                    tape[p+2] = chain.hop^2*(contact*tape[p+2]+w*f)
                end
            end
        end
        g = chain.hop^2*(G[j,j]+α*G[i,j])
    end
    return g
end

function _field_central!(c,B,X,z,tails,diag,anti,σ)
    (;Q,V,d,T,r) = c
    for a in 1:2, j in axes(B,2), i in axes(B,1)
        B[i,j] -= tails[a]*T[i,r+a]*T[j,r+a]
    end
    F = LinearAlgebra.inv!(lu!(B))
    W = isempty(d) ? Q : Q+V*X
    R = W*F
    for i in axes(R,1)
        s = zero(ComplexF64)
        for j in axes(V,2)
            s += V[i,j]^2/(z-d[j])
        end
        for j in axes(R,2)
            s += R[i,j]*W[i,j]
        end
        diag[i] = s
    end
    # Только σ нарушает транспонированную симметрию. Скалярные торцы
    # и исключённые уровни симметричны. Вычисляем G−Gᵀ=GQ(σ−σᵀ)QᵀGᵀ
    # до вычитания двух больших вкладов на соседних ячейках.
    if isnothing(σ) || issymmetric(σ)
        fill!(anti,0.)
    else
        A = view(R,:,1:r)
        C = A*(σ-transpose(σ))
        for i in eachindex(anti)
            u = zero(eltype(C))
            for j in axes(A,2)
                u += C[i,j]*A[i+1,j]
            end
            anti[i] = u
        end
    end
    return transpose(T)*F*T,R*T
end

# Сохраняем не только центральный блок G, но и профиль по ячейкам,
# потоки через каждую связь и две внешние грани. Строки 3 и 4 дают
# точные изменения при переносе доли между источниками без изменения Γ.
function _field_populate!(kin,src,F,W,tails,feeds,pad,e,k)
    r,nz = size(F,1)-2,size(W,1)
    q = e-pad
    g = view(F,1:r,:)
    for channel in eachindex(kin)
        out = kin[channel]
        p = mod1(channel,2)
        Y = zeros(ComplexF64,r+2,r+2)
        if 1<=q<=size(src.n,3)
            part = p==1 ? src.n : src.p
            w = channel<=2 ? 1. : p==1 ? src.fb[q] : src.f[q]
            view(Y,1:r,1:r) .= w .* view(part,:,:,q)
        end
        for side in 1:2
            Y[r+side,r+side] = feeds[channel,side]
        end
        G = g*Y*g'
        view(out.green,:,:,e,k) .= .5 .* (G .+ G')
        occ = view(out.density,:,e,k)
        flux = view(out.flow,:,e,k)
        U = W*Y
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

function _field_chain_ring!(out,chain,basis,z,S,U,k,pad,step,stride,src,transfer=nothing)
    r,m = basis.r,length(z)
    offset = abs(stride)*(chain.periods÷2)
    c = _field_reduce(chain,basis,k,U,step*stride,real(last(z))+offset*step)
    cache = Array{ComplexF64}(undef,r+2,r+2,m+2offset)
    function cell(e)
        σ = 1<=e-pad<=size(S,3) ? view(S,:,:,e-pad,k) : nothing
        t = 1<=e<=m ? z[e] : first(z)+(e-1)*step
        return _field_marginal(c,t,σ)
    end
    for e in 1-offset:m+offset
        B,_ = cell(e)
        Y = LinearAlgebra.inv!(lu!(B))
        mul!(view(cache,:,:,e+offset),transpose(c.T),Y*c.T)
    end
    kin = out.kinetics
    feeds = zeros(isnothing(transfer) ? length(kin) : 2,2)
    trial = Vector{ComplexF64}(undef,r)
    for e in 1:m
        tails = ntuple(a->_field_feeds!(view(feeds,:,a),src,chain,cache,e,stride,pad,a,trial,
            isnothing(transfer) ? nothing : view(transfer.fraction,:,a,e,k)),2)
        B,X = cell(e)
        σ = 1<=e-pad<=size(S,3) ? view(S,:,:,e-pad,k) : nothing
        F,W = _field_central!(c,B,X,z[e],tails,view(out.diagonal,:,e,k),view(out.anti,:,e,k),σ)
        if !isnothing(transfer)
            _field_directions!(transfer,src,F,W,feeds,pad,e,k)
            continue
        end
        view(out.green,:,:,e,k) .= view(F,1:r,1:r)
        isempty(kin) || _field_populate!(kin,src,F,W,tails,feeds,pad,e,k)
    end
    return nothing
end

function _field_chain(chain,basis,z,S,U,step,stride,workers; sources=nothing,fit=false)
    r,nz,nk,m,n = basis.r,size(chain.frame,1),size(chain.diagonal,2),length(z),size(S,3)
    iseven(m-n) && m>=n>0 && length(U)==nz && size(S)==(r,r,n,nk) ||
        throw(DimensionMismatch("несогласованные матрицы периода БДД"))
    tol = 128eps(Float64)*max(1.,maximum(abs,z))
    stride isa Int && -m<=stride<=m && isfinite(step) && step>0 &&
        all(isfinite,U) && all(isfinite,z) && imag(first(z))>=0 &&
        all(x->abs(x-step)<=tol,diff(z)) ||
        throw(ArgumentError("неверная сдвинутая сетка БДД"))
    pad = (m-n)÷2
    nkin = isnothing(sources) ? 0 : fit ? 4 : 2
    if nkin>0
        all(isreal,z) && size(sources.n)==size(S)==size(sources.p) &&
            length(sources.f)==n==length(sources.fb) ||
            throw(DimensionMismatch("источники кинетики на вещественной оси"))
    end
    kin = ntuple(nkin) do a
        (;green=Array{ComplexF64}(undef,r,r,m,nk),density=zeros(nz,m,nk),
            flow=zeros(nz+1,m,nk))
    end
    out = (;green=Array{ComplexF64}(undef,r,r,m,nk),diagonal=zeros(ComplexF64,nz,m,nk),
        anti=zeros(ComplexF64,nz-1,m,nk),kinetics=kin)
    N._production_worker_ranges!(nk,_matsubara_resolvent_workers(workers,nk);nested=true) do _,lo,hi
        for k in lo:hi
            local_src = nkin==0 ? nothing : (;n=view(sources.n,:,:,:,k),p=view(sources.p,:,:,:,k),
                sources.f,sources.fb)
            _field_chain_ring!(out,chain,basis,z,S,U,k,pad,step,stride,local_src)
        end
    end
    all(isfinite,out.green) && all(isfinite,out.diagonal) &&
        all(x->all(isfinite,x.green) && all(isfinite,x.density) && all(isfinite,x.flow),kin) ||
        error("нечисловая подстановка цепи БДД")
    return out
end
