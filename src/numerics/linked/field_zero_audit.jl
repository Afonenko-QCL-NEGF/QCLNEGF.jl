# Нуль БДД. Сохраняем обе рассчитанные кинетики. Ширина каждого канала
# берётся из скачка R, до сложения LA₀, примеси и сплава в контурном плане.
# Вне центральной полосы при V=0 нет инжекций и обе кромки свободны от Γ.
_zero_rel(a,b) = norm(a-b)/max(norm(a),norm(b),floatmin(Float64))
_zero_jump(a) = -imag.(a .+ transpose(a))

function _zero_psd(x)
    d = eigvals(Hermitian(x))
    return first(d)/max(maximum(abs,d),floatmin(Float64))
end

function _zero_metrics(n,p,a,f,fb)
    kms = norm(fb .* n .- f .* p)/max(norm(n)+norm(p),floatmin(Float64))
    return (kms,_zero_rel(n,f .* a),_zero_rel(p,fb .* a),_zero_rel(n+p,a),
            min(_zero_psd(n),_zero_psd(p),_zero_psd(a)))
end

# Обе матрицы scratch принадлежат завершённой _field_map. На один элемент
# треугольника берём L и P целиком, A вещественна по взаимности при V=0.
function _zero_storage(ctx,data,fresh)
    (;op,w,scatter) = ctx
    (;G,S,L,P) = data
    r,_,n,nk = size(G)
    nz = size(op.frame,1)
    ng = length(scatter.shifts)
    count = nz*(nz+1)÷2
    inputs = (G,S,L,P,fresh.n,fresh.p)
    if hasproperty(data,:spectrum) && !isnothing(data.spectrum)
        inputs = (inputs...,data.spectrum.A,data.spectrum.gamma)
    end
    w.stride==0 && ctx.workers>0 && n>0 && r>0 && nk>0 ||
        throw(ArgumentError("проверка KMS требует непустого нуля БДД"))
    all(x->size(x)==(r,r,n,nk),inputs) && size(op.frame)==(nz,r) &&
        size(op.covariance)==(nz,nz,ng+1,nk*(nk+1)÷2) &&
        size(op.interfaces)==(nk,nk) && size(op.probes,2)==r &&
        length(op.wk)==nk && length(op.alloy)==nz ||
        throw(DimensionMismatch("матрицы и вершины нуля БДД"))
    ng>=2 && length(scatter.t)==length(op.shifts)==ng && first(scatter.shifts)==0 &&
        all(>=(0),scatter.shifts) && w.step>0 &&
        isapprox(w.step .* scatter.shifts,op.shifts;rtol=1e-12) ||
        throw(ArgumentError("сдвиги KMS не совпадают с фононами"))
    pad = maximum(scatter.shifts)
    w.centre==(pad+1:pad+n) && length(w.f)==length(w.fb)==n+2pad ||
        throw(DimensionMismatch("неверный запас для KMS"))
    X,Y = scatter.work,scatter.odd
    size(X)==size(Y) && size(X)[2:end]==(nk,count) &&
        X isa Array{ComplexF64,3} && Y isa Array{ComplexF64,3} ||
        throw(DimensionMismatch("неверные рабочие массивы KMS"))
    !Base.mightalias(X,Y) && all(a->!Base.mightalias(X,a) && !Base.mightalias(Y,a),inputs) ||
        throw(ArgumentError("перекрытие рабочих матриц KMS"))
    capacity = min(n,2size(X,1)÷3)
    tile = capacity==n ? n : capacity-2pad
    tile>0 || throw(ArgumentError("недостаточно рабочей памяти для одной полосы KMS"))
    m = count*nk*capacity
    basis = (count,nk,capacity)
    l = reshape(view(vec(X),1:m),basis)
    p = reshape(view(vec(Y),1:m),basis)
    a = reshape(view(reinterpret(Float64,vec(X)),2m+1:3m),basis)
    return (;l,p,a,pad,tile)
end

@views function _zero_lift!(buf,data,op,lo,hi,workers)
    Q = op.frame
    nz,r = size(Q)
    nk = length(op.wk)
    N._production_worker_ranges!(nk,min(workers,nk);nested=true) do _,first,last
        tmp = zeros(ComplexF64,nz,r)
        M = zeros(ComplexF64,nz,nz)
        for k in first:last, e in lo:hi
            j = e-lo+1
            for (g,y) in ((data.L,buf.l),(data.P,buf.p))
                mul!(tmp,Q,g[:,:,e,k])
                mul!(M,tmp,transpose(Q))
                u = 0
                for b in 1:nz, a in 1:b
                    u += 1
                    y[u,k,j] = .5*(M[a,b]+conj(M[b,a]))
                end
            end
            direct = isnothing(data.spectrum)
            X = direct ? data.G : data.spectrum.A
            mul!(tmp,Q,X[:,:,e,k])
            mul!(M,tmp,transpose(Q))
            u = 0
            for b in 1:nz, a in 1:b
                u += 1
                buf.a[u,k,j] = direct ? -imag(M[a,b]+M[b,a]) :
                    .5real(M[a,b]+M[b,a])
            end
        end
    end
end

# Одна встречная пара с независимыми весами n, p и Γ. Окраины за окном
# эквивалентны нулевым блокам только в нуле с реальными внешними стенками.
function _zero_pair!(out,buf,C,z,k,j,wn,wp,wa)
    t = 0
    @inbounds for b in 1:z
        @simd for a in 1:b
            i = t+a
            v = C[a,b]
            out[i,1] += (wn*v)*buf.l[i,k,j]
            out[i,2] += (wp*v)*buf.p[i,k,j]
            out[i,3] += (wa*v)*buf.a[i,k,j]
        end
        t += b
    end
end

@views function _zero_routes!(packed,ctx,buf,e,ko,lo)
    (;op,w,scatter) = ctx
    B = get(op,:interface_covariance,nothing)
    nz = size(op.frame,1)
    ng = length(scatter.shifts)
    n = length(w.centre)
    fill!(packed,0.)
    for k in eachindex(op.wk)
        pair = _la_pair(k,ko)
        weight = op.wk[k]
        for g in 1:ng+1
            c = g==ng+1 ? 3 : g==ng ? 1 : 2
            C = op.covariance[:,:,g,pair]
            d = g==ng+1 ? 0 : scatter.shifts[g]
            block = packed[:,:,c]
            if iszero(d)
                _zero_pair!(block,buf,C,nz,k,e-lo+1,weight,weight,weight)
            else
                for s in (-1,1)
                    j = e+s*d
                    1<=j<=n || continue
                    u = s*scatter.t[g]
                    wn = weight*(.5+.5u)
                    wp = weight*(.5-.5u)
                    wa = weight*(.5+u*(w.f[j+buf.pad]-.5))
                    _zero_pair!(block,buf,C,nz,k,j-lo+1,wn,wp,wa)
                end
            end
        end
        if !isnothing(B)
            a = weight*op.interfaces[k,ko]
            _zero_pair!(packed[:,:,4],buf,B,nz,k,e-lo+1,a,a,a)
        end
        for b in 1:nz
            l = b*(b+1)÷2
            a = weight*op.alloy[b]
            packed[l,1,5] += a*buf.l[l,k,e-lo+1]
            packed[l,2,5] += a*buf.p[l,k,e-lo+1]
            packed[l,3,5] += a*buf.a[l,k,e-lo+1]
        end
    end
end

@views function _zero_lower!(parts,packed,op,data,e,k,B,T)
    Q = op.frame
    nz,r = size(Q)
    spatial = isnothing(get(op,:interface_covariance,nothing)) ? (1,2,3,5) : (1,2,3,4,5)
    for c in spatial, l in 1:3
        t = 0
        for j in 1:nz, i in 1:j
            t += 1
            B[i,j] = packed[t,l,c]
            B[j,i] = conj(packed[t,l,c])
        end
        mul!(T,B,Q)
        mul!(parts[:,:,l,c],transpose(Q),T)
    end
    if isnothing(get(op,:interface_covariance,nothing))
        parts[:,:,:,4] .= 0
    end
    for v in eachrow(op.probes), h in eachindex(op.wk)
        w = op.wk[h]*op.interfaces[h,k]
        x = w*real(dot(v,data.L[:,:,e,h],v))
        y = w*real(dot(v,data.P[:,:,e,h],v))
        a = isnothing(data.spectrum) ? -2w*imag(dot(v,data.G[:,:,e,h],v)) :
            w*real(dot(v,data.spectrum.A[:,:,e,h],v))
        for j in 1:r, i in 1:r
            m = v[i]*v[j]
            parts[i,j,1,4] += x*m
            parts[i,j,2,4] += y*m
            parts[i,j,3,4] += a*m
        end
    end
    for c in 1:5,l in 1:3,j in 1:r,i in 1:j
        u = .5*(parts[i,j,l,c]+conj(parts[j,i,l,c]))
        parts[i,j,l,c] = u
        parts[j,i,l,c] = conj(u)
    end
end

function _zero_audit_failures(q)
    out = Symbol[]
    q.reciprocity<=1e-10 || push!(out,:reciprocity)
    q.split_error<=1e-10 || push!(out,:split_error)
    maximum(q.channel_kms)<=1e-10 || push!(out,:channel_kms)
    q.fA<=1e-8 || push!(out,:fA)
    q.fbA<=1e-8 || push!(out,:fbA)
    maximum(q.channel_fA)<=1e-8 || push!(out,:channel_fA)
    maximum(q.channel_fbA)<=1e-8 || push!(out,:channel_fbA)
    maximum(q.channel_identity)<=1e-8 || push!(out,:channel_identity)
    q.minimum_psd>=-1e-10 || push!(out,:spectral_psd)
    minimum(q.channel_minimum_psd)>=-1e-10 || push!(out,:channel_psd)
    return out
end

function _zero_report(v,q)
    reciprocity,fA,fbA,minimum_psd,split_error = v
    channel_kms,channel_fA,channel_fbA,channel_identity,channel_minimum_psd = collect(eachrow(q))
    all(isfinite,v) && all(isfinite,q) || error("нечисловая проверка KMS")
    row = (;reciprocity,fA,fbA,minimum_psd,split_error,
        channel_kms=collect(channel_kms),channel_fA=collect(channel_fA),
        channel_fbA=collect(channel_fbA),channel_identity=collect(channel_identity),
        channel_minimum_psd=collect(channel_minimum_psd))
    return (;passed=isempty(_zero_audit_failures(row)),row...)
end

@views function _field_zero_audit(ctx,state;spectrum=nothing)
    data = (;state.data...,spectrum)
    fresh = state.fresh
    (;op,w,workers) = ctx
    (;G,S,L,P) = data
    buf = _zero_storage(ctx,data,fresh)
    r,_,n,nk = size(G)
    nz = size(op.frame,1)
    slots = min(workers,nk)
    values = zeros(5,slots)
    channels = zeros(5,5,slots)
    values[4,:] .= Inf
    channels[5,:,:] .= Inf
    for start in 1:buf.tile:n
        stop = min(n,start+buf.tile-1)
        lo,hi = max(1,start-buf.pad),min(n,stop+buf.pad)
        _zero_lift!(buf,data,op,lo,hi,slots)
        N._production_worker_ranges!(nk,slots;nested=true) do slot,first,last
            local v,q
            v,q = values[:,slot],channels[:,:,slot]
            packed = zeros(ComplexF64,size(buf.a,1),3,5)
            parts = zeros(ComplexF64,r,r,3,5)
            B,T = zeros(ComplexF64,nz,nz),zeros(ComplexF64,nz,r)
            for k in first:last, e in start:stop
                f,fb = w.f[e+buf.pad],w.fb[e+buf.pad]
                g,s = G[:,:,e,k],S[:,:,e,k]
                a = isnothing(spectrum) ? _zero_jump(g) : spectrum.A[:,:,e,k]
                gamma = isnothing(spectrum) ? _zero_jump(s) : spectrum.gamma[:,:,e,k]
                v[1] = max(v[1],_zero_rel(g,transpose(g)),_zero_rel(s,transpose(s)))
                v[2] = max(v[2],_zero_rel(L[:,:,e,k],f .* a))
                v[3] = max(v[3],_zero_rel(P[:,:,e,k],fb .* a))
                v[4] = min(v[4],_zero_psd(a),_zero_psd(gamma))
                _zero_routes!(packed,ctx,buf,e,k,lo)
                _zero_lower!(parts,packed,op,data,e,k,B,T)
                for c in 1:5
                    metrics = _zero_metrics(parts[:,:,1,c],parts[:,:,2,c],parts[:,:,3,c],f,fb)
                    for j in 1:4
                        q[j,c] = max(q[j,c],metrics[j])
                    end
                    q[5,c] = min(q[5,c],metrics[5])
                end
                for (j,F) in ((1,fresh.n),(2,fresh.p))
                    total = dropdims(sum(parts[:,:,j,:];dims=3);dims=3)
                    v[5] = max(v[5],_zero_rel(total,F[:,:,e,k]))
                end
            end
        end
    end
    v = vec(maximum(values;dims=2))
    q = dropdims(maximum(channels;dims=3);dims=3)
    v[4] = minimum(values[4,:])
    q[5,:] .= vec(minimum(channels[5,:,:];dims=2))
    return _zero_report(v,q)
end
