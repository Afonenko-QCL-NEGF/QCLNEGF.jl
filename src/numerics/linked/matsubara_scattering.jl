# На мнимой оси в вещественном базисе обе части G комплексно-симметричной
# задачи симметричны по пространственным индексам. Упаковка эрмитовых
# матриц с вещественной оси потеряла бы в частности мнимую диагональ.

function _matsubara_covariance!(dest,block,strength)
    all(isfinite,block) || throw(ArgumentError("Неконечная ковариация рассеяния"))
    scale = maximum(abs,block)
    tol = 128eps(Float64)*scale
    @inbounds for j in axes(block,2), i in axes(block,1)
        u,v = block[i,j],block[j,i]
        abs(imag(u))<=tol && abs(u-v)<=tol ||
            throw(ArgumentError("Нужны вещественные симметричные ковариации рассеяния"))
        dest[i,j] = strength*(real(u)+real(v))/2
    end
    all(isfinite,dest) && eigmin(Symmetric(dest)) >= -1e-10*norm(dest) ||
        throw(ArgumentError("Ковариация рассеяния не является положительно полуопределённой"))
    return nothing
end

# Неупорядоченная пара колец хранится один раз. Веса внутреннего кольца
# входят позже. Размеры по группам — LA₀, LA₁,…, LAₘ, LO, примеси.
@views function _matsubara_kernels(p)
    v = p.v
    la = v.la
    nz,nk = p.nz,p.nk
    n = length(la.emission)
    cov = Array{Float64}(undef,nz,nz,n+2,nk*(nk+1)÷2)
    for ko in 1:nk, ki in 1:ko
        pair = _la_pair(ki,ko)
        for a in 1:n
            _matsubara_covariance!(cov[:,:,a,pair],la.covariance[:,:,a,pair],
                la.emission[a]+la.absorption[a])
        end
        for (a,c,strength) in ((n+1,v.lo_covariance,1+2v.bose),(n+2,v.impurity_covariance,1.))
            c[:,:,ki,ko]==c[:,:,ko,ki] ||
                throw(ArgumentError("Нарушена взаимность ковариации по кольцам"))
            _matsubara_covariance!(cov[:,:,a,pair],c[:,:,ki,ko],strength)
        end
    end
    return cov
end

# Выбираем только реальные акустические группы, без экстраполяции энергии.
# Положительные сдвиги имеют номера 2…length(shifts)−1 в обеих картах.
@views function _matsubara_basis(t,kT,shifts)
    groups = collect(2:length(shifts)-1)
    n = length(groups)
    n>2 || return nothing
    x,y = t.samples,t.dest_omega./kT
    lines = Array{Float64}(undef,length(y),length(x),2,n)
    flat = reshape(lines,:,n)
    function evaluate!(indices)
        for (i,m) in enumerate(indices)
            _matsubara_response!(lines[:,:,1,i],lines[:,:,2,i],x,y,shifts[m]/kT)
        end
    end
    evaluate!(groups)
    pivot = qr!(flat,ColumnNorm())
    ids,R = groups[pivot.p],copy(pivot.R)
    # Повторный расчёт этих скаляров позволяет переиспользовать место QR.
    evaluate!(ids)
    tmp = Vector{Float64}(undef,size(flat,1))
    for d in 2:n-1
        iszero(R[d,d]) && return nothing
        coef = UpperTriangular(R[1:d,1:d]) \ R[1:d,d+1:end]
        gap = 0.
        for j in axes(coef,2)
            mul!(tmp,flat[:,1:d],coef[:,j])
            @inbounds for i in eachindex(tmp)
                gap = max(gap,abs(tmp[i]-flat[i,d+j]))
            end
            gap<1.5e-14 || break
        end
        gap<1.5e-14 && return (;selected=ids[1:d],omitted=ids[d+1:end],coef,gap)
    end
    return nothing
end

function _matsubara_remainder(T,fit)
    a,b,n = size(T)
    A = reshape(T,a*b,n)
    remainder = A[:,fit.omitted]
    mul!(remainder,A[:,fit.selected],fit.coef,-1.,1.)
    return reshape(remainder,a,b,:)
end

@views function _matsubara_compression(t,kT,shifts,cov,Q,wk)
    fit = _matsubara_basis(t,kT,shifts)
    isnothing(fit) && return nothing
    (;selected,omitted,coef,gap) = fit
    z,_,g,pairs = size(cov)
    d = length(selected)
    weights = zeros(g,d)
    for (j,m) in enumerate(selected)
        weights[m,j] = 1.
    end
    weights[omitted,:] .= transpose(coef)
    reduced = Array{Float64}(undef,z,z,d,pairs)
    for b in 1:pairs
        mul!(reshape(reduced[:,:,:,b],z*z,d),reshape(cov[:,:,:,b],z*z,g),weights)
    end
    # В точной арифметике ‖Qᵀ(C ∘ QXQᵀ)Q‖F ≤ ‖Q‖₂⁴ max|C| ‖X‖F.
    scale = opnorm(Q)^4
    gain = [scale*wk[i]*maximum(abs,cov[:,:,m,_la_pair(i,j)])
        for j in eachindex(wk), i in eachindex(wk), m in omitted]
    errors = (_matsubara_remainder(t.realmap,fit),_matsubara_remainder(t.imagmap,fit))
    return (;selected,omitted,gap,reduced,gain,errors)
end

# Применяем остаток именно к текущей G. Ограничиваем максимум по частотам
# назначения и выходным кольцам. Сами погрешности округления при сжатии
# и суммировании проверяет отдельный прямой контроль.
@views function _matsubara_bound(plan,X,n,workers)
    r,_,ns,nk,_ = size(X)
    bounds = zeros(nk,nk)
    N._production_worker_ranges!(nk,min(nk,workers,Threads.nthreads(:default));nested=true) do _,lo,hi
        delta = Array{Float64}(undef,r^2,n,2)
        for i in lo:hi, a in eachindex(plan.omitted)
            for part in 1:2
                input = reshape(X[:,:,:,i,part],r^2,ns)
                mul!(delta[:,:,part],input,transpose(plan.errors[part][:,:,a]))
            end
            err = maximum(e->hypot(norm(delta[:,e,1]),norm(delta[:,e,2])),1:n)
            for j in 1:nk
                bounds[j,i] += plan.gain[j,i,a]*err
            end
        end
    end
    return maximum(sum(bounds;dims=2))
end

"""
    _matsubara_scattering(p, phonon_energy, kT; grid=:standard, dest_indices=nothing, compress=false)

Подготовить пять операторов в нулевом поле с одной температурой,
вещественным локальным базисом и нулевой постоянной самоэнергии.
Энергии в единицах E₀. Веса кольца соответствуют κ dκ/(2π).
В `transfer` хранятся оси источника и назначения. Копии ядер
и матрицы переноса в результате доступны только для чтения.
При `compress=true` дополнительно подбирается базис положительных
акустических сдвигов. Исходные группы сохраняются для прямой проверки.
"""
function _matsubara_scattering(p::LinkedProblem,phonon_energy,kT;
        grid=:standard,dest_indices=nothing,compress::Bool=false)
    all(x->x isa Real && !(x isa Bool) && isfinite(x) && x>0,(phonon_energy,kT)) ||
        throw(ArgumentError("Нужны положительные оптическая и тепловая энергии"))
    v = p.v
    isnothing(v.la) && throw(ArgumentError("Нужна ванна неупругих акустических фононов"))
    _thermal_stride(p,kT,phonon_energy)
    _kinetic_transfers(p,phonon_energy)
    all(iszero,p.const_by_channel) ||
        throw(ArgumentError("На оси Мацубары нужна нулевая постоянная самоэнергии"))
    all(x->all(isreal,x) && all(isfinite,x),(p.geo.modes,p.h,v.coordinate_frame,v.interface_probes)) ||
        throw(ArgumentError("Нужна вещественная конечная модель в нулевом поле"))
    all(x->isfinite(x) && x>=0,v.alloy) && all(x->isfinite(x) && x>=0,v.interface_pair) &&
        issymmetric(v.interface_pair) ||
        throw(ArgumentError("Некорректное ядро рассеяния на сплаве или интерфейсах"))
    B = v.interface_covariance
    if !isnothing(B)
        size(B)==(p.nz,p.nz) && issymmetric(B) && all(isfinite,B) && isempty(v.interface_probes) ||
            throw(ArgumentError("нарушена пространственная ковариация локальной IFR"))
    end
    frame = real.(v.coordinate_frame)
    norm(frame'*frame-I)<1e-10*sqrt(p.r) ||
        throw(ArgumentError("Нужен ортонормированный локальный базис"))
    shifts = [v.la.step.*(0:length(v.la.emission)-1);Float64(phonon_energy)]
    covariance = _matsubara_kernels(p)
    transfer = _matsubara_transfer(kT,shifts;grid,dest_indices)
    compression = compress ? _matsubara_compression(transfer,kT,shifts,covariance,frame,v.weights_k) : nothing
    return (;transfer,frame,shifts,covariance,compression,wk=copy(v.weights_k),alloy=copy(v.alloy),
        probes=real.(v.interface_probes),interfaces=copy(v.interface_pair),v.interface,v.reduced,
        interface_covariance=isnothing(B) ? nothing : copy(B))
end

function _matsubara_parts(G,r,n,nk)
    G isa AbstractArray{ComplexF64,4} && size(G)==(r,r,n,nk) ||
        throw(DimensionMismatch("Нужна ComplexF64 G с осями ранг × ранг × частота × кольцо"))
    Base.require_one_based_indexing(G)
    all(isfinite,G) || throw(ArgumentError("Неконечная входная матрица на оси Мацубары"))
    parts = Array{Float64}(undef,r,r,n,nk,2)
    @inbounds for k in 1:nk, e in 1:n
        gap,scale = 0.,1.
        for j in 1:r, i in 1:r
            a,b = G[i,j,e,k],G[j,i,e,k]
            gap,scale = max(gap,abs(a-b)),max(scale,abs(a))
            u = (a+b)/2
            parts[i,j,e,k,1],parts[i,j,e,k,2] = real(u),imag(u)
        end
        gap<=1e-10*scale || throw(ArgumentError("На оси Мацубары G должна совпадать с транспонированной матрицей"))
    end
    return parts
end

function _matsubara_scratch(op,n)
    z,r = size(op.frame)
    k,f = length(op.wk),size(op.probes,1)
    return (;spatial=zeros(z,z,k),block=zeros(z,z),tmp=zeros(z,r),local_block=zeros(r,r),
        sites=zeros(z),faces=zeros(f,k),probe_tmp=zeros(f,r),face_sum=zeros(f),
        moved=zeros(r,r,n,k))
end

@views function _matsubara_lift!(w,Q,X)
    for k in axes(X,3)
        mul!(w.tmp,Q,X[:,:,k])
        mul!(w.spatial[:,:,k],w.tmp,transpose(Q))
    end
end

# Взаимность даёт транспонирование без комплексного сопряжения.
function _matsubara_add!(S,block,part)
    @inbounds for j in axes(block,2), i in axes(block,1)
        u = (block[i,j]+block[j,i])/2
        S[i,j] += part==1 ? complex(u,0.) : complex(0.,u)
    end
end

@views function _matsubara_shell!(S,w,op,cov,a,e,part,channel)
    Q = op.frame
    for ko in eachindex(op.wk)
        fill!(w.block,0.)
        for ki in eachindex(op.wk)
            C = cov[:,:,a,_la_pair(ki,ko)]
            G = w.spatial[:,:,ki]
            b = op.wk[ki]
            @inbounds @simd for i in eachindex(w.block)
                w.block[i] += b*C[i]*G[i]
            end
        end
        mul!(w.tmp,w.block,Q)
        mul!(w.local_block,transpose(Q),w.tmp)
        _matsubara_add!(S[:,:,e,ko,channel],w.local_block,part)
    end
end

# Действие сплава локально в координатах. Каждая строка P уже
# спроецирована на Q и содержит амплитуду соответствующего интерфейса.
@views function _matsubara_static!(S,w,op,X,e,part)
    P,Q = op.probes,op.frame
    B = get(op,:interface_covariance,nothing)
    _matsubara_lift!(w,Q,X)
    _matsubara_shell!(S,w,op,op.covariance,1,e,part,2)
    _matsubara_shell!(S,w,op,op.covariance,size(op.covariance,3),e,part,3)
    fill!(w.sites,0.)
    for ki in eachindex(op.wk)
        for z in eachindex(w.sites)
            w.sites[z] += op.wk[ki]*w.spatial[z,z,ki]
        end
        isempty(P) && continue
        mul!(w.probe_tmp,P,X[:,:,ki])
        for a in axes(P,1)
            w.faces[a,ki] = op.wk[ki]*dot(P[a,:],w.probe_tmp[a,:])
        end
    end
    w.tmp .= (op.alloy.*w.sites).*Q
    mul!(w.local_block,transpose(Q),w.tmp)
    for ko in eachindex(op.wk)
        _matsubara_add!(S[:,:,e,ko,5],w.local_block,part)
    end
    for ko in eachindex(op.wk)
        if isnothing(B)
            mul!(w.face_sum,w.faces,op.interfaces[:,ko])
            w.probe_tmp .= w.face_sum.*P
            mul!(w.local_block,transpose(P),w.probe_tmp)
        else
            _interface_product!(w.block,w.spatial,B,op.wk,op.interfaces,ko)
            mul!(w.tmp,w.block,Q)
            mul!(w.local_block,transpose(Q),w.tmp)
        end
        _matsubara_add!(S[:,:,e,ko,4],w.local_block,part)
    end
end

@views function _matsubara_move!(out,X,T,span)
    r = size(out,1)
    for k in axes(out,4)
        src = reshape(X[:,:,:,k],r^2,size(X,3))
        dst = reshape(out[:,:,:,k],r^2,length(span))
        mul!(dst,src,transpose(T[span,:]))
    end
end

@views function _matsubara_dynamic!(S,w,op,X,span,part,cov,groups,channel)
    maps = part==1 ? op.transfer.realmap : op.transfer.imagmap
    for (a,m) in groups
        _matsubara_move!(w.moved,X,maps[:,:,m],span)
        for (j,e) in enumerate(span)
            _matsubara_lift!(w,op.frame,w.moved[:,:,j,:])
            _matsubara_shell!(S,w,op,cov,a,e,part,channel)
        end
    end
end

"""
    _matsubara_scatter(op, G; Gdest=nothing, workers=Threads.nthreads(:default),
                       direct=false, observe=nothing)

Свёртка в порядке `COLLISION_CHANNELS`. На входе комплексно-
симметричная G размера r × r × nω × nk. При изменении оси назначения
передайте отдельно рассчитанную `Gdest` для LA₀ и трёх упругих членов.
Положительные группы LA и LO всегда действуют на исходную G.
Результат имеет оси r × r × nω назначения × nk × 5.

Сокращение положительных сдвигов LA допускается только при
конечной оценке отброшенного члена на фактической G не выше 10⁻¹⁴ E₀.
Иначе выполняется полное суммирование. Для прямого контроля укажите
`direct=true`. Если передан `observe`, он получает режим, оценку и число
положительных сдвигов до и после выбора режима. При невозможности
оценки передаётся `mode=:fallback` с `bound=nothing`.
"""
function _matsubara_scatter(op,G;Gdest=nothing,workers::Int=Threads.nthreads(:default),
        direct::Bool=false,observe=nothing)
    workers>0 || throw(ArgumentError("Число исполнителей должно быть положительным"))
    t = op.transfer
    r,nk = size(op.frame,2),length(op.wk)
    n = length(t.dest_indices)
    isnothing(Gdest) && t.indices!=t.dest_indices &&
        throw(ArgumentError("Нужна независимая Gdest на оси частот назначения"))
    if get(op,:reduced,false) && !direct
        one = (;_single_op(op)...,covariance=view(op.covariance,:,:,:,1:1),compression=nothing)
        value = _matsubara_scatter(one,_radial_sum(G,op.wk);
            Gdest=_radial_sum(Gdest,op.wk),workers,direct=true,observe)
        return repeat(value,1,1,1,nk,1)
    end
    X = _matsubara_parts(G,r,length(t.indices),nk)
    Y = isnothing(Gdest) ? X : _matsubara_parts(Gdest,r,n,nk)
    S = zeros(ComplexF64,r,r,n,nk,length(COLLISION_CHANNELS))
    lo = length(op.shifts)
    plan = op.compression
    trial = !direct && !isnothing(plan)
    bound = trial ? _matsubara_bound(plan,X,n,workers) : 0.
    fast = trial && isfinite(bound) && 0<=bound<=1e-14
    slots = min(workers,n,Threads.nthreads(:default))
    N._production_worker_ranges!(n,slots;nested=true) do _,i,j
        span = i:j
        w = _matsubara_scratch(op,length(span))
        @views for part in 1:2
            for e in span
                _matsubara_static!(S,w,op,Y[:,:,e,:,part],e,part)
            end
            Z = X[:,:,:,:,part]
            _matsubara_dynamic!(S,w,op,Z,span,part,op.covariance,((lo,lo),),1)
            if fast
                _matsubara_dynamic!(S,w,op,Z,span,part,plan.reduced,enumerate(plan.selected),2)
            else
                _matsubara_dynamic!(S,w,op,Z,span,part,op.covariance,zip(2:lo-1,2:lo-1),2)
            end
        end
    end
    all(isfinite,S) || error("Неконечная самоэнергия на оси Мацубары")
    if !isnothing(observe)
        mode = fast ? :compressed : trial ? :fallback : :direct
        groups = lo-2
        used_groups = fast ? length(plan.selected) : groups
        observe((;mode,bound=isfinite(bound) ? bound : nothing,groups,used_groups))
    end
    return S
end
