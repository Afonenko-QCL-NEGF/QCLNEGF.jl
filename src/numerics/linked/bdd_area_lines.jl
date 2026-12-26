# Блочный буфер принадлежит вызывающей стороне. Один блок содержит
# позицию на всей полосе по всем кольцам (k=0) либо по одному кольцу.
function _area_read(get,name,j,k,ctx,rule)
    A=get(name,j,k)
    dims=(ctx.p.r,ctx.p.r,rule.length)
    expected=iszero(k) ? (dims...,ctx.p.nk) : dims
    A isa Array{ComplexF64} && size(A)==expected && all(isfinite,A) ||
        throw(ArgumentError("неверный блок энергетической меры"))
    return A
end

function _area_seed!(store,ctx,sub,kT,raw,nodes,workers;limiter=:dyadic)
    (;n,p)=raw
    _field_injection_axes(n,p,sub.y,workers)
    size(n)==(ctx.p.r,ctx.p.r,sub.length,ctx.p.nk) ||
        throw(DimensionMismatch("оси исходных инжекций"))
    w=_field_split_weights(sub,raw.mu,kT,0)
    _field_energy_defect(n,p,w).kms<=1e-10 ||
        throw(ArgumentError("не пройдена тепловая связь инжекций"))
    for (j,u) in enumerate(nodes)
        r,h,G=_area_sigma(raw,sub.y,u.phase,workers;limiter)
        part=(;sub...,phase=sub.phase+u.phase)
        weights=_field_split_weights(part,raw.mu,kT,0)
        a,b=similar(G),similar(G)
        _bdd_occupy!(a,b,G,weights)
        for (name,A) in pairs((;r,h,n=a,p=b))
            store.put(name,j,0,A)
        end
    end
    return nothing
end

# Обе пары при одном μ хранятся на одних и тех же узлах. Смешиваем
# до дисперсии и решения корня, не затрагивая число или профиль.
function _area_blend!(a,b,raw,j,k,ctx,sub,workers,α)
    c=_area_read(raw.get,:n,j,k,ctx,sub)
    d=_area_read(raw.get,:p,j,k,ctx,sub)
    ring(x)=reshape(x,size(x)...,1)
    _field_injection_axes(ring(c),ring(d),sub.y,workers)
    _field_injection_axes(ring(a),ring(b),sub.y,workers)
    β=1-α
    @. a=β*c+α*a
    @. b=β*d+α*b
    return nothing
end

function _area_repeat!(store,ctx,sub,raw,nodes,workers,rule,stencil,width_mix=1.;
        limiter=:dyadic,sides=nothing)
    # При равном шаге все позиции образуют одну решётку. Пересчёт
    # единицы энергии в ядре Коши меняет длину и высоту верхней линии.
    q=length(nodes)
    scale=rule===:midpoint ? q : 1
    lattice=rule===:midpoint ? [(;phase=0.,weight=1.)] : nodes
    g=_area_lattice(lattice,stencil)
    kernel=_area_lattice_kernel(g,sub.length*scale,sub.y*scale)
    fft=_area_lattice_fft(g,sub.length*scale)
    W=zeros(ComplexF64,ctx.p.r,ctx.p.r,sub.length*q)
    for k in 1:ctx.p.nk
        for j in eachindex(nodes)
            a=_area_read(raw.get,:fresh_n,j,k,ctx,sub)
            b=_area_read(raw.get,:fresh_p,j,k,ctx,sub)
            width_mix<1 && _area_blend!(a,b,raw,j,k,ctx,sub,workers,width_mix)
            @views W[:,:,j:q:end] .= a.+b
            store.put(:n,j,k,a)
            store.put(:p,j,k,b)
        end
        if isnothing(sides)
            (;R,H)=_area_lattice_lines(W,g,kernel,fft,workers;limiter)
        else
            (;D,F)=_area_derivatives(W,g;limiter)
            _bdd_contour_matrix!(sides,W,D,F,k)
            R,H=_area_transform(W,D,F,g,kernel,fft,workers)
        end
        for j in eachindex(nodes)
            store.put(:r,j,k,R[:,:,j:q:end])
            store.put(:h,j,k,H[:,:,j:q:end])
        end
    end
    return nothing
end

function _area_read_pair(store,j,ctx,sub)
    n=_area_read(store.get,:n,j,0,ctx,sub)
    p=_area_read(store.get,:p,j,0,ctx,sub)
    return (;n,p)
end

function _area_read_state(store,j,ctx,sub)
    r=_area_read(store.get,:r,j,0,ctx,sub)
    h=_area_read(store.get,:h,j,0,ctx,sub)
    return (;r,h,_area_read_pair(store,j,ctx,sub)...)
end
