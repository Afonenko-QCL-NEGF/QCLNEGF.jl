# Один проход при нулевом поле. Все позиции одной равномерной меры
# используют общую таблицу Γ и один химический потенциал.
function _width_prepare_plan(p,op,sub,nodes,kT,mu,stencil)
    q=length(nodes)
    q>0 && all(i->nodes[i].weight==1/q && nodes[i].phase==(i-.5)/q-.5,1:q) &&
        sub.phase==.5 || throw(ArgumentError("неравномерные тепловые позиции"))
    m=sub.length+2sub.pad
    w=_field_split_weights(sub,mu,kT,0)
    tile=_field_radial_tile(sub.length,sub.pad)
    scatter=_bdd_real_plan(op,sub,w.lower,mu,kT;tile)
    disp=_width_dispersion_plan(q*sub.length,stencil)
    block(n,d)=Array{ComplexF64}(undef,n,n,d,p.nk)
    W=block(p.r,sub.length)
    sigma=similar(W)
    A=block(p.r,m)
    localout(T,rows)=Array{T}(undef,rows,m,p.nk)
    kinetic=(;green=A,density=localout(Float64,p.nz),flow=localout(Float64,p.nz+1))
    out=(;green=A,diagonal=localout(ComplexF64,p.nz),
        anti=localout(ComplexF64,p.nz-1),kinetics=(kinetic,),tap=nothing)
    M=zeros(p.nz,q*sub.length)
    energy=zeros(q*sub.length)
    return (;q,nodes,sub,kT,W,sigma,A,out,scatter,disp,M,energy)
end

# Заменяем дисперсию на спектральную матрицу после Дайсона. Она
# потребуется для пересборки всех пяти каналов после вычисления μ.
function _width_source_pass!(ctx,buf,state,R,j,workers)
    (;p,basis)=ctx
    (;q,nodes,sub,kT,W,sigma,A,out,M,energy)=buf
    node=nodes[j]
    part=(;sub...,phase=sub.phase+node.phase)
    w=_field_split_weights(part,state.mu,kT,0)
    for k in 1:p.nk
        _width_restore!(view(W,:,:,:,k),state.width,k,j,q)
        _width_restore!(view(sigma,:,:,:,k),R,k,j,q)
    end
    @. sigma-=.5im*W
    sources=(;n=W,p=W,f=view(w.f,w.centre),fb=view(w.fb,w.centre))
    check=0.
    # Дисперсия этой позиции уже включена в sigma. Сумму спектральных
    # матриц накапливаем прямо в её треугольнике, без второй копии A.
    for (l,(chain,weight)) in enumerate(_area_radial_samples(ctx))
        _field_chain_ranges!(out,chain,basis,w.lower,sigma,state.U,w.step,0,sub.pad,workers,sources)
        all(isfinite,A) || error("нечисловая спектральная матрица")
        for k in 1:p.nk
            δ=_width_compress!(R,k,j,q,view(A,:,:,w.centre,k);scale=weight,add=l>1)
            check=max(check,δ)
            c=weight*node.weight*p.spin_degeneracy*p.wk[k]*sub.step/(2π*p.target_dimless)
            for (i,e) in enumerate(w.centre)
                a=q*(i-1)+j
                energy[a]=real(w.lower[e])
                @views M[:,a].+=c.*out.kinetics[1].density[:,e,k]
            end
        end
    end
    return check
end

function _width_fresh_pass!(op,buf,mu,R,j,workers)
    (;q,nodes,sub,kT,W,A,scatter)=buf
    part=(;sub...,phase=sub.phase+nodes[j].phase)
    w=_field_split_weights(part,mu,kT,0)
    # После прохода Дайсона A больше не нужна. Для вещественной
    # матрицы переиспользуем первую половину её памяти.
    realA=view(reshape(reinterpret(Float64,vec(A)),size(A)...,2),:,:,:,:,1)
    fill!(realA,0.)
    for k in axes(A,4)
        _width_restore!(view(realA,:,:,w.centre,k),R,k,j,q)
    end
    _bdd_thermal_scatter!(W,scatter,op,realA,w,workers)
    psd=minimum(_field_positivity((W,),workers))
    psd>=-1.e-10 || error("неположительная новая Γ")
    check=0.
    for k in axes(W,4)
        check=max(check,_width_compress!(R,k,j,q,view(W,:,:,:,k)))
    end
    return psd,check
end

function _width_norm(A,B,p)
    n=size(A,1)
    x=y=d=0.
    for k in 1:p.nk
        a=0
        for j in 1:p.r,i in 1:j
            a+=1
            s=t=u=0.
            @inbounds @simd for l in 1:n
                v=A[l,a,k]
                w=B[l,a,k]
                s+=v*v
                t+=w*w
                u+=(v-w)^2
            end
            weight=(i==j ? 1 : 2)*p.wk[k]
            x+=weight*s
            y+=weight*t
            d+=weight*u
        end
    end
    return sqrt(d/max(x,y,floatmin(Float64)))
end

function _width_action!(ctx,op,buf,state,trial,workers;observe=identity)
    (;M,energy,disp,kT,q)=buf
    (;p,el)=ctx
    R=trial
    Base.mightalias(R,state.width) && throw(ArgumentError("совпали буферы Γ"))
    fill!(M,0.)
    contour=get(buf,:contour,nothing)
    limit=_width_dispersion!(R,state.width,disp,p.r,workers;contour)
    observe((;stage=:dispersion,limited=sum(limit)))
    hi=isnothing(contour) ? nothing : _width_contour_sample(ctx,buf,state,workers)
    check=0.
    for j in 1:q
        check=max(check,_width_source_pass!(ctx,buf,state,R,j,workers))
        observe((;stage=:dyson,j,check))
    end
    root=isnothing(hi) ? _field_frozen_mu(M,energy,kT) : _width_contour_root(p,buf,hi,state.mu)
    (;mu,profile)=root
    U,G=_field_poisson(el,state.U,p.target_dimless,profile)
    psd=Inf
    for j in 1:q
        λ,δ=_width_fresh_pass!(op,buf,mu,R,j,workers)
        psd=min(psd,λ)
        check=max(check,δ)
        observe((;stage=:scatter,j,psd,check))
    end
    residual=_width_norm(R,state.width,p)
    out=(;mu,U,profile,G,residual,psd,check,limited=sum(limit))
    return isnothing(hi) ? out : (;out...,root.held,root.contour)
end

# Смешивать можно только при подготовке. Сумма инжекций Γ положительна,
# у всех узлов общий μ, новый U из ненормированного физического профиля.
function _width_relax!(state,trial,update,alpha)
    alpha isa Float64 && 0<alpha<=1 && isfinite(update.mu) &&
        size(update.U)==size(state.U) && size(trial)==size(state.width) &&
        !Base.mightalias(trial,state.width) || throw(ArgumentError("неверный шаг подготовки Γ"))
    beta=1-alpha
    W=state.width
    @. W=beta*W+alpha*trial
    U=beta*state.U+alpha*update.U
    return (;width=W,U,update.mu)
end
