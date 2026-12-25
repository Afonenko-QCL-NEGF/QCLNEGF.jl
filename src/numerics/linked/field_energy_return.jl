# Нулевое поле. Вход — исходная положительная ширина в центрах с линейным
# продолжением, выход — та же причинная функция в центрах новых интервалов.
# Положительная мера h/m применяется также к каждой следующей свёртке.
function _field_energy_start(n,p,U,rule,mu,kT,m,workers)
    m isa Int && m>0 && rule.phase==.5 || throw(ArgumentError("центры энергетических ячеек"))
    r,cols,ne,nk=size(n)
    size(n)==size(p) && r==cols && rule.length==ne || throw(DimensionMismatch("оси ширины"))
    sub=(;rule...,step=rule.step/m,length=ne*m,first=rule.first*m,pad=rule.pad*m,y=rule.y*m)
    w=_field_split_weights(sub,mu,kT,0)
    # Всегда одна и та же входная Σ. На первой подстановке меняется точка
    # наблюдения на вещественной и верхней линиях, опора шапок сохраняется.
    offsets=collect(1-m*ne:m*ne)
    offsets=(offsets .+ (m-1)/2)./m
    function kernel(y)
        stencil=_field_hat_cauchy.(complex.(offsets,y))
        ComplexF64[stencil[j-m*i+m*ne] for i=1:ne,j=1:m*ne]
    end
    A,B=kernel(0.),kernel(rule.y)
    S,H=ntuple(_->Array{ComplexF64}(undef,r,r,ne*m,nk),2)
    N._production_worker_ranges!(nk,min(nk,workers);nested=true) do _,lo,hi
        width=Array{ComplexF64}(undef,r,r,ne)
        for k in lo:hi
            @views width .= n[:,:,:,k].+p[:,:,:,k]
            for (dst,K) in ((S,A),(H,B))
                mul!(reshape(selectdim(dst,4,k),r^2,ne*m),reshape(width,r^2,ne),K)
            end
        end
    end
    X=_field_initial(S,H,U,w)
    return (;sub,w,X)
end

# Выходные энергии зависят лишь от строк источника на известных сдвигах.
# Разбиение по полосам не усредняет подынтервалы с разными f(E).
function _field_energy_inject(op,w,sub,mu,kT,lo,workers;paired=false)
    tile = _field_radial_tile(sub.length,sub.pad)
    plan = _field_scatter_plan(op,sub,w.lower,mu,kT;tile)
    L,P = map(u->_field_rate_input(u.green,w.centre,paired),lo.kinetics)
    n = _field_scatter(plan,op,L,nothing,:n,workers)
    p = _field_scatter(plan,op,P,nothing,:p,workers)
    return (;n,p)
end

function _field_energy_defect(n,p,w,G=nothing)
    kms=jump=0.
    for k=axes(n,4),(j,e)=enumerate(w.centre)
        b,c=view(n,:,:,j,k),view(p,:,:,j,k)
        if isnothing(G)
            W=b+c
        else
            a=view(G,:,:,e,k)
            W=im.*(a.-a')
        end
        den=max(1.,norm(W))
        kms=max(kms,norm(b-w.f[e]*W)/den,norm(c-w.fb[e]*W)/den)
        jump=max(jump,norm(b+c-W)/den)
    end
    return (;kms,jump)
end

function _field_energy_response(ctx,w,X,workers)
    (;chain,basis,p,el)=ctx
    w.stride===get(ctx,:drive_shift,0) || throw(ArgumentError("изменено смещение периода"))
    slots=_matsubara_resolvent_workers(workers,p.nk*length(w.lower))
    buffers=_bdd_cell_buffers(ctx,slots)
    sigma=_field_full_sigma(X)
    shared_contacts=_field_shared(ctx)
    lo=_bdd_ring_line(ctx) do block,i
        sources=(;_field_sources(X,w)...,cells=buffers[i])
        _field_chain(block,basis,w.lower,sigma,X.U,w.step,w.stride,workers;sources,shared_contacts)
    end
    source=_bdd_cell_integral(p,w,_bdd_mean_cells(ctx,buffers))
    hi=_bdd_ring_line(ctx) do block,_
        _field_chain(block,basis,w.upper,X.h,X.U,w.step,w.stride,workers;shared_contacts)
    end
    q=_field_density(p,w,lo,hi;integrals=true)
    direct=vec(sum(reshape(q.zero_measure.I,p.nz,:);dims=2))
    U,G=_field_poisson(el,X.U,p.target_dimless,direct)
    spec=_field_spectrum(p,w,lo.green)
    L,P=map(u->view(u.green,:,:,w.centre,:),lo.kinetics)
    kin=_field_energy_defect(L,P,w,lo.green)
    src=_field_energy_defect(X.n,X.p,w)
    upper=similar(X.h)
    for k=axes(upper,4),j=axes(upper,3)
        a=view(X.h,:,:,j,k)
        @views upper[:,:,j,k].=im.*(a.-a')
    end
    psd=_field_positivity((X.n,X.p,L,P,upper),workers)
    return (;lo,U,G,q,direct,spec,kin,src,psd,source,hi.anti)
end
