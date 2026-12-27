# Повторное измерение вычисляется по одному кольцу. В каждом кольце
# сначала сверяем обе инжекции и обе причинные линии по всем позициям.
function _thermal_measure_state(ctx,k)
    (;p,store,rule,workers,q,n,mu,kT,nodes)=ctx
    W=Array{ComplexF64}(undef,p.r,p.r,n)
    occupied=similar(W)
    vacant=similar(W)
    kms_n=kms_p=0.
    for (j,u) in enumerate(nodes)
        a=_area_read(store.get,:n,j,k,ctx,rule)
        b=_area_read(store.get,:p,j,k,ctx,rule)
        ring(X)=reshape(X,size(X)...,1)
        _field_injection_axes(ring(a),ring(b),rule.y,workers)
        @views occupied[:,:,j:q:end].=a
        @views vacant[:,:,j:q:end].=b
        w=_field_split_weights((;rule...,phase=rule.phase+u.phase),mu,kT,0)
        for (i,e) in enumerate(w.centre)
            x,y=view(a,:,:,i),view(b,:,:,i)
            width=view(W,:,:,(i-1)*q+j)
            width.=x.+y
            d=max(1.,norm(width))
            kms_n=max(kms_n,norm(x-w.f[e]*width)/d)
            kms_p=max(kms_p,norm(y-w.fb[e]*width)/d)
        end
    end
    max(kms_n,kms_p)<=1.e-10 || throw(ArgumentError("не пройдена тепловая связь инжекций"))
    return (;occupied,vacant,W,kms_n,kms_p)
end

# Верхний и нижний контакты включаются в полную цепь до взятия
# центрального периода. У старой меры сохранены реальные n и p.
function _thermal_measure_point!(ctx,k,u,S,profile,mass;pair=nothing,direct=nothing)
    (;p,U,kT,rule,mu,workers,basis)=ctx
    part=(;rule...,phase=rule.phase+u.phase)
    w=_field_split_weights(part,mu,kT,0)
    thermal=isnothing(pair)
    # При нулевом сдвиге обе стороны цепи используют ту же энергию.
    # На исходных узлах сохраняем даже внешние ячейки старой проверки.
    z=thermal ? view(w.lower,w.centre) : w.lower
    sources=thermal ? nothing : _field_sources(pair,w)
    scale=p.spin_degeneracy*p.wk[k]/p.target_dimless
    for (chain,weight) in _area_radial_samples(ctx)
        c=(;chain...,diagonal=view(chain.diagonal,:,k:k))
        out=_field_chain(c,basis,z,S,U,rule.step,0,workers;sources)
        a=weight*u.weight*rule.step/(2π)
        for (i,e) in enumerate(w.centre)
            l=thermal ? i : e
            y=view(out.diagonal,:,l,1)
            @. profile-=2a*scale*w.f[e]*imag(y)
            if !thermal
                den=view(out.kinetics[1].density,:,l,1)
                @. direct+=a*scale*den
            end
            G=view(out.green,:,:,l,1)
            mass .+= (im*a).*(G.-G')
        end
    end
    return nothing
end

function _thermal_measure_mismatch(A,B)
    size(A)==size(B) || throw(DimensionMismatch("оси дисперсии"))
    worst=0.
    for i in axes(A,3)
        a,b=view(A,:,:,i),view(B,:,:,i)
        worst=max(worst,norm(a-b)/max(1.,norm(a),norm(b)))
    end
    return worst
end

function _thermal_measure_direct!(ctx,k,profiles,matrices,axis,g,D,F)
    (;store,rule,n,q,nodes,workers)=ctx
    (;W,occupied,vacant)=axis
    kernel=_area_lattice_kernel(g,n,q*rule.y)
    fft=_area_lattice_fft(g,n;block=2)
    R,H=_area_transform(W,D,F,g,kernel,fft,workers)
    mismatch_r=mismatch_h=0.
    for (j,u) in enumerate(nodes)
        r=_area_read(store.get,:r,j,k,ctx,rule)
        h=_area_read(store.get,:h,j,k,ctx,rule)
        all(ishermitian,eachslice(r;dims=3)) || throw(ArgumentError("неэрмитова дисперсия"))
        ix=j:q:n
        mismatch_r=max(mismatch_r,_thermal_measure_mismatch(r,view(R,:,:,ix)))
        mismatch_h=max(mismatch_h,_thermal_measure_mismatch(h,view(H,:,:,ix)))
        max(mismatch_r,mismatch_h)<=1.e-10 ||
            throw(ArgumentError("изменились R или H при повторе причинной линии"))
        pair=(;n=view(occupied,:,:,ix,1:1),p=view(vacant,:,:,ix,1:1))
        S=reshape(r.-.5im.*view(W,:,:,ix),size(r)...,1)
        _thermal_measure_point!(ctx,k,u,S,view(profiles.node,:,k),view(matrices.node,:,:,k);
            pair,direct=view(profiles.direct,:,k))
    end
    return (;mismatch_r,mismatch_h)
end

# Пусть q центров приходятся на старую ячейку, m — число ячеек.
# Упакованные эрмитовы W,D,F образуют 3q последовательностей длиной m.
# Преобразуем их один раз. Для каждой позиции GL остаётся одно обратное
# преобразование на ячейках, с нулевым дополнением против замыкания краёв.
function _thermal_measure_fft(W,D,F,q)
    r=size(W,1)
    m=size(W,3)÷q
    data=zeros(r*r,3q,2m)
    for (j,A) in enumerate((W,D,F))
        dest=reshape(view(data,:,(j-1)*q+1:j*q,1:m),r,r,q*m)
        linked_bdd_pack!(dest,A)
    end
    flags=N.FFTW.ESTIMATE | N.FFTW.UNALIGNED
    X=N.FFTW.plan_rfft(data,3;flags,num_threads=1)*data
    Y=Array{ComplexF64}(undef,r*r,m+1)
    B=zeros(r*r,2m)
    back=N.FFTW.plan_brfft(Y,2m,2;flags,num_threads=1)
    K=zeros(3q,2m)
    H=zeros(ComplexF64,3q,m+1)
    forward=N.FFTW.plan_rfft(K,2;flags,num_threads=1)
    return (;X,Y,B,K,H,forward,back,q,m,r,table=_smooth_table(60))
end

function _thermal_measure_pv!(R,buf,phase)
    (;X,Y,B,K,H,forward,back,q,m,r,table)=buf
    x=q*(phase+.5)
    for lag in 1-m:m-1, j=1:q
        d=q*lag+(x-(j-.5))
        # У чётного порядка Гаусса нет центрального узла. Не заменяем
        # неопределённые логарифмы вымышленным ненулевым уширением.
        d in (-1.,0.,1.) && throw(ArgumentError("позиция GL совпала с узлом Γ"))
        a=_smooth_kernel(complex(d),table)
        for t in 1:3
            K[(t-1)*q+j,mod1(lag+1,2m)]=real(a[t])/(2m)
        end
    end
    mul!(H,forward,K)
    for e in 1:m+1
        @views mul!(Y[:,e],X[:,:,e],H[:,e])
    end
    mul!(B,back,Y)
    linked_bdd_unpack!(R,reshape(view(B,:,1:m),r,r,m))
    return nothing
end

# Положительная форма того же эрмитова сплайна, что и у _area_width!.
# Крайние ветви продолжаются до нулевых соседей, без переноса с другого торца.
function _thermal_measure_width!(G,W,D,F,q,phase)
    x=q*(phase+.5)
    j=floor(Int,x)+1
    δ=x-(j-.5)
    s=δ<0 ? -1 : 1
    v=abs(δ)
    b=ntuple(i->binomial(5,i-1)*v^(i-1)*(1-v)^(6-i),6)
    for e in axes(G,3)
        i=(e-1)*q+j
        a,d,f=view(W,:,:,i),view(D,:,:,i),view(F,:,:,i)
        g=view(G,:,:,e)
        @. g=b[1]*a+b[2]*(a+s*d/5)+b[3]*(a+s*2d/5+f/20)
        l=i+s
        if 1<=l<=size(W,3)
            a,d,f=view(W,:,:,l),view(D,:,:,l),view(F,:,:,l)
            @. g+=b[6]*a+b[5]*(a-s*d/5)+b[4]*(a-s*2d/5+f/20)
        end
    end
    return nothing
end

function _thermal_measure_ring!(ctx,rules,k,original,profiles,matrices,factors)
    (;q,stencil,limiter,p,rule)=ctx
    axis=_thermal_measure_state(ctx,k)
    W=axis.W
    g=_area_lattice([(;phase=0.,weight=1.)],stencil)
    deriv=_area_derivatives(W,g;limiter)
    (;D,F)=deriv
    factors[:,k].=deriv.factors
    check=_thermal_measure_direct!(ctx,k,profiles,matrices,axis,g,D,F)
    direct_error=norm(view(profiles.direct,:,k)-view(original,:,k),1)
    direct_error<=1.e-10 || throw(ArgumentError("не воспроизведено исходное I кольца"))
    thermal_error=norm(view(profiles.direct,:,k)-view(profiles.node,:,k),1)
    buf=_thermal_measure_fft(W,D,F,q)
    S=Array{ComplexF64}(undef,p.r,p.r,rule.length,1)
    R=view(S,:,:,:,1)
    G=similar(R)
    for key in (:coarse,:fine)
        v=view(profiles[key],:,k)
        M=view(matrices[key],:,:,k)
        for u in rules[key].nodes
            _thermal_measure_pv!(R,buf,u.phase)
            _thermal_measure_width!(G,W,D,F,q,u.phase)
            @. R-=.5im*G
            _thermal_measure_point!(ctx,k,u,S,v,M)
        end
    end
    profile_error=norm(view(profiles.coarse,:,k)-view(profiles.fine,:,k),1)
    M=view(matrices.fine,:,:,k)
    matrix_error=norm(M-view(matrices.coarse,:,:,k))/sqrt(p.r)
    window=norm(M-I)/sqrt(p.r)
    all(A->all(isfinite,view(A,:,:,k)),matrices) || error("нечисловая матричная масса")
    return (;k,limited=count(<(1),deriv.factors),minimum_factor=minimum(deriv.factors),
        axis.kms_n,axis.kms_p,check...,direct_error,thermal_error,profile_error,matrix_error,window)
end
