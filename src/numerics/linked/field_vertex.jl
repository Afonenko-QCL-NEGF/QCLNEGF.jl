# Для правого конца G и G† нужны физические строки в обеих ориентациях.
@views function _field_vertex_rows(ctx,X,k,z,S,U,m;pop=false,reference=false)
    (;basis,chain,w)=ctx
    r,ne=basis.r,length(z)
    pad=(ne-size(S,3))÷2
    ne==size(S,3)+2pad || error("unequal pads")
    h=w.step
    offset=abs(m)*(chain.periods÷2)
    c=_field_reduce(chain,basis,k,U,h*m,real(last(z))+offset*h)
    cache=Array{ComplexF64}(undef,r+2,r+2,ne+2offset)
    function cell(e)
        sig=1<=e-pad<=size(S,3) ? view(S,:,:,e-pad,k) : nothing
        t=1<=e<=ne ? z[e] : first(z)+(e-1)*h
        return _field_marginal(c,t,sig)
    end
    for e in 1-offset:ne+offset
        B,_=cell(e)
        Y=LinearAlgebra.inv!(lu!(B))
        mul!(cache[:,:,e+offset],transpose(c.T),Y*c.T)
    end
    src=pop ? (;n=X.n[:,:,:,k],p=X.p[:,:,:,k]) : nothing
    trial=zeros(ComplexF64,r); feeds=zeros(2,2)
    G=zeros(ComplexF64,size(c.Q,1),r,ne)
    A=reference ? nothing : similar(G)
    L,P=pop ? (similar(G),similar(G)) : (nothing,nothing)
    Y=zeros(ComplexF64,r+2,r+2)
    for e in 1:ne
        B,Z=cell(e)
        for side in 1:2
            g=_field_feeds!(feeds[:,side],src,chain,cache,e,m,pad,side,trial)
            for j in axes(B,2), i in axes(B,1)
                B[i,j]-=g*c.T[i,r+side]*c.T[j,r+side]
            end
        end
        F=LinearAlgebra.inv!(lu!(B))
        V=isempty(c.d) ? c.Q : c.Q+c.V*Z
        W=V*F*c.T
        G[:,:,e].=W[:,1:r]
        reference && continue
        A[:,:,e].=conj.(V)*F'*c.T[:,1:r]
        if pop
            T=transpose(c.T[:,1:r])*F*c.T
            for (p,b) in enumerate((L,P))
                fill!(Y,0.)
                if e in w.centre
                    Y[1:r,1:r].=(p==1 ? src.n : src.p)[:,:,e-pad]
                end
                for a=1:2
                    Y[r+a,r+a]=feeds[p,a]
                end
                mul!(b[:,:,e],W*Y,T')
            end
        end
    end
    return (;G,A,L,P)
end
function _field_vertex_banks(ctx)
    (;rule,w,thermal)=ctx
    ω,b,μ=thermal.omega,thermal.moment,thermal.mu
    q=min(Float64(π),2rule.y*rule.step/rule.tau)
    n=length(w.lower)
    function banks(t,z)
        K(a,s,u)=[_field_band(a,s*(i-j),u) for j=1:n,i=1:n]
        J(s)=[b[j]/(2*(e-μ-s*im*ω[j])) for j in eachindex(ω),e in z]
        return (;a=-K(rule.y-t,1,q),b=-K(rule.y+t,-1,q),d=-im.*K(t,-1,Float64(π)),
                left=J(1),right=J(-1))
    end
    return banks(0.,w.lower),banks(rule.y,w.upper)
end
# Маска применяется к источнику. У обращённой свёртки есть также внешние
# энергии на выходе. Память двух рабочих массивов не зависит от расширения.
@views function _field_vertex_scatter(ctx,V,mode,dest)
    (;w,scatter,op,workers)=ctx
    r,_,n,nk=size(V)
    pad=maximum(scatter.shifts)
    I=w.centre
    length(I)==n && first(I)==pad+1 || throw(DimensionMismatch("полоса вершины"))
    O=Array{ComplexF64}(undef,r,r,length(dest),nk)
    for start in 1:n:length(dest)
        a=dest[start]
        len=min(n,length(dest)+1-start)
        dims=(len+2pad,nk,length(scatter.pairs))
        buf(A)=reshape(view(vec(A),1:prod(dims)),dims)
        plan=(;scatter...,work=buf(scatter.work),odd=buf(scatter.odd),plus=scatter.plus[1:len,:])
        S=zeros(ComplexF64,r,r,len+2pad,nk)
        x,y=max(a-pad,first(I)),min(a+len-1+pad,last(I))
        x<=y && (S[:,:,x+pad+1-a:y+pad+1-a,:].=V[:,:,x-pad:y-pad,:])
        G,H,kind=mode===:even ? (S,zero(S),:upper) : mode===:odd ? (zero(S),S,:upper) : (S,nothing,mode)
        O[:,:,start:start+len-1,:].=_field_scatter(plan,op,G,H,kind,workers)
    end
    return O
end

_vertex_flat(A)=reshape(A,:,size(A,3))
_vertex_hermitian_dual(A)=permutedims(conj.(A),(2,1,3))
_vertex_weight(f)=reshape(f,1,1,:)

# Транспонирование по энергии до взятия вещественной части, без сопряжения.
# Для пары X и X† в коммутаторе вычитаем матрично-сопряжённый коэффициент.
@views function _field_vertex_dual(ctx,banks,A,B)
    w=ctx.w
    r=size(A,1)
    function back(key)
        U=_vertex_flat(A)*transpose(getproperty(banks[1],key))
        mul!(U,_vertex_flat(B),transpose(getproperty(banks[2],key)),1.,1.)
        return reshape(U,r,r,:)
    end
    d=back(:d)
    t=_vertex_weight(w.Fy).*(back(:a).- _vertex_hermitian_dual(back(:b)))
    ref=_vertex_weight(w.B).*(A.-im.*(d.-_vertex_hermitian_dual(d)))
    top=_vertex_weight(w.By).*B.-t
    atpole=back(:left).-_vertex_hermitian_dual(back(:right))
    return (;d,t,ref,top,atpole)
end

# Обратная половина причинного вычитания внешних пар.
@views function _field_vertex_outer(ctx,banks,data)
    (;w,p,rule)=ctx
    (;G,Y,L)=data
    I=w.centre
    pad,n=rule.pad,rule.length
    ix=unique([1:min(pad,n);max(1,n-pad+1):n])
    C,Cy=map(x->x.d[I[ix],I],banks)
    Z=zeros(ComplexF64,size(G))
    for k in 1:p.nk
        A=_vertex_flat(G[:,:,:,k]).*transpose(w.F[I])
        B=_vertex_flat(Y[:,:,:,k]).*transpose(w.Fy[I])
        T=reshape(A*transpose(C)-B*transpose(Cy),p.r,p.r,:)
        D=reshape(_vertex_flat(L[:,:,:,k])*transpose(real.(C)),p.r,p.r,:)
        Z[:,:,ix,k].=D.-im.*(T.-_vertex_hermitian_dual(T))
    end
    out(kind)=cat((_field_vertex_scatter(ctx,Z,kind,zone)
                  for zone in (1:pad,last(I)+1:last(I)+pad))...;dims=3)
    return out(:p),out(:n)
end

function _field_vertex_routed(ctx,banks,data)
    w=ctx.w
    (;G,Y,L)=data
    I=w.centre
    Z=G.*reshape(w.F[I],1,1,:,1).+.5im.*L
    H=Y.*reshape(w.Fy[I],1,1,:,1)
    onall(A,s)=_field_vertex_scatter(ctx,A,s,eachindex(w.lower))
    E0,O0=onall(Z,:even),onall(Z,:odd)
    Ey,Oy=onall(H,:even),onall(H,:odd)
    Hp=_field_vertex_scatter(ctx,G,:p,I)
    ML,MP=_field_vertex_outer(ctx,banks,data)
    return (;E0,O0,Ey,Oy,Hp,ML,MP)
end

function _field_vertex_add!(v,A,B,weight)
    @inbounds for i in axes(A,1)
        s=zero(ComplexF64)
        for j in axes(A,2)
            s+=A[i,j]*conj(B[i,j])
        end
        v[i]+=real(weight*s)
    end
end
function _field_vertex_comm!(v,Q,S,R,A,weight)
    _field_vertex_add!(v,Q*S,A,weight)
    _field_vertex_add!(v,R,Q*S',-weight)
end
