# Небольшой наблюдатель рядом с _field_chain. Обычная ветвь не меняет ни G,
# ни значения для следующего шага. Сохраняются только строки e_R.
_field_window_tap(r,m,nk,nkin) = Array{ComplexF64}(undef,r,m,nk,2+nkin)
@inline function _field_window_resolvent!(tap,F,r,e,k)
    @inbounds for j in 1:r
        tap[j,e,k,1] = F[r+2,j]
        tap[j,e,k,2] = conj(F[j,r+2])
    end
end
@inline function _field_window_kinetics!(tap,U,g,e,k,channel)
    @inbounds for i in axes(g,1)
        s=zero(ComplexF64)
        for j in axes(g,2)
            s+=U[end,j]*conj(g[i,j])
        end
        tap[i,e,k,channel+2]=s
    end
end

function _field_window_geometry(ctx)
    (;basis,p) = ctx
    # Общие другие рамы могут использовать два торца или полностью явные строки.
    size(basis.Q,2)==p.r+1 && abs(basis.Q[end,end])>sqrt(eps(Float64)) ||
        return nothing
    norm(view(basis.Q,:,p.r+1) .- (basis.sites[:,2].-basis.Q[:,1:p.r]*basis.Q[end,1:p.r])./basis.Q[end,end])<=1e-10 ||
        return nothing
    return (;edge=copy(basis.Q[end,1:p.r]),scale=1/abs(basis.Q[end,end]))
end

# Верхняя норма поднятия смешанных строк вне сохранённой рамы.
function _field_window_lift(ctx,U,m,top,du)
    (;basis,chain,w,p) = ctx
    gap,scale,extra = ntuple(_->zeros(1,p.nk),3)
    for k=1:p.nk
        c = _field_reduce(chain,basis,k,U,w.step*m,top)
        length(c.d)==size(basis.V,2) && !isempty(c.d) ||
            return nothing
        gap[k] = first(c.d)-top
        gap[k]>du || return nothing
        h = opnorm(c.M./transpose(c.d.-top))
        scale[k] = hypot(1.,h)
        extra[k] = du*scale[k]/(gap[k]-du)
    end
    return (;gap,scale,extra)
end

function _field_window_data(lo,hi)
    return (;G=lo.green,A=lo.green,L=lo.kinetics[1].green,P=lo.kinetics[2].green,
            T=hi.green,B=hi.green,low=lo.tap,high=hi.tap)
end

function _field_window_distance!(base,diff,Z,Q,op,T,t,idx,adj)
    (;edge,scale) = op
    @inbounds for k in axes(Z,4), e in axes(Z,3)
        f = g = 0.
        for j in axes(Z,2)
            a,b = T[j,e,k,idx],t[j,e,k,idx]-T[j,e,k,idx]
            for i in axes(Z,1)
                x = adj ? conj(Z[j,i,e,k]) : Z[i,j,e,k]
                y = (adj ? conj(Q[j,i,e,k]) : Q[i,j,e,k])-x
                a -= edge[i]*x
                b -= edge[i]*y
                f += abs2(x)
                g += abs2(y)
            end
            f += abs2(scale*a)
            g += abs2(scale*b)
        end
        base[e,k] = sqrt(f)
        diff[e,k] += sqrt(g)
    end
end

function _field_window_rows(ctx,ref,trial,diff)
    op = _field_window_geometry(ctx)
    blank() = zeros(length(ctx.w.lower),ctx.p.nk)
    base = (;G=blank(),A=blank(),L=blank(),P=blank(),T=blank(),B=blank())
    for (i,key) in enumerate(keys(base))
        t,q = i<=4 ? (:low,i) : (:high,i-4)
        _field_window_distance!(getproperty(base,key),getproperty(diff,key),getproperty(ref,key),
            getproperty(trial,key),op,getproperty(ref,t),getproperty(trial,t),q,q==2)
    end
    return base
end

function _field_window_expand(ctx,base,diff,U,du)
    l = _field_window_lift(ctx,U,ctx.w.stride,real(last(ctx.w.lower)),du)
    isnothing(l) && return nothing
    fixed = map(x->x.*l.scale,base)
    difference = map((x,y)->x.*l.extra.+y.*(l.scale.+l.extra),base,diff)
    return (;fixed,difference,l)
end
