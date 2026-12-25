# В цепи с полем инжекция соседей может существовать за пределами
# окна самоэнергий. Удаляем только непарные коллизии с этой полосой.
# Статические процессы и измерения в цепи остаются неизменными.
@views function _field_outer_rates(ctx,L,P,weights)
    (;p,chain,w,workers,scatter) = ctx
    (;Q,pairs,shifts) = scatter
    pad,ng = maximum(shifts),length(shifts)
    n,nk,r = length(w.centre),p.nk,p.r
    # При общей цепи источник способен достичь всей внешней полосы.
    depth = _field_shared(ctx) && !iszero(w.stride) ? pad :
        min(pad,(chain.periods÷2)*abs(w.stride))
    shape = (r,r,n,nk)
    dn,dp = zeros(ComplexF64,shape),zeros(ComplexF64,shape)
    depth==0 && return dn,dp
    # Общий индекс внешней энергии от края. Первая половина слева.
    X,Y = ntuple(_->Array{ComplexF64}(undef,length(pairs),nk,2depth),2)
    count = 2depth*nk
    slots = _matsubara_resolvent_workers(workers,count)
    N._production_worker_ranges!(count,slots;nested=true) do _,lo,hi
        tmp = Matrix{ComplexF64}(undef,size(Q))
        block = Matrix{ComplexF64}(undef,size(Q,1),size(Q,1))
        for row in lo:hi
            k,a = mod1(row,nk),cld(row,nk)
            e = a<=depth ? pad+1-a : pad+n+(a-depth)
            for (u,z) in ((L,X),(P,Y))
                mul!(tmp,Q,u[:,:,e,k])
                mul!(block,tmp,transpose(Q))
                for (i,(b,c)) in enumerate(pairs)
                    z[i,k,a] = block[b,c]
                end
            end
        end
    end
    selected = [q for q in 1:n if q<=pad || q>n-pad]
    N._production_worker_ranges!(length(selected),min(workers,length(selected));nested=true) do _,lo,hi
        x,y = zeros(ComplexF64,length(pairs)),zeros(ComplexF64,length(pairs))
        B = Matrix{ComplexF64}(undef,size(Q,1),size(Q,1))
        for index in lo:hi, k in 1:nk
            q = selected[index]
            fill!(x,0.)
            fill!(y,0.)
            for g in 2:ng, s in (-1,1)
                e = q+s*shifts[g]
                1-depth<=e<=n+depth && !(1<=e<=n) || continue
                a = e<1 ? 1-e : depth+e-n
                m,b = .5*(1+s*scatter.t[g]),.5*(1-s*scatter.t[g])
                for l in 1:nk
                    ix = (l-1)*ng+g
                    @inbounds @simd for i in eachindex(x)
                        x[i] += (m*weights[i,ix,k])*X[i,l,a]
                        y[i] += (b*weights[i,ix,k])*Y[i,l,a]
                    end
                end
            end
            for (z,d) in ((x,dn),(y,dp))
                for (i,(a,b)) in enumerate(pairs)
                    B[a,b] = z[i]
                    B[b,a] = conj(z[i])
                end
                d[:,:,q,k] .= Hermitian(transpose(Q)*B*Q)
            end
        end
    end
    return dn,dp
end

function _field_outer_dispersion(ctx,dn,dp)
    pad = maximum(ctx.scatter.shifts)
    r,_,n,nk = size(dn)
    gamma = zeros(ComplexF64,r,r,n+2pad,nk)
    view(gamma,:,:,ctx.w.centre,:) .= dn .+ dp
    return _field_dispersion(ctx.disp,nothing,gamma,ctx.workers;zero_upper=true)
end

function _field_pair!(fresh,ctx,dn,dp,delta)
    rows = ctx.w.centre
    fresh.n .-= dn
    fresh.p .-= dp
    for k in axes(fresh.r,4), (q,e) in enumerate(rows)
        x = view(delta.real_axis,:,:,e,k)
        view(fresh.r,:,:,q,k) .-= .5 .* (x .+ x')
        view(fresh.h,:,:,q,k) .-= view(delta.upper,:,:,e,k)
    end
    return fresh
end

function _field_boundary_report(ctx,L,P,dn,dp,fresh,delta)
    (;p,w) = ctx
    removed = 0.
    for k in 1:p.nk, (j,e) in enumerate(w.centre)
        a = p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
        removed += a*real(dot(view(dn,:,:,j,k),view(P,:,:,e,k))-
            dot(view(dp,:,:,j,k),view(L,:,:,e,k)))
    end
    return (;n=norm(dn)/max(norm(fresh.n),floatmin(Float64)),
        p=norm(dp)/max(norm(fresh.p),floatmin(Float64)),removed_current=removed,
        dispersion=maximum(abs,delta.upper))
end
