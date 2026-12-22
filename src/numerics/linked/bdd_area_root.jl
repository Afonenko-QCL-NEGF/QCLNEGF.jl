# Для близкого начального U одна позиция даёт приближение по верхней
# линии и тепловой поправке BA. Решение проверяется и уточняется ниже
# на действительной оси по всей площади с положительными весами.
function _area_initial_potential(ctx,sub,kT,store,raw,nodes,workers)
    (;p,chain,basis,el)=ctx
    j=argmin([abs(v.phase) for v in nodes])
    part=(;sub...,phase=sub.phase+nodes[j].phase)
    X=_area_read_state(store,j,ctx,part)
    sigma=_field_full_sigma(X)
    U,mu=raw.U,raw.mu
    for _ in 1:15
        w=_field_split_weights(part,mu,kT,0)
        lo=_field_chain(chain,basis,w.lower,sigma,U,w.step,0,workers)
        hi=_field_chain(chain,basis,w.upper,X.h,U,w.step,0,workers)
        a=zeros(ComplexF64,p.nz,part.length)
        b=zeros(Float64,p.nz,part.length)
        for k in 1:p.nk,(l,e) in enumerate(w.centre)
            factor=-p.spin_degeneracy*p.wk[k]*w.step/(π*p.target_dimless)
            @views a[:,l] .+= factor .* hi.diagonal[:,e,k]
            @views b[:,l] .+= factor .* imag.(lo.diagonal[:,e,k])
        end
        ma=vec(sum(a;dims=1))
        mb=vec(sum(b;dims=1))
        function resid(q)
            g=_field_split_weights(part,q,kT,0)
            return imag(sum(ma.*g.Fy[g.centre]))+sum(mb.*g.B[g.centre])-1
        end
        resid(mu-kT)<0<resid(mu+kT) || return U
        mu=find_zero(resid,(mu-kT,mu+kT),Bisection())
        g=_field_split_weights(part,mu,kT,0)
        profile=imag.(a*g.Fy[g.centre])+b*g.B[g.centre]
        next,G=_field_poisson(el,U,p.target_dimless,profile)
        G.r_P<1.e-12 && G.delta_U<1.e-12 && abs(G.mean)<1.e-11 && return U
        U=next
    end
    return U
end

function _area_diagonals!(A,energy,ctx,sub,kT,U,mu,store,nodes,j,workers)
    (;p,chain,basis)=ctx
    u=nodes[j]
    part=(;sub...,phase=sub.phase+u.phase)
    w=_field_split_weights(part,mu,kT,0)
    X=_area_read_pair(store,j,ctx,sub)
    _field_injection_axes(X.n,X.p,sub.y,workers)
    _field_energy_defect(X.n,X.p,w).kms<=1e-10 ||
        throw(ArgumentError("не пройдена тепловая связь инжекций"))
    r=_area_read(store.get,:r,j,0,ctx,sub)
    s=_field_full_sigma((;r,X...))
    lo=_field_chain(chain,basis,w.lower,s,U,w.step,0,workers)
    q=length(nodes)
    for (l,e) in enumerate(w.centre)
        i=q*(l-1)+j
        energy[i]=real(w.lower[e])
        for k in 1:p.nk
            factor=-u.weight*p.spin_degeneracy*p.wk[k]*w.step/(π*p.target_dimless)
            @views A[:,i] .+= factor .* imag.(lo.diagonal[:,e,k])
        end
    end
    return nothing
end

function _area_neutral(ctx,sub,kT,store,raw,nodes,workers)
    U=_area_initial_potential(ctx,sub,kT,store,raw,nodes,workers)
    energy=zeros(sub.length*length(nodes))
    A=zeros(ctx.p.nz,length(energy))
    for roots in 1:20
        fill!(A,0.)
        for j in eachindex(nodes)
            _area_diagonals!(A,energy,ctx,sub,kT,U,raw.mu,store,nodes,j,workers)
        end
        (;mu,profile)=_field_frozen_mu(A,energy,kT)
        next,G=_field_poisson(ctx.el,U,ctx.p.target_dimless,profile)
        G.r_P<=1e-10 && abs(G.mean)<=1e-10 && G.delta_U<=1e-10 &&
            return (;U,mu,profile,roots)
        U=next
    end
    error("при заданной Γ не сошёлся потенциал на общей квадратуре")
end
