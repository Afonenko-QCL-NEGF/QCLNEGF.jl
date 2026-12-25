# При фиксированных Γ, дисперсии и U перераспределение источников
# не меняет ни одной запаздывающей резольвенты. Производная каждой
# кинетики содержит собственный источник и оба контактных отклика.
function _field_shared_direction(ctx,X,x)
    (;p,w) = ctx
    n,nk = length(w.centre),p.nk
    x isa AbstractVector{<:Real} && length(x)==nk*n && all(isfinite,x) ||
        throw(ArgumentError("направление по ячейкам поля"))
    d = similar(X.n)
    for k in 1:nk, j in 1:n
        b = x[k+nk*(j-1)]
        @views d[:,:,j,k] .= b .* (X.n[:,:,j,k] .+ X.p[:,:,j,k])
    end
    return d
end

function _field_shared_response(ctx,X,dn;radial=get(ctx,:radial,nothing))
    get(ctx,:drive_boundary,:window)===:shared_paired ||
        throw(ArgumentError("отклик требует общих границ и парных коллизий"))
    (;p,w,workers,op,scatter) = ctx
    size(dn)==size(X.n)==size(X.p)==(p.r,p.r,length(w.centre),p.nk) ||
        throw(DimensionMismatch("оси отклика источника"))
    eltype(dn)===ComplexF64 && all(isfinite,dn) ||
        throw(ArgumentError("неверный источник отклика"))
    p.wk==op.wk || throw(ArgumentError("разные меры источников и переходов"))
    sigma = _field_full_sigma(X)
    used = (;n=dn,p=-dn)
    sources = _field_sources(used,w)
    lo = _bdd_ring_line((;chain=ctx.chain,radial)) do block,_
        _field_chain(block,ctx.basis,w.lower,sigma,X.U,w.step,w.stride,workers;
            sources,shared_contacts=true)
    end
    function scatter_rate(i,kind)
        G = _field_rate_input(lo.kinetics[i].green,w.centre,true)
        return _field_scatter(scatter,op,G,nothing,kind,workers)
    end
    fresh = (;n=scatter_rate(1,:n),p=scatter_rate(2,:p))
    L,P = map(t->view(t.green,:,:,w.centre,:),lo.kinetics)
    profile = zeros(p.nz)
    for k in 1:p.nk
        a = p.spin_degeneracy*p.wk[k]*w.step/(2π*p.target_dimless)
        for e in w.centre, i in 1:p.nz
            profile[i] += a*lo.kinetics[1].density[i,e,k]
        end
    end
    return (;used,fresh,data=(;L,P),profile,direct=sum(profile))
end

# u = ℓₓ(R) до суммирования по кольцам и энергии. Для A = −u′
# нужны оба члена, в том числе производная функционала вдали от корня.
function _field_shared_action(ctx,state,dn;radial=get(ctx,:radial,nothing))
    d = _field_shared_response(ctx,state.used,dn;radial)
    fixed,_ = _field_drive(ctx,(;d.used,d.fresh,state.data))
    moving,_ = _field_drive(ctx,(;state.used,state.fresh,d.data))
    return (;A=.-fixed.-moving,fixed,moving,d.direct,d.profile)
end

# Столбец окаймления q=(wΓ,−wΓ), w=f(1−f). Действие ℓ(q)
# учитывает измеренные L и P в данном состоянии, без внесения поправки.
function _field_shared_border(ctx,state)
    (;w,p) = ctx
    rhs,den = _field_drive(ctx,state)
    x = repeat(w.f[w.centre].*w.fb[w.centre];inner=p.nk)
    c = x .* den
    scale = sum(c)
    isfinite(scale) && scale>0 || throw(ArgumentError("нулевой отклик окаймления"))
    return (;rhs,x,c,scale)
end
