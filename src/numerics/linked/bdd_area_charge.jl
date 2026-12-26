# Прямой интеграл одного источника по центральной полосе. Каналы
# 3 и 4 взвешены на энергии источника до прохода через контакты.
function _field_source_sheet(p,w,lo,channel)
    d=lo.kinetics[channel].density
    value=0.
    for k in 1:p.nk
        a=p.spin_degeneracy*p.wk[k]*w.step/(2π*p.target_dimless)
        for e in w.centre, i in 1:p.nz
            value+=a*d[i,e,k]
        end
    end
    return value
end

# Один шаг полевой подготовки. Резольвента одна для обеих инжекций
# и для пробного источника f(E)p, включая обе соседние части цепи.
function _area_charge_sample(store,ctx,op,part,root,kT,j,workers;directions=false)
    (;basis,p)=ctx
    w=_field_split_weights(part,root.mu,kT,ctx.drive_shift)
    X=_area_read_state(store,j,ctx,part)
    _field_injection_axes(X.n,X.p,part.y,workers)
    sigma=_field_full_sigma(X)
    sources=_field_sources(X,w)
    lo=_bdd_ring_line(ctx) do block,_
        _field_chain(block,basis,w.lower,sigma,root.U,w.step,w.stride,workers;
            sources,fit=true,shared_contacts=_field_shared(ctx))
    end
    # В канале 4 f взята при энергии источника до сдвига контакта.
    sheet(channel) = _field_source_sheet(p,w,lo,channel)
    pair=(;kinetics=(lo.kinetics[1],lo.kinetics[2]))
    fresh=_field_energy_inject(op,w,part,root.mu,kT,pair,workers;paired=_field_paired(ctx))
    measured=(;direct=sheet(1),thermal=sheet(4),
        raw_n=_field_norm_ratio(X.n,fresh.n,p.wk),raw_p=_field_norm_ratio(X.p,fresh.p,p.wk))
    directions || return measured
    # Третий источник тоже взвешен до прохода через контакты.
    return (;measured...,vacancy=sheet(3),
        raw_width=_field_norm_ratio(X.n+X.p,fresh.n+fresh.p,p.wk))
end

function _area_charge_fraction(direct,thermal)
    all(isfinite,(direct,thermal)) && min(direct,thermal)>=-1e-10 ||
        throw(ArgumentError("неверный прямой отклик инжекций"))
    before=direct-1.
    if abs(before)<=1e-14
        return (;before,thermal,channel=:none,response=0.,amount=0.)
    end
    # Избыток можно снять долей n. При недостатке долю всей p брать
    # нельзя, так как она заселяет и верхний хвост полосы.
    channel,response=before>0 ? (:occupied,direct) : (:thermal,thermal)
    response>1e-12 && abs(before)<=response || throw(_FieldTransferRange(before,thermal,direct))
    return (;before,thermal,channel,response,amount=-before/response)
end

function _area_charge!(store,ctx,op,sub,kT,root,nodes,workers)
    direct=thermal=raw_n=raw_p=0.
    for (j,u) in enumerate(nodes)
        part=(;sub...,phase=sub.phase+u.phase)
        q=_area_charge_sample(store,ctx,op,part,root,kT,j,workers)
        direct+=u.weight*q.direct
        thermal+=u.weight*q.thermal
        raw_n=max(raw_n,q.raw_n)
        raw_p=max(raw_p,q.raw_p)
    end
    charge=_area_charge_fraction(direct,thermal)
    delta_n=delta_p=0.
    if !iszero(charge.amount)
        for (j,u) in enumerate(nodes)
            part=(;sub...,phase=sub.phase+u.phase)
            w=_field_split_weights(part,root.mu,kT,ctx.drive_shift)
            X=_area_read_pair(store,j,ctx,sub)
            N,P=similar(X.n),similar(X.p)
            for k in axes(N,4), (i,e) in enumerate(w.centre), b in axes(N,2), a in axes(N,1)
                n,p=X.n[a,b,i,k],X.p[a,b,i,k]
                change=charge.amount*(charge.channel===:occupied ? n : w.f[e]*p)
                N[a,b,i,k]=n+change
                P[a,b,i,k]=p-change
            end
            delta_n=max(delta_n,_field_norm_ratio(X.n,N,ctx.p.wk))
            delta_p=max(delta_p,_field_norm_ratio(X.p,P,ctx.p.wk))
            store.put(:n,j,0,N)
            store.put(:p,j,0,P)
        end
    end
    return (;charge...,raw_n,raw_p,delta_n,delta_p)
end
