# Один и тот же X, включая обе инжекции из прошлого поколения. Повторно
# читаем все четыре матрицы из хранилища и передаём их полевому Дайсону.
# Подгонка числа, обновление Пуассона и дисперсии здесь запрещены.
function _area_transfer(store,ctx,op,part,kT,root,j,workers,direct)
    (;p,chain)=ctx
    w=_field_split_weights(part,root.mu,kT,get(ctx,:drive_shift,0))
    X=(;_area_read_state(store,j,ctx,part)...,root.U)
    for name in (:r,:n,:p,:h,:U)
        X[name]==direct.used[name] || throw(ArgumentError("изменён вход поля $name"))
    end
    field=(;ctx...,w,workers)
    radial=get(ctx,:radial,nothing)
    (;lo,hi)=isnothing(radial) ? _field_map_lines(field,X) : _field_ring_pair(field,radial,X)
    used,charge,transfer=_field_prepare(p,w,X,lo,hi,false;integrals=true)
    used===X && iszero(transfer.amount) || error("изменён вход свободной подстановки")
    # Отличная от прямого шага граница участка сдвига, в том числе
    # для малого окна и последнего неполного участка.
    tile=max(1,_field_radial_tile(part.length,part.pad)-1)
    plan=_field_scatter_plan(op,part,w.lower,root.mu,kT;tile=_bdd_workrows(part,tile))
    L,P=map(u->_field_rate_input(u.green,w.centre,_field_paired(ctx)),lo.kinetics)
    n=_bdd_transfer_scatter(plan,op,part,L,:n,workers,tile)
    u=_bdd_transfer_scatter(plan,op,part,P,:p,workers,tile)
    fresh=(;n,p=u)
    flow=_field_moments(p,w,chain,lo,hi,used,fresh)
    density=maximum(norm(charge.zero_measure[key]-vec(direct.data[key]),1)
        for key in keys(direct.data))
    current=maximum(norm(flow[key]-direct.currents[key],Inf) for key in (:current,:direct))
    power=maximum(abs(flow.balance[key]-direct.currents.balance[key])
        for key in (:used,:fresh,:field_plus_used,:field_plus_fresh,:seam_power))
    rn=_field_norm_ratio(n,direct.fresh.n,p.wk)
    rp=_field_norm_ratio(u,direct.fresh.p,p.wk)
    # Отдельный контроль воспроизведения. Запас относительно допусков
    # приёмки нужен уже на каждой позиции до суммирования по фазам.
    passed=max(density,rn,rp)<=1.e-12 && current<=1.e-9 && power<=1.e-12
    return (;j,part.phase,tile,density,rn,rp,current,power,passed)
end
