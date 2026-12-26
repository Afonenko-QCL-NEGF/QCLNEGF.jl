# Строка прямого числа общая для всех позиций и классов сдвига.
# При свободном продолжении ничего из этой подготовки не применяется.
function _area_kinetic_control(enabled,budget,driven,verify,boundary,charge)
    enabled isa Bool && (enabled ?
        (driven && verify && boundary===:shared_paired && !charge &&
            budget isa Int && budget>0) : isnothing(budget)) ||
        throw(ArgumentError("кинетический шаг требует общей цепи, парных переходов и бюджета полосы"))
    return nothing
end

function _area_kinetic_row!(store,ctx,sub,j,row,linear,applied)
    X = _area_read_pair(store,j,ctx,sub)
    pair = _area_shared_pair(ctx,X,applied.x)
    delta_n = _field_norm_ratio(X.n,pair.n,ctx.p.wk)
    delta_p = _field_norm_ratio(X.p,pair.p,ctx.p.wk)
    delta_width = _field_norm_ratio(X.n+X.p,pair.n+pair.p,ctx.p.wk)
    delta_width<=1e-10 || error("при переносе заполнений изменилась ширина")
    store.put(:n,j,0,pair.n)
    store.put(:p,j,0,pair.p)
    m = row.obs.metrics
    # x в физических единицах, быстрый индекс k. Множители относятся
    # к системе до ограничения. Свежие невязки измеряются повторно.
    peak(key) = maximum(g->abs(g[key]),linear.groups)
    return (;j,applied.x,applied.direct,applied.active,applied.distance,row.box.frozen,
        before=m.I,raw_n=m.wn,raw_p=m.wp,raw_width=m.width,delta_n,delta_p,delta_width,
        row.band,row.bytes,row.groups,lambda=peak(:lambda),lambda_x=peak(:lambda_x),
        lambda_z=peak(:lambda_z),original=peak(:original),defect=peak(:defect),
        raw_x=peak(:raw_x),raw_z=peak(:raw_z))
end

function _area_kinetic!(store,ctx,op,sub,kT,root,nodes,workers,band_budget)
    plan = _area_shared_plan(store,ctx,op,sub,kT,root,nodes,workers;
        band_budget,equilibrate=true)
    (;before,answer,weights,rows) = plan
    bound = _field_shared_bounded([r.box for r in rows],weights,answer)
    bound.ok || throw(ArgumentError("нет допустимого переноса с общим прямым числом"))
    positions = map(eachindex(nodes)) do j
        c = _area_shared_context(ctx,op,sub,root,kT,j,nodes[j],workers)
        _area_kinetic_row!(store,c,sub,j,rows[j],answer.result[j],bound.result[j])
    end
    m = before.metrics
    return (;positions,before=m.I-1,m.H,m.rP,m.rhs,m.signed,m.max_trace,
        m.wn,m.wp,m.width,bound.target,bound.direct,bound.free,bound.alpha,bound.distance)
end

function _area_kinetic_check(m,kinetic,j)
    r = kinetic.positions[j]
    abs(m.I-r.before-r.direct)<=1e-10 && m.psd>=-1e-10 ||
        error("не воспроизведены отклик числа или положительность в позиции $j")
    return nothing
end
