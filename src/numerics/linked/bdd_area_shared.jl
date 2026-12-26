# Предиктор по заполнениям на общей энергетической мере. Глобальное
# ограничение относится к прямому числу. Γ, дисперсия и U фиксированы
# до конца пробы. Измеряем следующий U по профилю этой же подстановки.
function _area_shared_context(ctx,op,sub,root,kT,j,u,workers)
    get(ctx,:drive_boundary,:window)===:shared_paired &&
        !iszero(get(ctx,:drive_shift,0)) && iszero(root.roots) ||
        throw(ArgumentError("нужна общая полевая цепь с парными коллизиями"))
    part = (;sub...,phase=sub.phase+u.phase)
    w = _field_split_weights(part,root.mu,kT,ctx.drive_shift)
    tile = _field_radial_tile(part.length,part.pad)
    scatter = _field_scatter_plan(op,part,w.lower,root.mu,kT;tile)
    return (;ctx...,op,w,scatter,part,root,kT,j,workers)
end

function _area_shared_measure(ctx,X)
    (;op,w,part,root,kT,workers) = ctx
    _field_injection_axes(X.n,X.p,part.y,workers)
    state = (;X...,root.U,root.mu)
    (;lo,result) = _bdd_causal_sample(ctx,op,part,kT,state,workers,:free)
    L,P = map(t->view(t.green,:,:,w.centre,:),lo.kinetics)
    point = (;result.used,result.fresh,data=(;L,P))
    rhs = first(_field_drive(ctx,point))
    obs = (;result.metrics,result.data,result.currents,rhs)
    return (;point,obs)
end

# Исходная полоса и LU принадлежат только одной позиции. Между
# позициями сохраняются векторы семейства и измеренные наблюдаемые.
function _area_shared_prepare(store,ctx,band_budget;equilibrate=false)
    X = _area_read_state(store,ctx.j,ctx,ctx.part)
    (;point,obs) = _area_shared_measure(ctx,X)
    model = _field_shared_matrix(ctx,point;band_budget,equilibrate)
    family = _field_shared_family(ctx,point,model)
    box = _field_shared_limits(ctx,X,model)
    (;original,lu,band,groups) = model.layout
    return (;obs,family,box,band,groups,bytes=Int(original+lu))
end

function _area_shared_total(ctx,root,observations,weights)
    length(observations)==length(weights)>0 && all(>(0),weights) &&
        abs(sum(weights)-1)<=64eps(Float64) || throw(ArgumentError("мера позиций поля"))
    data = map(zero,first(observations).data)
    total = nothing
    norm2 = signed = 0.
    for (q,θ) in zip(observations,weights)
        for k in keys(data)
            data[k] .+= θ.*q.data[k]
        end
        total = _bdd_add_currents!(total,q.currents,θ)
        norm2 += θ*sum(abs2,q.rhs)
        signed += θ*sum(q.rhs)
    end
    profile = vec(sum(data.I;dims=2))
    U,G = _field_poisson(ctx.el,root.U,ctx.p.target_dimless,profile)
    peak(k) = maximum(q->q.metrics[k],observations)
    metrics = (;I=sum(data.I),H=sum(data.T+data.D),L1=norm(data.T+data.D-data.I,1),
        rP=G.r_P,mean=G.mean,dU=G.delta_U,wn=peak(:wn),wp=peak(:wp),width=peak(:width),
        psd=minimum(q->q.metrics.psd,observations),rhs=sqrt(norm2),signed,
        max_trace=maximum(q->abs(sum(q.rhs)),observations))
    return (;data,profile,U,metrics,currents=_bdd_area_currents(total))
end

function _area_shared_plan(store,ctx,op,sub,kT,root,nodes,workers;band_budget,equilibrate=false)
    weights = [u.weight for u in nodes]
    rows = map(eachindex(nodes)) do j
        c = _area_shared_context(ctx,op,sub,root,kT,j,nodes[j],workers)
        _area_shared_prepare(store,c,band_budget;equilibrate)
    end
    before = _area_shared_total(ctx,root,[r.obs for r in rows],weights)
    answer = _field_shared_minimum([r.family for r in rows],weights,1-before.metrics.I)
    return (;before,answer,weights,rows)
end

function _area_shared_pair(ctx,X,x)
    dn = _field_shared_direction(ctx,X,x)
    n,p = X.n+dn,X.p-dn
    _field_injection_axes(n,p,ctx.part.y,ctx.workers)
    return (;n,p)
end

function _area_shared_after(store,ctx,row,solution)
    X = _area_read_state(store,ctx.j,ctx,ctx.part)
    pair = _area_shared_pair(ctx,X,solution.x)
    (;obs) = _area_shared_measure(ctx,(;X...,pair...))
    delta_n = _field_norm_ratio(X.n,pair.n,ctx.p.wk)
    delta_p = _field_norm_ratio(X.p,pair.p,ctx.p.wk)
    delta_width = _field_norm_ratio(X.n+X.p,pair.n+pair.p,ctx.p.wk)
    number_error = obs.metrics.I-row.obs.metrics.I-solution.direct
    unmodified = norm(row.obs.rhs)
    return (;obs,delta_n,delta_p,delta_width,number_error,unmodified)
end

# При диагностике хранилище не меняется. Никакая проба не считается
# свободным шагом. Несовместимое окаймление запрещает подбор заполнений.
function _area_shared_trial(store,ctx,op,sub,kT,root,nodes,workers,plan;fraction=1.)
    weights = [u.weight for u in nodes]
    weights==plan.weights || throw(ArgumentError("изменилась мера позиций поля"))
    bound = _field_shared_bounded([r.box for r in plan.rows],weights,plan.answer;fraction)
    bound.ok || return (;bound,ok=false)
    rows = map(eachindex(nodes)) do j
        c = _area_shared_context(ctx,op,sub,root,kT,j,nodes[j],workers)
        _area_shared_after(store,c,plan.rows[j],bound.result[j])
    end
    after = _area_shared_total(ctx,root,[r.obs for r in rows],weights)
    error = after.metrics.I-plan.before.metrics.I-bound.target
    peak(k) = maximum(q->abs(q[k]),rows)
    ok = max(abs(error),peak(:number_error),peak(:delta_width))<=1e-10 &&
        after.metrics.psd>=-1e-10
    return (;after,rows,ok,bound,error,delta_n=peak(:delta_n),delta_p=peak(:delta_p),
        delta_width=peak(:delta_width))
end
