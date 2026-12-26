# Пробный вход Y=(n,p,U) приходит с заново рассчитанными Γ и двумя
# дисперсиями. На той же сетке измеряем I(Y) и два отклика. В нуле
# оба столбца равны f(1-f)Γ. При конечном поле используем тот столбец,
# который можно вычесть из соответствующей инжекции без потери знака.
function _area_constraint_control(enabled,driven,verify,boundary,charge,kinetic,limiter)
    enabled isa Bool && (!enabled || (driven && verify && boundary===:shared_paired &&
        !charge && !kinetic && limiter===:continuous)) ||
        throw(ArgumentError("совместный шаг требует общей цепи, парных переходов и непрерывной интерполяции"))
    return nothing
end

function _area_charge_columns(rows,weights)
    length(rows)==length(weights)>0 && all(>(0),weights) && abs(sum(weights)-1.)<=64eps() ||
        throw(ArgumentError("неверная мера ограничения прямого числа"))
    total(k) = sum(a*r[k] for (r,a) in zip(rows,weights))
    d,loss,gain = total(:direct),total(:vacancy),total(:thermal)
    all(isfinite,(d,loss,gain)) && min(d,loss,gain)>=-1.e-10 ||
        throw(ArgumentError("неверные отклики прямого числа"))
    key = d>=1. ? :vacancy : :thermal
    response = key===:vacancy ? loss : gain
    response>1.e-12 && abs(d-1.)<=response || throw(_FieldTransferRange(d-1.,gain,d))
    alpha = (d-1.)/response
    return (;key,before=d-1.,loss,gain,response,alpha)
end

function _area_charge_column(w,X,key)
    key in (:vacancy,:thermal) || throw(ArgumentError("столбец прямого числа"))
    weight,source = key===:vacancy ? (w.fb,X.n) : (w.f,X.p)
    B = similar(source)
    for (j,e) in enumerate(w.centre)
        @views B[:,:,j,:] .= weight[e].*source[:,:,j,:]
    end
    return B
end

# Различаем множитель переноса alpha и отношение полных следов lambda.
# R=F(X)-X, X=Y-alpha*q. Тогда F(X)-Y=R-alpha*q. В согласованной
# цепи сумма ℓ(R) исчезает независимо от близости X к решению.
function _area_constraint_trace(ctx,point,B,input)
    (;p,w) = ctx
    (;data,fresh) = point
    scale = 0.
    for k in 1:p.nk
        weight = p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
        for e in 1:length(w.centre)
            b = view(B,:,:,e,k)
            scale += weight*real(dot(b,view(data.P,:,:,e,k))+dot(b,view(data.L,:,:,e,k)))
        end
    end
    rhs,den = _field_drive(ctx,(;used=input,fresh,data))
    return (;scale,signed=sum(rhs),reference=sum(den))
end

function _area_constrained_row!(store,c,sample,choice)
    (;j,part,p) = c
    Y = _area_read_state(store,j,c,part)
    B = _area_charge_column(c.w,Y,choice.key)
    X = (;Y...,n=Y.n.-choice.alpha.*B,p=Y.p.+choice.alpha.*B)
    width = _field_norm_ratio(X.n+X.p,Y.n+Y.p,p.wk)
    width<=1.e-10 || error("изменилась ширина при переносе")
    (;point,obs) = _area_shared_measure(c,X)
    direct = sample.direct-choice.alpha*sample[choice.key]
    abs(direct-obs.metrics.I)<=1.e-10 || error("не воспроизведён отклик прямого числа")
    check = _area_constraint_trace(c,point,B,Y)
    store.put(:n,j,0,X.n)
    store.put(:p,j,0,X.p)
    store.put(:fresh_n,j,0,point.fresh.n)
    store.put(:fresh_p,j,0,point.fresh.p)
    rn = _field_norm_ratio(Y.n,point.fresh.n,p.wk)
    rp = _field_norm_ratio(Y.p,point.fresh.p,p.wk)
    return (;obs,check,rn,rp,width)
end

function _area_constrained!(store,ctx,op,sub,kT,root,nodes,workers)
    weights = [u.weight for u in nodes]
    get(ctx,:drive_boundary,:window)===:shared_paired && !iszero(get(ctx,:drive_shift,0)) &&
        iszero(root.roots) || throw(ArgumentError("неверные границы для прямого числа"))
    parts = [(;sub...,phase=sub.phase+u.phase) for u in nodes]
    samples = [_area_charge_sample(store,ctx,op,parts[j],root,kT,j,workers;directions=true)
        for j in eachindex(nodes)]
    choice = _area_charge_columns(samples,weights)
    rows = map(eachindex(nodes)) do j
        part = parts[j]
        w = _field_split_weights(part,root.mu,kT,ctx.drive_shift)
        c = (;ctx...,op,w,part,root,kT,j,workers)
        _area_constrained_row!(store,c,samples[j],choice)
    end
    after = _area_shared_total(ctx,root,[r.obs for r in rows],weights)
    m = after.metrics
    abs(m.I-1.)<=1.e-10 && m.psd>=-1.e-10 ||
        error("не пройдены число и положительность при общей подготовке")
    total(k) = sum(a*r.check[k] for (r,a) in zip(rows,weights))
    scale,reference = total(:scale),total(:reference)
    isfinite(reference) && reference>0 && isfinite(scale) && scale>eps()*reference ||
        throw(ArgumentError("неизмеримый столбец в полном кинетическом следе"))
    lambda = m.signed/scale
    gap = total(:signed)-m.signed+choice.alpha*scale
    abs(gap)<=1.e-6 || error("нарушено тождество изменения следа")
    absolute = sum(a*sum(abs,r.obs.rhs) for (r,a) in zip(rows,weights))
    info = (;choice...,scale,reference,lambda,gap,absolute,
        raw_n=maximum(s->s.raw_n,samples),raw_p=maximum(s->s.raw_p,samples),
        raw_width=maximum(s->s.raw_width,samples),width_change=maximum(s->s.width,rows),
        input_n=maximum(s->s.rn,rows),input_p=maximum(s->s.rp,rows))
    return (;after,info,samples)
end

# Пробу сравниваем с обычным этапом формирования выходных данных.
# Этот этап заново решает обе кинетики и Пуассон от записанных X.
function _area_constraint_report(probe,result)
    (;after,info,samples) = probe
    m = after.metrics
    all(k->abs(result.metrics[k]-m[k])<=1.e-10,(:I,:H,:L1,:wn,:wp,:width,:rP,:dU,:psd)) &&
        abs(result.metrics.I-1.)<=1.e-10 && result.metrics.psd>=-1.e-10 &&
        norm(vec(sum(result.data.I;dims=2))-after.profile,1)<=1.e-10 &&
        maximum(abs,result.fresh.U-after.U)<=1.e-10 &&
        maximum(abs,result.currents.current-after.currents.current)<=1.e-8 ||
        error("не воспроизведён совместный шаг с прямым числом")
    return (;info...,m.rhs,m.signed,m.max_trace,positions=samples)
end
