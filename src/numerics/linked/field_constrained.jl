# Контроль на исходном двухконтурном операторе одного сдвига сетки.
# Сохраняем обе линии r,h в неизвестных, старое восстановление спектра,
# исходную пару сеток и отдельный результат Пуассона по T+D. На вход
# следующего шага идёт U, полученный от прямого профиля I.
function _field_direct_result(ctx,X,el,pair,radial;previous=nothing,audit=false)
    (;lo,hi) = pair
    (;p,w) = ctx
    state = _field_map_result(ctx,X,el,lo,hi;fit=false,previous,audit,window=nothing,
        measure=nothing,integrand=identity,radial)
    raw = _field_density(p,w,lo,hi;integrals=true)
    profile = vec(sum(reshape(raw.zero_measure.I,p.nz,p.nk);dims=2))
    abs(sum(profile)-state.charge.direct_number)<=1.e-10 ||
        error("не воспроизведён прямой профиль поля")
    U,gauss = _field_poisson(el,X.U,p.target_dimless,profile)
    fresh = (;state.fresh...,U)
    return (;state...,fresh,gauss,profile,complement=(;state.gauss,state.fresh.U))
end

function _field_direct_map(ctx,X,el;radial=nothing,previous=nothing,audit=false)
    _field_check_input(ctx,X)
    pair = isnothing(radial) ? _field_map_lines(ctx,X) : _field_ring_pair(ctx,radial,X)
    return _field_direct_result(ctx,X,el,pair,radial;previous,audit)
end

# Пробный столбец q=(B,−B) определяется знаком избытка прямого числа.
# После переноса пересчитываем обе линии, оба контакта и оба источника.
# Перенос не встраивается в свободную подстановку.
function _field_constrained_probe(ctx,Y,el;radial=nothing,previous=nothing)
    _field_shared(ctx) && _field_paired(ctx) && !iszero(ctx.w.stride) ||
        throw(ArgumentError("для прямого числа нужна общая полевая цепь с парными коллизиями"))
    _field_check_input(ctx,Y)
    (;p,w) = ctx
    pair = isnothing(radial) ? _field_map_lines(ctx,Y;fit=true) :
        _field_ring_pair(ctx,radial,Y;fit=true)
    raw = _field_direct_result(ctx,Y,el,pair,radial;previous)
    sheet(i) = _field_source_sheet(p,w,pair.lo,i)
    sample = (;direct=raw.charge.direct_number,vacancy=sheet(3),thermal=sheet(4))
    choice = _area_charge_columns([sample],[1.])
    B = _area_charge_column(w,Y,choice.key)
    X = (;Y...,n=Y.n.-choice.alpha.*B,p=Y.p.+choice.alpha.*B)
    width_change = _field_norm_ratio(X.n+X.p,Y.n+Y.p,p.wk)
    width_change<=1.e-10 || error("изменилась ширина при переносе")
    after = _field_direct_map(ctx,X,el;radial,previous)
    abs(after.charge.direct_number-1.)<=1.e-10 ||
        error("не воспроизведено прямое число поля")
    (;scale,reference,signed) = _area_constraint_trace(ctx,after,B,Y)
    isfinite(reference) && reference>0 && isfinite(scale) && scale>eps()*reference ||
        throw(ArgumentError("неизмеримый столбец в полном кинетическом следе"))
    rhs,_ = _field_drive(ctx,after)
    total = sum(rhs)
    gap = signed-total+choice.alpha*scale
    abs(gap)<=1.e-6 || error("нарушено тождество изменения следа")
    info = (;choice...,scale,reference,lambda=total/scale,gap,signed=total,absolute=sum(abs,rhs),
        rhs=norm(rhs),width_change,raw_n=raw.errors.r_n,raw_p=raw.errors.r_p,
        raw_width=raw.errors.r_width,input_n=_field_norm_ratio(Y.n,after.fresh.n,p.wk),
        input_p=_field_norm_ratio(Y.p,after.fresh.p,p.wk))
    return (;raw,after,info)
end
