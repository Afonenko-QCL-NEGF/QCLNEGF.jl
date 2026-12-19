# Диагностическое пересечение двух правил на одном состоянии. В промежутке
# между соседними энергиями переносим два PSD-источника с их тепловыми
# множителями. На прежних узлах ни один элемент входа не меняется.
@views function _field_pair_weave(middle,original)
    size(middle)==size(original) && ndims(original)==4 ||
        throw(DimensionMismatch("фазы имеют разные размеры"))
    r,s,n,nk=size(original)
    out=similar(original,r,s,2n,nk)
    out[:,:,1:2:end,:].=middle
    out[:,:,2:2:end,:].=original
    return out
end

function _field_pair_half(rule)
    rule.phase==.5 && rule.step>0 || throw(ArgumentError("ожидалась срединная сетка"))
    return (;rule...,phase=0.,first=2rule.first,length=2rule.length,pad=2rule.pad,
        step=rule.step/2,y=2rule.y)
end

@views function _field_pair_sources(X,old,half)
    old.lower==half.lower[2:2:end] && old.upper==half.upper[2:2:end] &&
        old.stride*2==half.stride && half.voltage==old.voltage ||
        throw(ArgumentError("сдвиг или высота не сохранены"))
    function extend(src,a=nothing,b=nothing)
        size(src,3)==length(old.centre) || throw(DimensionMismatch("ось источников"))
        r,s,n,nk=size(src)
        out=similar(src,r,s,2n,nk)
        out[:,:,2:2:end,:].=src
        for j in 1:n
            h=max(1,j-1)
            y=old.centre[j]
            x=old.centre[h]
            z=half.centre[2j-1]
            left=isnothing(a) ? .5 : .5*b[z]/a[x]
            right=isnothing(a) ? .5 : .5*b[z]/a[y]
            all(isfinite,(left,right)) && min(left,right)>0 ||
                throw(ArgumentError("вырожденная тепловая доля"))
            @. out[:,:,2j-1,:]=left*src[:,:,h,:]+right*src[:,:,j,:]
        end
        return out
    end
    return (;r=extend(X.r),n=extend(X.n,old.f,half.f),p=extend(X.p,old.fb,half.fb),
        h=extend(X.h),U=copy(X.U))
end

function _field_pair_context(p,chain,thermal,op,rule,kT,stride,S,H,midS,X,workers;
        observe=identity,max_steps=72,require_upper::Bool=true)
    other=(;rule...,phase=0.)
    mw=_field_split_weights(other,thermal.mu,kT,0)
    plan=_contour_plan(op,other,mw.upper,thermal.mu,kT)
    basis=_field_frame(chain)
    reference=_field_mass_zero((;thermal,chain,basis,op,workers,H0=H),other,mw,kT,0,plan,observe;
        max_steps)
    if isnothing(reference)
        require_upper && error("нет независимого решения опоры")
        return nothing
    end
    h2=_field_pair_half(rule)
    half=_field_context(p,chain,thermal,op,h2,kT,2stride,_field_pair_weave(midS,S),
        _field_pair_weave(reference.H,H),workers)
    # Отсечка гладкого слагаемого в физических единицах прежняя.
    cutoff=min(Float64(π),2rule.y*rule.step/rule.tau)/2
    disp=_field_dispersion_plan(length(half.w.lower),h2.y;cutoff)
    old=_field_split_weights(rule,thermal.mu,kT,stride)
    Y=_field_pair_sources(X,old,half.w)
    return (;ctx=(;half...,disp),input=Y,reference.thermal_steps,reference.thermal_free,cutoff)
end

function _field_pair_step(ctx,rule,X,electrostatics;observe=nothing)
    a=_field_ring_step(ctx,rule,X;observe)
    U,gauss=_field_poisson(electrostatics,X.U,ctx.p.target_dimless,a.charge.profile)
    # Если нарушена нейтральность, окаймлённое решение показывает реакцию
    # профиля. Ненулевую постоянную часть оставляем в residual и в числе.
    return (;a...,gauss,next=(;a.fresh...,U))
end
