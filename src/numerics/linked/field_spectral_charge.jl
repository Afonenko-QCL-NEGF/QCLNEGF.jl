# Подстановка при неизменных нижних источниках, U, реальной сетке,
# фононных сдвигах и полосе интеграла Коши. Вторая верхняя Σ решается
# заново. Единственная функция Ферми для L в поле не предполагается.
function _field_spectral_lower(ctx,X)
    (;p,chain,basis,w,workers) = ctx
    sources = _field_sources(X,w)
    lo = _field_chain(chain,basis,w.lower,_field_full_sigma(X),X.U,w.step,w.stride,
        workers;sources)
    I0,FA = zeros(p.nz,p.nk),zeros(p.nz,p.nk)
    for k in 1:p.nk, e in w.centre
        a = p.spin_degeneracy*p.wk[k]*w.step/(2π*p.target_dimless)
        for i in 1:p.nz
            I0[i,k] += a*lo.kinetics[1].density[i,e,k]
            FA[i,k] -= 2a*w.F[e]*imag(lo.diagonal[i,e,k])
        end
    end
    return (;lo,I0,FA)
end

# На обеих высотах одна и та же F. Смещение узлов меняет относительную
# фазу двух горизонталей, но не номера энергии в сохранённых L и P.
function _field_spectral_plan(ctx,kT)
    (;thermal,rule,w) = ctx
    second = thermal.contour.rules[2]
    rr = second.report
    rr.first==rule.first && rr.length==rule.length && rr.step==rule.step &&
        rr.pad==rule.pad && rr.passed && rr.free_count>=8 ||
        throw(ArgumentError("изменилась вторая линия нулевой опоры"))
    r = (;rule...,phase=rr.phase,y=rr.y)
    plan = _spectral_rules(r,rule,thermal.mu,kT)
    upper = _field_split_weights(r,thermal.mu,kT,w.stride)
    cutoff = min(π,2rule.y*rule.step/rule.tau)
    disp = _field_dispersion_plan(length(w.lower),r.y;phase=rule.phase-r.phase,cutoff)
    return (;plan,upper,disp,second)
end

function _field_spectral_summary(ctx,kin,high,low,plan,w1)
    (;p,w) = ctx
    weights = (p.spin_degeneracy/p.target_dimless) .* p.wk
    function line(diagonal,axis)
        return -imag.(view(diagonal,:,axis.centre,:))
    end
    a = (;rule=plan.low,spectrum=line(low.diagonal,w1))
    b = (;rule=plan.high,spectrum=line(high.diagonal,w))
    split = linked_two_height_charge(a,b,plan.μ,plan.kT,weights)
    q = _spectral_kinetic(split,kin.I0,kin.FA)
    old = _field_density(p,w,kin.lo,high)
    ref = _contour_density(low.diagonal,w1.upper,plan.low,plan.μ,plan.kT,weights)
    anchor = _contour_density(high.diagonal,w.upper,plan.high,plan.μ,plan.kT,weights)
    thermal_L1 = norm(vec(split.by_ring)-ref.by_ring,1)
    closure_L1 = norm(vec(q.by_ring-old.by_ring)-
        (vec(split.by_ring)-anchor.by_ring),1)
    return (;q,old,thermal_L1,closure_L1)
end

# Эту оценку нельзя выдавать за независимую проверку полной кинетики.
# При расхождении ReΣ фиксируем причину и величину до смены входа.
@views function _field_spectral_trial(ctx,X,kT;observe=identity)
    (;w,p,chain,basis,op,thermal,workers,scatter) = ctx
    iszero(w.stride) && throw(ArgumentError("для равновесия используются обе тепловые линии"))
    (;plan,upper,disp,second) = _field_spectral_plan(ctx,kT)
    r = plan.low
    reference = _field_chain(chain,basis,upper.upper,second.used,thermal.potential,r.step,0,
        workers;projected_only=true)
    fixed = _field_reference(thermal,upper.upper,upper.By,reference.green)
    kin = _field_spectral_lower(ctx,X)
    high = _field_chain(chain,basis,w.upper,X.h,X.U,w.step,w.stride,workers)
    state = (;used=X,data=_field_data(ctx,X,kin.lo,high))
    D,delta = _field_mass_lower(ctx,state,0,disp)
    H = X.h
    previous = nothing
    count = 0
    for steps in 1:82
        low = _field_chain(chain,basis,upper.upper,H,X.U,r.step,w.stride,workers)
        change = reshape(upper.Fy,1,1,:,1) .* (low.green.-reference.green)
        a = _field_dispersion(disp,change,D,workers)
        a.upper .+= fixed .+ reshape(upper.Fy.-.5,1,1,:,1).*low.green
        fresh = _field_scatter(scatter,op,low.green,a.upper,:upper,workers)
        fresh .-= delta.upper[:,:,w.centre,:]
        rs = _matsubara_relative(fresh,H)
        rg = isnothing(previous) ? Inf : _matsubara_relative(previous,low.green)
        count = max(rs,rg)<=1e-8 ? count+1 : 0
        observe((;stage=:spectral_charge,steps,rs,rg,count))
        if count>=8 && max(rs,rg)<=1e-12
            inner,weighted = _field_mass_inner(ctx,state,a,delta,0)
            minimum_psd = min(_matsubara_minimum(H),_matsubara_minimum(fresh))
            jump = max(a.jump_error,delta.jump_error)
            q = _field_spectral_summary(ctx,kin,high,low,plan,upper)
            r_profile = norm(q.q.by_ring-q.old.by_ring,1)
            reason = max(inner,weighted)>1e-8 ? :inner : minimum_psd < -1e-10 ? :psd :
                jump>1e-10 ? :jump : q.closure_L1>1e-10 ? :closure :
                max(q.thermal_L1,r_profile,abs(q.q.number-1))>1e-10 ?
                :density : :ok
            stats = (;steps,count,rs,rg,inner,weighted,minimum_psd,jump,r_profile,reason)
            return (;status=reason===:ok ? :conditional : :unresolved,stats,q...,
                physical_validation=:pending)
        end
        previous = low.green
        H = fresh
    end
    return (;status=:unresolved,stats=(;reason=:upper),physical_validation=:pending)
end
