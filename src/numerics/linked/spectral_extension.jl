# Независимое продолжение исходной тепловой линии, в единицах E₀.
# Внутренние узлы U, μ, частоты и их веса остаются прежними.
# Минимум два сдвига LO с каждого конца, как в _field_mass_rule.
function _spectral_zero_extension(ctx,kT;extra=0,observe=identity)
    (;thermal,chain,basis,op,workers,rule) = ctx
    iszero(ctx.w.stride) && extra isa Int && extra>=0 ||
        throw(ArgumentError("для теплового продолжения требуется нулевое поле"))
    base,head = _field_mass_rule(ctx)
    g = Base.checked_add(head.guard,Base.checked_mul(extra,rule.pad))
    r = (;base...,first=Base.checked_sub(rule.first,g),
        length=Base.checked_add(rule.length,Base.checked_mul(2,g)))
    w = _field_split_weights(r,thermal.mu,kT,0)
    rows = ctx.w.centre .+ g
    ctx.w.upper==w.upper[g+1:end-g] ||
        throw(ArgumentError("изменились узлы исходной верхней линии"))
    plan = _contour_plan(op,r,w.upper,thermal.mu,kT)
    ref = _field_mass_zero(ctx,r,w,kT,g,plan,observe)
    isnothing(ref) && return (;status=:unresolved,reason=:thermal,guard=g)
    hi = _field_chain(chain,basis,w.upper,ref.H,thermal.potential,r.step,0,workers)
    inner = _matsubara_relative(hi.green,ref.Y)
    inner<=1.e-10 || return (;status=:unresolved,reason=:green,guard=g,inner)
    return (;status=:conditional,guard=g,inner,steps=ref.thermal_steps,
        free_count=ref.thermal_free,h=ref.H,diagonal=hi.diagonal[:,rows,:],
        physical_validation=:pending)
end
