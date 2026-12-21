# Положительная формула по t=κ² при постоянной Σ в каждом кольце.
# Внутренние веса дают среднее. Полная площадь и спин по-прежнему
# входят один раз в рассеяние и в измерение заряда.
struct _MatsubaraAnnular{T,C}
    parts::Vector{T}
    weights::Vector{Float64}
    check::C
end

function _matsubara_radial_chain(chain,U,κ,wk,order;workers=1)
    order isa Int && 0<=order<=128 || throw(ArgumentError("неверный порядок кольца"))
    iszero(order) && return _matsubara_chain(chain,U;workers)
    rule = _field_annular_rule(chain,κ,wk,order)
    parts = [_matsubara_chain(b,U;workers) for b in rule.blocks]
    check = (;frame_error=maximum(p->p.check.frame_error,parts),
        eigen_residual=maximum(p->p.check.eigen_residual,parts),
        centre_error=maximum(p->p.check.centre_error,parts))
    return _MatsubaraAnnular(parts,rule.weights,check)
end

function _matsubara_energy_interval(ctx::_MatsubaraAnnular)
    ranges = map(_matsubara_energy_interval,ctx.parts)
    return minimum(first,ranges),maximum(last,ranges)
end

function _matsubara_bare(ctx::_MatsubaraAnnular,μ,kT)
    occ = _matsubara_bare(first(ctx.parts),μ,kT)
    occ .*= first(ctx.weights)
    for i in 2:length(ctx.parts)
        occ .+= ctx.weights[i].*_matsubara_bare(ctx.parts[i],μ,kT)
    end
    return occ
end

# Каждый узел проходит исходные проверки до усреднения. В памяти
# достаточно первого результата и одного очередного, без массива по t.
function _matsubara_dyson(ctx::_MatsubaraAnnular,μ,omega,S;workers=1)
    base = _matsubara_dyson(first(ctx.parts),μ,omega,S;workers)
    (;G,diagonal,free,check) = base
    w = first(ctx.weights)
    G .*= w
    diagonal .*= w
    free .*= w
    for i in 2:length(ctx.parts)
        v = _matsubara_dyson(ctx.parts[i],μ,omega,S;workers)
        w = ctx.weights[i]
        G .+= w.*v.G
        diagonal .+= w.*v.diagonal
        free .+= w.*v.free
        b = v.check
        check = (;min_boundary=min(check.min_boundary,b.min_boundary),
            min_system=min(check.min_system,b.min_system),
            solve_residual=max(check.solve_residual,b.solve_residual),
            reciprocity=max(check.reciprocity,b.reciprocity),
            min_S=min(check.min_S,b.min_S),min_G=min(check.min_G,b.min_G))
    end
    # В файле наблюдается средняя G. Минимум спектра её потерь
    # сверяется именно по этой матрице, минимум по узлам сохраняем отдельно.
    inner = check.min_G
    average = _matsubara_minimum(G)
    average>=-1.e-10 || error("нарушена диссипация средней тепловой резольвенты")
    return (;G,diagonal,free,check=(;check...,min_G=average,min_node_G=inner))
end
