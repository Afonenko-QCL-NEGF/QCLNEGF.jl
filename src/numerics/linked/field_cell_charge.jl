# Диагностическое измерение. Ни одна величина отсюда не возвращается
# в итерацию, сглаживание или начальное состояние для поля.
function _field_cell_test(ctx,hi,g,lo,state,electrostatics,kT; spectrum=nothing,step=0)
    (;p,w,rule,thermal) = ctx
    G = view(hi.diagonal,:,w.centre .+ g,:)
    L,P = (view(lo.kinetics[j].density,:,w.centre,:) for j in 1:2)
    if !isnothing(spectrum)
        A = -2 .* imag.(view(lo.diagonal,:,w.centre,:))
        spectrum((;step,G,L,P,A))
    end
    if !(all(v->isfinite(v) && v>0,L) && all(v->isfinite(v) && v>0,P))
        return (;status=:unresolved,reason=:kinetics,minimum_L=minimum(L),minimum_P=minimum(P))
    end
    weights = (p.spin_degeneracy/p.target_dimless) .* p.wk
    test(j) = z->_contour_fermi((z-thermal.mu)/kT-j)*_contour_fermi((rule.cut-z)/rule.tau)
    tests = (test(0),test(-1),test(1))
    # Здесь три тепловые пробы используются только после получения
    # кинетического заряда. Они проверяют веса на гладких функциях.
    function exact(f)
        a = zeros(p.nz,p.nk)
        for k in 1:p.nk, i in 1:p.nz, j in axes(G,2)
            a[i,k] -= imag(f(w.upper[w.centre[j]]) * G[i,j,k])*(rule.step/π)*weights[k]
        end
        return a
    end
    reference = map(exact,tests)
    function measure(sigma,order,phase)
        q = linked_cell_charge(G,L,P,rule,weights;sigma,order,phase,tests)
        smooth = [norm(a-b,1) for (a,b) in zip(q.control,reference)]
        e = _spectral_electrostatics(q,state.charge.by_ring,p,electrostatics,state.used.U)
        return (;e...,smooth,sigma,order,phase)
    end
    a = measure(2.5,8,0.)
    b = measure(3.,9,.5)
    change = norm(a.by_ring-b.by_ring,1)
    direct = sum(weights[k]*sum(view(L,:,:,k)) for k in axes(L,3))*rule.step/(2π)
    closure = abs(direct-state.charge.direct_number)
    # Смена порядка и интерполяции — различающие контроли. Они не
    # ограничивают сверху ошибку квадратуры для неравновесного входа.
    reason = closure>1e-10 ? :closure :
        a.status!==:conditional || b.status!==:conditional ? :moments :
        max(maximum(a.smooth),maximum(b.smooth))>1e-10 ? :thermal :
        max(change,a.cubic_L1,b.cubic_L1)>1e-10 ? :sensitivity :
        !a.consistent || !b.consistent ? :density : :ok
    status = reason===:ok ? :conditional : :unresolved
    return (;status,reason,direct,closure,change,first=a,second=b,physical_validation=:pending)
end

# Для свободного нуля продолжаем только верхнюю решётку. Сохраняются
# оба источника вещественной оси и их исходные значения в запасе. При
# смене U и D верхняя самоэнергия обновляется ровно один раз за шаг.
function _field_zero_cell_plan(ctx,kT,observe)
    (;thermal,op,rule) = ctx
    iszero(ctx.w.stride) || throw(ArgumentError("ожидался нулевой сдвиг"))
    r,head = _field_mass_rule(ctx)
    g = head.guard
    w = _field_split_weights(r,thermal.mu,kT,0)
    ctx.w.upper==w.upper[g+1:end-g] && ctx.w.lower==w.lower[g+1:end-g] ||
        throw(ArgumentError("при продлении изменены узлы"))
    contour = _contour_plan(op,r,w.upper,thermal.mu,kT)
    ref = _field_mass_zero(ctx,r,w,kT,g,contour,observe)
    isnothing(ref) && return nothing
    plan = (;contour...,odd=similar(contour.work))
    disp = _field_dispersion_plan(length(w.upper),r.y;cutoff=min(π,2r.y*r.step/r.tau))
    fixed = _field_reference(thermal,w.upper,w.By,ref.Y)
    return (;g,w,plan,disp,fixed,ref)
end

@views function _field_zero_cell_step(ctx,state,lo,plan0,H,electrostatics,kT,step; spectrum=nothing)
    (;g,w,plan,disp,fixed,ref) = plan0
    (;op,workers,chain,basis) = ctx
    iszero(state.transfer.amount) && iszero(ctx.w.stride) ||
        throw(ArgumentError("изменено заполнение нулевого входа"))
    hi = _field_chain(chain,basis,w.upper,H,state.used.U,w.step,0,workers)
    L,P = parent(state.data.L),parent(state.data.P)
    D = _field_mass_defect(ctx,L,P,g)
    change = reshape(w.Fy,1,1,:,1) .* (hi.green.-ref.Y)
    a = _field_dispersion(disp,change,D,workers)
    a.upper .+= fixed .+ reshape(w.Fy.-.5,1,1,:,1).*hi.green
    fresh = _field_scatter(plan,op,hi.green,a.upper,:upper,workers)
    r_sigma = _matsubara_relative(fresh,H)
    r_ref = _matsubara_relative(hi.green,ref.Y)
    r_inner,weighted = _field_mass_inner(ctx,state,a,nothing,g)
    minimum_psd = min(_matsubara_minimum(H),_matsubara_minimum(fresh))
    charge = _field_cell_test(ctx,hi,g,lo,state,electrostatics,kT;spectrum,step)
    reason = max(r_sigma,r_ref,r_inner,weighted)>1e-8 ? :inner :
        minimum_psd < -1e-10 ? :psd : a.jump_error>1e-10 ? :jump : charge.reason
    status = reason===:ok ? :conditional : :unresolved
    row = (;step,status,reason,guard=g,potential=copy(state.used.U),r_sigma,r_ref,r_inner,weighted,
        minimum_psd,a.jump_error,charge)
    return row,fresh
end

function _field_cells_zero_run(ctx,thermal,X,electrostatics,kT;
        observe=identity,observe_zero=identity,observe_cells=identity,zero_record=nothing)
    zero = (;ctx...,w=(;ctx.w...,stride=0,voltage=0.))
    setup = _field_zero_cell_plan(zero,kT,observe)
    if isnothing(setup)
        trial = _field_zero_run(ctx,thermal,X,electrostatics;zero_record,observe=observe_zero)
        return trial,(;status=:unresolved,reason=:extension,history=NamedTuple[])
    end
    history = NamedTuple[]
    H = Ref(setup.ref.H)
    function measure(z,s,lo)
        row,next = _field_zero_cell_step(z,s,lo,setup,H[],electrostatics,kT,length(history))
        push!(history,row)
        observe_cells(row)
        H[] = next
        return nothing
    end
    trial = _field_zero_run(ctx,thermal,X,electrostatics;zero_record,observe=observe_zero,measure)
    first = findfirst(row->row.status!==:conditional,history)
    reason = !isnothing(first) ? history[first].reason : length(history)!=6 ? :incomplete :
        !trial.bridge.free_zero.numerical_passed ? :numerical : :ok
    status = reason===:ok ? :conditional : :unresolved
    return trial,(;status,reason,history,setup.ref.thermal_steps,setup.ref.thermal_free,
        physical_validation=:pending)
end

function _field_cells_final(ctx,state,mass,electrostatics,kT)
    mass.report.status===:conditional || return (;status=:unresolved,reason=:extension)
    r,head = _field_mass_rule(ctx)
    (;chain,basis,workers,thermal) = ctx
    mass.report.guard==head.guard && mass.report.first==r.first &&
        mass.report.length==r.length || throw(ArgumentError("изменена верхняя решётка"))
    w = _field_split_weights(r,thermal.mu,kT,ctx.w.stride)
    hi = _field_chain(chain,basis,w.upper,mass.h,state.used.U,w.step,w.stride,workers)
    kin = _field_spectral_lower(ctx,state.used)
    return _field_cell_test(ctx,hi,head.guard,kin.lo,state,electrostatics,kT)
end
