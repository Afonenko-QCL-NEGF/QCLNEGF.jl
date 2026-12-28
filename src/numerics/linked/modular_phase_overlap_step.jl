# Полные матрицы одной фазы можно освободить после измерения
# кинетик, даже если свёртка LA ещё ждёт остальные фазы.
function _modular_overlap_observation(q,x,u,data,j)
    phase,weight = x.nodes[j],x.weights[j]
    shifted = _modular_cell_problem(q,phase)
    _modular_occupation(q.op,data.L)
    _modular_occupation(q.op,data.P)
    src = (;_modular_cell_node_columns(u)...,u.mu)
    check = _modular_linear_check(shifted,src,src,data)
    psd = _modular_minimum((data.L,data.P),q.workers)
    profile = _modular_charge(shifted,data.L)
    dyson = maximum(data.residual)
    all(isfinite,check) && all(isfinite,psd) && isfinite(dyson) ||
        error("нечисловая проверка отклика при перекрытии LA")
    return (;phase,weight,profile,dyson,check...,psd...)
end

function _modular_overlap_rows(q,x,sweep,powers,collisions,pair_error)
    (;out,rows,kinetics) = sweep
    return map(eachindex(rows)) do j
        row = rows[j]
        shifted = _modular_cell_problem(q,row.phase)
        u,v = _modular_phase_slice(x,j),_modular_phase_slice(out,j)
        _modular_diagonal_positive(v.n)
        _modular_diagonal_positive(v.p)
        err = _modular_pair_errors(q.op,u,v)
        fresh = _modular_cell_node_columns(v)
        onephase(A) = selectdim(A,4,j)
        small = (;L=_modular_cell_node_column(onephase(kinetics.L)),
            P=_modular_cell_node_column(onephase(kinetics.P)),
            face_current=onephase(kinetics.face_current),collision=nothing)
        m = _modular_moments(shifted,small,_modular_cell_node_columns(u),fresh)
        thermal = if iszero(q.line.shift)
            op = shifted.op
            pairs = [_thermal_pair(e,x.mu,op.kT) for e in op.en]
            w = (;centre=1:op.ne,f=first.(pairs),fb=last.(pairs))
            t = _field_energy_defect(fresh.n,fresh.p,w)
            (;kms=max(row.kms,t.kms))
        else
            NamedTuple()
        end
        channel = NamedTuple{q.op.channels}(Tuple(powers[:,j]))
        all(isfinite,err) && all(isfinite,m.balance) && all(isfinite,channel) &&
            all(isfinite,thermal) || error("нечисловая проверка фазы при перекрытии LA")
        rates = NamedTuple{q.op.channels}(Tuple(collisions[:,j]))
        (;row...,m.current,m.balance,powers=channel,collisions=rates,pair_error,err...,thermal...)
    end
end

# Прямая проверка обоих направлений идёт на оси фактических переходов.
# У средних инжекций нет отдельного ядра на центрах. Их вычисляем
# после свёртки, перед умножением на средние L и P.
function _modular_overlap_scatter!(q,x,sweep,o;grouped_la=false)
    (;kinetics,out) = sweep
    (;op) = o
    a = o.plan.count
    L,P = map(A->complex.(_modular_overlap_flat(A)),(kinetics.L,kinetics.P))
    total = (;n=zero(L),p=zero(P))
    part = (;n=similar(L),p=similar(P))
    data = (;L,P,total,part)
    units = (;q.units.spin,q.units.current_scale,q.units.energy_scale_eV,q.line.voltage)
    powers = zeros(length(op.terms),a)
    collisions = similar(powers)
    pair_error = 0.
    views(j,A) = _modular_overlap_slice(A,a,j)
    averages = map(enumerate(op.terms)) do (index,t)
        grouped = grouped_la && t.channel===:acoustic
        direct = _modular_phase_channel!(op,t,data,units,q.workers,nothing;grouped)
        pair_error = max(pair_error,abs(direct.power-direct.pair_power))
        isreal(part.n) && isreal(part.p) || error("комплексная инжекция в контроле LA")
        for j in 1:a
            shifted = _modular_cell_problem(q,x.nodes[j])
            small = (;L=views(j,L),P=views(j,P))
            source = (;n=views(j,part.n),p=views(j,part.p))
            part_moments = _modular_phase_product(shifted.op,small,source,units)
            powers[index,j] = part_moments.power
            collisions[index,j] = part_moments.collision
            t.channel===:acoustic || _modular_phase_match(part_moments.collision,0.,1e-6,
                max(part_moments.gain,part_moments.loss))
        end
        # При межфазном переносе LA частицы сохраняются в общей мере.
        _modular_phase_match(dot(x.weights,view(collisions,index,:)),direct.collision,
            1e-6,max(direct.gain,direct.loss))
        _modular_phase_match(dot(x.weights,view(powers,index,:)),direct.power,1e-9)
        mean = _modular_phase_average_pair(part,a)
        expanded = _modular_expand((;mean...,x.U,x.mu))
        (;expanded.n,expanded.p)
    end
    for j in 1:a
        v = _modular_phase_slice(out,j)
        v.n .= real.(views(j,total.n))
        v.p .= real.(views(j,total.p))
    end
    mean = (;n=zero(first(averages).n),p=zero(first(averages).p))
    for src in averages
        mean.n .+= src.n
        mean.p .+= src.p
    end
    terms = (;mean...,by_channel=NamedTuple{q.op.channels}(Tuple(averages)))
    return (;terms,powers,collisions,pair_error)
end

function _modular_overlap_step(q,x,overlap;grouped_la=false)
    _modular_overlap_admit(q,x,overlap,0,false)
    sigma = linked_modular_phase_sigma(q,x)
    sweep = _modular_phase_sweep(q,x,sigma,true;defer=true)
    parts = _modular_overlap_scatter!(q,x,sweep,overlap;grouped_la)
    rows = _modular_overlap_rows(q,x,sweep,parts.powers,parts.collisions,parts.pair_error)
    mean = _modular_expand(_modular_phase_mean(x))
    result = _modular_finish_scatter(q,mean,sweep.total,parts.terms;audit=true,check_pairs=false)
    linear = _modular_phase_ratios(_modular_phase_mean(sweep.out),
        _modular_compact(q,result.fresh),q.op.wk)
    fresh = (;sweep.out...,U=result.fresh.U,nodes=copy(x.nodes),weights=copy(x.weights),
        bounds=copy(x.bounds))
    energy = _modular_cell_energy(rows,q.op.channels)
    checks = _modular_phase_checks(q,result.metrics,rows,energy)
    mass = _modular_phase_mass(q.op,sweep.total.G)
    phase_audit = _modular_phase_audit(q,x,fresh)
    return (;result...,used=x,fresh,rows,energy,linear,checks...,sweep.kinetics,mass,phase_audit,
        transfer=:resolved,la_variant=:phase_overlap_v1)
end
