# Второе чтение кинетик при свежих источниках и прежнем Σᴿ. Веса
# применяем до вычисления норм, включая оба инжектирующих контакта.
function _bdd_joint_free(ctx,ann,X,fresh,data)
    iszero(ann.order) && return _field_free_checks(ctx,X,fresh,data)
    (;w,basis,workers) = ctx
    sources = _field_sources(fresh,w)
    sample(j) = _field_chain(ann.blocks[j],basis,w.lower,data.S,X.U,w.step,w.stride,
        workers;sources,projected_only=true,shared_contacts=_field_shared(ctx))
    acc = sample(1)
    blocks(a) = (a.green,a.kinetics[1].green,a.kinetics[2].green)
    for A in blocks(acc)
        A .*= first(ann.weights)
    end
    for j in 2:length(ann.weights)
        for (A,B) in zip(blocks(acc),blocks(sample(j)))
            A .+= ann.weights[j].*B
        end
    end
    return _field_free_checks(ctx,X,fresh,data,acc)
end

# Независимо складываем вклады каждого узла до объединения матриц.
# Проверяем шов и мощность слева, прямое и контурное заполнения.
function _bdd_joint_sample(p,w,lo,hi)
    J = I = H = flux = 0.
    n,h = lo.kinetics
    for k in 1:p.nk, e in w.centre
        v = p.spin_degeneracy*p.wk[k]*w.step/(2π)
        j = -2v*p.current_scale*n.flow[1,e,k]
        J += j
        flux += j*(real(w.lower[e])-w.voltage/2)*p.energy_scale_eV
        for i in 1:p.nz
            I += v/p.target_dimless*n.density[i,e,k]
            H += v/p.target_dimless*((w.fb[e]+w.B[e])*n.density[i,e,k]-
                w.F[e]*h.density[i,e,k]-2imag(w.Fy[e]*hi.diagonal[i,e,k]))
        end
    end
    return (;J,I,H,flux)
end

function _bdd_joint_step(ctx,ann,X,electrostatics,previous,tag,observe_sample)
    (;p,w,chain) = ctx
    samples = NamedTuple[]
    function watch(j,lo,hi)
        a = _bdd_joint_sample(p,w,lo,hi)
        push!(samples,a)
        isnothing(observe_sample) ||
            observe_sample((;tag...,sample=j,weight=ann.weights[j],w,lo,hi))
    end
    (;lo,hi) = _field_ring_pair(ctx,ann,X;observe=watch)
    used,charge,transfer = _field_prepare(p,w,X,lo,hi,false)
    U,gauss = _field_poisson(electrostatics,used.U,p.target_dimless,charge.profile)
    new,jump_error,boundary = _field_fresh(ctx,lo,hi)
    fresh = (;new...,U)
    currents = _field_moments(p,w,chain,lo,hi,used,fresh)
    data = _field_data(ctx,used,lo,hi)
    errors = _field_stationary(ctx,used,fresh,data,previous)
    check = _bdd_joint_free(ctx,ann,used,fresh,data)
    step = (;used,fresh,charge,transfer,gauss,currents,data,errors,check,jump_error,boundary)
    fold(f) = sum(f(a)*v for (a,v) in zip(samples,ann.weights))
    J = first(currents.current)
    closure = (;J=abs(J-fold(a->a.J)),number=abs(charge.number-fold(a->a.H)),
        direct=abs(charge.direct_number-fold(a->a.I)),
        flux=abs(first(currents.flux)-fold(a->a.flux)),
        neutrality=abs(abs(charge.number-1)-gauss.neutrality))
    # Допуски округления при перестановке сумм (А/см², Вт/см², доли листа).
    consistent = iszero(transfer.amount) && closure.J<=1e-7 && closure.flux<=1e-7 &&
        max(closure.direct,closure.number)<=1e-10 && closure.neutrality<=1e-12
    row = (;tag...,samples,closure,consistent,J,Jright=last(currents.current),
        charge.number,charge.direct_number,charge.direct_difference,charge.by_ring,charge.profile,
        currents.current,currents.direct,currents.flux,currents.balance,transfer,gauss,errors,
        check,jump_error,boundary,U=copy(used.U),next_U=copy(fresh.U),
        has_previous=!isnothing(previous),balances=_field_balances(currents.balance),
        numerical=_field_numerical(step),equations=_field_equations(step))
    return (;step,row)
end

# Перекрёстная разность на общей области определения. Энергетические
# матрицы имеют разные размеры, поэтому вычитаем только интегралы,
# профили в исходных кольцах, токи, потоки и потенциалы на тех же z.
function _bdd_joint_difference(rows,order,index)
    pick(q,o) = only(a for a in rows if a.q==q && a.order==o && a.index==index)
    a,b,c,d = pick(1,0),pick(2,0),pick(1,order),pick(2,order)
    mix(f) = f(d)-f(b)-f(c)+f(a)
    keys = (:J,:Jright,:number,:direct_number,:profile,:by_ring,:current,:direct,
        :flux,:U,:next_U)
    values = NamedTuple{keys}(map(k->mix(x->getproperty(x,k)),keys))
    return (;index,values...,profile_L1=norm(values.profile,1),
        by_ring_L1=norm(values.by_ring,1),field=mix(x->x.balance.field),
        used_power=mix(x->x.balance.used),fresh_power=mix(x->x.balance.fresh))
end
