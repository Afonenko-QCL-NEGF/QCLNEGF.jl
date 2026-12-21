function _bdd_lo_axis(qmax,n;shifted=false)
    n>=3 && isfinite(qmax) && qmax>0 || throw(ArgumentError("неверная ось LO"))
    h = 2qmax/(n-1)
    if shifted
        edge = qmax-h/2
        return (;nodes=collect(range(-edge,edge;length=n-1)),weights=fill(h,n-1))
    end
    nodes = collect(range(-qmax,qmax;length=n))
    weights = fill(h,n)
    weights[[1,end]] ./= 2
    return (;nodes,weights)
end

function _bdd_uniform_angle(n)
    return (;nodes=[2π*(j-1)/n for j in 1:n],weights=fill(inv(n),n))
end

function _bdd_next_order(name,n,rule)
    name===:lo_qz && return min(2n-1,rule.maximum)
    name===:impurity && n==24 && return min(32,rule.maximum)
    return min(2n,rule.maximum)
end

# Контроль каждой неупорядоченной пары и группы. Суммарная оценка
# учитывает веса обоих концов, а решение определяется худшим блоком.
_bdd_error() = (;absolute=0.,relative=0.,ratio=0.,weighted_sum=0.,
    incoming=0,outgoing=0,group=0,passed=true)

function _bdd_accumulate(err,x,y,rule,w,k,l,m=0,strength=1.)
    delta = norm(x-y)*strength
    scale = max(norm(x),norm(y))*strength
    relative = delta/max(scale,floatmin(Float64))
    limit = rule.atol+rule.rtol*scale
    ratio = iszero(delta) ? 0. : delta/max(limit,floatmin(Float64))
    all(isfinite,(delta,scale,relative,ratio)) ||
        throw(ArgumentError("нечисловая оценка погрешности интеграла"))
    weighted_sum = err.weighted_sum+(k==l ? 1 : 2)*w[k]*w[l]*delta
    worst = ratio>err.ratio
    return (;absolute=max(err.absolute,delta),relative=max(err.relative,relative),
        ratio=max(err.ratio,ratio),weighted_sum,incoming=worst ? k : err.incoming,
        outgoing=worst ? l : err.outgoing,group=worst ? m : err.group,
        passed=err.passed && ratio<=1)
end

@views function _bdd_pair_error(A,B,w,rule)
    size(A)==size(B) || throw(DimensionMismatch("разные ядра при проверке квадратуры"))
    err = _bdd_error()
    for j in eachindex(w), i in 1:j
        x,y = ndims(A)==2 ? (A[i,j],B[i,j]) : (A[:,:,i,j],B[:,:,i,j])
        err = _bdd_accumulate(err,x,y,rule,w,i,j)
    end
    return err
end

function _bdd_adapt(evaluate,rules)
    orders = map(r->r.initial,rules)
    depths = map(_->0,rules)
    history = NamedTuple[]
    while true
        result,checks = evaluate(orders,depths)
        push!(history,(;orders,depths,checks))
        next = NamedTuple{keys(rules)}(map(keys(rules)) do name
            rule = rules[name]
            if checks[name].passed || depths[name]>=rule.max_depth
                return orders[name]
            end
            return _bdd_next_order(name,orders[name],rule)
        end)
        next==orders && return (;result,history,orders,depths,checks,
            accepted=all(q->q.passed,checks))
        depths = map((n,m,d)->d+(m!=n),orders,next,depths)
        orders = next
    end
end

function _bdd_static_rules(p,s,g,profiles,frame,base,plan)
    (;controls,options) = plan
    (;roughness,lo_longitudinal,impurity_radial) = options
    impurity_model = get(options,:impurity_model,:single_2d)
    continuum = lo_longitudinal===:continuum
    paired = impurity_radial===:cell_pair
    rules = (;controls.lo_angle,controls.lo_qz,controls.impurity,controls.ifr)
    axial = (;LO=true,acoustic=false,impurity=false,IFR=false,alloy=false)
    donor = (;axial...,LO=false,impurity=true)
    function construct(grid,channels,longitudinal,angles,order=nothing)
        kwargs = isnothing(order) ? (;) : paired ? (;impurity_pair_order=order) :
            (;impurity_angular_order=order)
        return linked_reference_kernels(p,s,grid,profiles,frame,channels;roughness,
            ifr_vertex=channels.IFR ? get(plan.options,:ifr_vertex,:amplitude) : :amplitude,
            impurity_model=channels.impurity ? impurity_model : :single_2d,
            lo_longitudinal=longitudinal,channel_angles=angles,
            impurity_radial=channels.impurity ? impurity_radial : :node,kwargs...)
    end
    function grid(n,shifted=false)
        continuum && return g
        axis = _bdd_lo_axis(last(g.qᶻ),n;shifted)
        return (;g.x,g.wˣ,g.ε,g.κ,g.wᵏ,g.φ,qᶻ=axis.nodes,wᑫᶻ=axis.weights)
    end
    value = _bdd_adapt(rules) do ord,_
        angles = (;LO=_bdd_uniform_angle(ord.lo_angle),IFR=_bdd_uniform_angle(ord.ifr))
        alt = (;LO=_linked_gl_angle(ord.lo_angle),IFR=_linked_gl_angle(ord.ifr))
        radial = grid(ord.lo_qz)
        primary = construct(radial,base,lo_longitudinal,angles,ord.impurity)
        v = primary.kernel
        # Углы и продольная ось проверяются при неизменной второй мере.
        n = _bdd_next_order(:impurity,ord.impurity,rules.impurity)
        if paired && n==ord.impurity
            n = max(16,ord.impurity-8)
        end
        comparison = construct(radial,base,lo_longitudinal,alt,n).kernel
        lo_angle = _bdd_pair_error(v.lo_covariance,comparison.lo_covariance,g.wᵏ,rules.lo_angle)
        ifr = _bdd_pair_error(v.interface_pair,comparison.interface_pair,g.wᵏ,rules.ifr)
        order_check = _bdd_pair_error(v.impurity_covariance,comparison.impurity_covariance,
            g.wᵏ,rules.impurity)
        if !paired
            # Независимая замена φ=πu³ проверяет обе формулы φ=πu².
            other = (;impurity=_linked_gl_angle(n,3))
            test = construct(radial,donor,:axis,other).kernel
            alternate = _bdd_pair_error(v.impurity_covariance,test.impurity_covariance,
                g.wᵏ,rules.impurity)
            impurity = alternate.ratio>order_check.ratio ? alternate : order_check
        else
            n!=ord.impurity || throw(ArgumentError("нет независимого порядка парной примеси"))
            alternate = nothing
            impurity = order_check
        end
        if continuum
            lo_qz = _bdd_error()
            tail = nothing
        else
            lo = (;angles.LO)
            shifted = construct(grid(ord.lo_qz,true),axial,:axis,lo).kernel
            lo_qz = _bdd_pair_error(v.lo_covariance,shifted.lo_covariance,g.wᵏ,rules.lo_qz)
            # Уход края на бесконечность не меняет решение по ошибке
            # дискретизации в прежнем окне и никогда не подменяет ядро.
            entire = construct(radial,axial,:continuum,lo).kernel
            tail = _bdd_pair_error(v.lo_covariance,entire.lo_covariance,g.wᵏ,rules.lo_qz)
        end
        checks = (;lo_angle,lo_qz,impurity,ifr)
        return (;primary,angles,tail,order_check,alternate,comparison_order=n),checks
    end
    return value
end

# Прямая проверка всех оболочек по отдельности. Второе ядро целиком
# не хранится. Для q_z два набора узлов Гаусса меняют каждую панель
# с сохранением пределов, фазового разбиения и энергии перехода.
function _bdd_la_rules(p,s,g,frame,plan)
    (;options,controls,cutoff_meV,step,max_bytes) = plan
    (;vertex,workers,phase_limit) = options
    cutoff = cutoff_meV*u"meV"
    a = _la_parameters(p,s,step,cutoff)
    rules = (;controls.la_angle,controls.la_qz)
    z = length(g.x)
    Y = zeros(z,256)
    tmp = zeros(z,z)
    widths = vertex===:point ? nothing : g.wˣ
    return _bdd_adapt(rules) do ord,depth
        angle,order = ord.la_angle,ord.la_qz
        phase = ldexp(phase_limit,-depth.la_qz)
        la = linked_inelastic_la(p,s,g,frame;max_bytes,cutoff,vertex,order,
            nangle=angle,phase_limit=phase,workers)
        gl = gauss_rule(order)
        split = (;nodes=[gl.nodes .- 1;gl.nodes .+ 1]./2,
            weights=[gl.weights;gl.weights]./2)
        alternate = _linked_gl_angle(max(2,angle),1)
        la_angle,la_qz = _bdd_error(),_bdd_error()
        for pair in axes(la.covariance,4)
            i,j = _la_sites(pair)
            for m in 0:a.shifts
                C = view(la.covariance,:,:,m+1,pair)
                strength = la.emission[m+1]+la.absorption[m+1]
                _la_shell!(tmp,Y,g.x,widths,g.κ[i],g.κ[j],m,a,gl,
                    length(alternate.nodes),phase,alternate)
                la_angle = _bdd_accumulate(la_angle,C,tmp,rules.la_angle,g.wᵏ,i,j,m,strength)
                _la_shell!(tmp,Y,g.x,widths,g.κ[i],g.κ[j],m,a,split,angle,phase)
                la_qz = _bdd_accumulate(la_qz,C,tmp,rules.la_qz,g.wᵏ,i,j,m,strength)
            end
        end
        return (;la,gl,phase),(;la_angle,la_qz)
    end
end
