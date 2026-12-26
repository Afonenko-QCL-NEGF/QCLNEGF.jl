function _area_check(restart,order,interpolation,mode,storage,rule=:gauss,stencil=5;area_refine=false)
    linked_bdd_causal_nodes(order;area_rule=rule)
    stencil isa Int && stencil in (5,7) && interpolation===:hermite5 &&
        storage isa NamedTuple && hasproperty(storage,:get) && hasproperty(storage,:put) &&
        restart isa NamedTuple && hasproperty(restart,:U) && hasproperty(restart,:mu) ||
        throw(ArgumentError("неверный вход энергетической квадратуры"))
    if area_refine
        rule===:midpoint && mode===:neutral && hasproperty(restart,:get) && iseven(order) ||
            throw(ArgumentError("удвоение требует повторного теплового шага на равномерной мере"))
        linked_bdd_causal_nodes(order÷2;area_rule=rule)
    end
    if hasproperty(restart,:get)
        hasproperty(restart,:order) && restart.order===(area_refine ? order÷2 : order) &&
            get(restart,:area_rule,:gauss)===rule && get(restart,:area_stencil,5)===stencil ||
            throw(ArgumentError("изменена энергетическая квадратура"))
    else
        mode===:neutral && hasproperty(restart,:n) && hasproperty(restart,:p) ||
            throw(ArgumentError("переход с центров на квадратуру требует теплового корня"))
    end
    return nothing
end

function _area_one!(store,ctx,op,sub,kT,root,nodes,j,workers)
    u=nodes[j]
    part=(;sub...,phase=sub.phase+u.phase)
    X=_area_read_state(store,j,ctx,sub)
    if root.roots>0
        w=_field_split_weights(part,root.mu,kT,0)
        _bdd_occupy!(X.n,X.p,X.n+X.p,w)
        store.put(:n,j,0,X.n)
        store.put(:p,j,0,X.p)
    else
        _field_injection_axes(X.n,X.p,sub.y,workers)
    end
    state=(;X...,root.U,root.mu)
    method = root.roots>0 ? get(ctx,:thermal_scattering,:direct) : :direct
    result=_bdd_causal_update(ctx,op,part,kT,state,workers,:free;thermal_scattering=method)
    store.put(:fresh_n,j,0,result.fresh.n)
    store.put(:fresh_p,j,0,result.fresh.p)
    item=(;result.data,result.metrics,result.currents)
    get(ctx,:verify_transfer,false) || return item
    return (;item...,transfer=_area_transfer(store,ctx,op,part,kT,root,j,workers,result))
end

function _area_return!(store,ctx,op,sub,kT,root,nodes,workers;strip=0,kinetic=nothing)
    data=NamedTuple{(:T,:D,:I,:FA)}(ntuple(_->zeros(ctx.p.nz,ctx.p.nk),4))
    metrics=NamedTuple[]
    total=nothing
    transfer=NamedTuple[]
    for (j,u) in enumerate(nodes)
        result=iszero(strip) ? _area_one!(store,ctx,op,sub,kT,root,nodes,j,workers) :
            _bdd_strip_one(store,ctx,op,sub,kT,root,nodes,j,workers,strip)
        for key in keys(data)
            data[key] .+= u.weight.*result.data[key]
        end
        push!(metrics,result.metrics)
        isnothing(kinetic) || _area_kinetic_check(result.metrics,kinetic,j)
        hasproperty(result,:transfer) && push!(transfer,result.transfer)
        total=_bdd_add_currents!(total,result.currents,u.weight)
        if hasproperty(store,:observe)
            store.observe((;j,u,result.metrics,result.data,result.currents))
        end
    end
    direct=vec(sum(data.I;dims=2))
    if root.roots>0
        norm(direct-root.profile,1)<=1e-10 ||
            error("интеграл кинетики не воспроизвёл тепловой корень")
    end
    U,G=_field_poisson(ctx.el,root.U,ctx.p.target_dimless,direct)
    peak(key)=maximum(a->a[key],metrics)
    m=(;I=sum(data.I),H=sum(data.T+data.D),L1=norm(data.T+data.D-data.I,1),
        rP=G.r_P,mean=G.mean,dU=G.delta_U,wn=peak(:wn),wp=peak(:wp),width=peak(:width),
        psd=minimum(a->a.psd,metrics),kms=peak(:kms),jump=peak(:jump),
        window=peak(:window),root.roots)
    currents=_bdd_area_currents(total)
    result=(;used=(;root.U),fresh=(;U,root.mu),used_mu=root.mu,rule=sub,metrics=m,data,nodes,currents)
    if hasproperty(root,:potential_factors)
        result=(;result...,root.potential_factors)
    end
    isempty(transfer) && return result
    length(transfer)==length(nodes) || error("неполная проверка поля")
    return (;result...,transfer=(;stride=get(ctx,:drive_shift,0),correction=false,
        passed=all(t->t.passed,transfer),rows=transfer))
end

function _bdd_area_rule(ctx,base,raw,m)
    raw.U isa Vector{Float64} && length(raw.U)==ctx.p.nz && all(isfinite,raw.U) &&
        abs(dot(raw.U,ctx.el.grids.wˣ))<=1e-10sum(ctx.el.grids.wˣ) &&
        raw.mu isa Float64 && isfinite(raw.mu) && base.phase==.5 ||
        throw(ArgumentError("неверный тепловой вход"))
    return (;base...,length=base.length*m,first=base.first*m,pad=base.pad*m,
        step=base.step/m,y=base.y*m)
end

include("bdd_width_root.jl")
include("bdd_area_charge.jl")

function _bdd_area_step!(store,ctx,op,base,kT,raw,m,order,mode,workers,rule=:gauss,stencil=5,width_mix=1.;
        limiter=:dyadic,area_refine=false,compare_refinement=false,prepare_steps=0,prepare_history=0,
        prepare_metric=:width,prepare_charge=false,kinetic_budget=nothing,prepare_constrained=false,
        source_steps=0,source_history=0,source_budget=source_steps,contour_charge=false)
    width_mix isa Float64 && 0<width_mix<=1 &&
        (width_mix==1 || (mode===:neutral && hasproperty(raw,:get))) ||
        throw(ArgumentError("смешивание Γ требует повторной тепловой квадратуры"))
    sub=_bdd_area_rule(ctx,base,raw,m)
    nodes=linked_bdd_causal_nodes(order;area_rule=rule)
    if source_steps>0
        prepared=_source_prepare(ctx,op,sub,kT,raw,nodes,workers,stencil,limiter,
            source_steps,source_history,source_budget)
        raw=_source_raw(prepared.input)
    end
    if prepare_metric===:root
        return _width_root!(store,ctx,op,sub,kT,raw,nodes,workers,stencil,limiter,prepare_steps)
    end
    if prepare_steps>0
        preparation=_width_prepare!(ctx,op,sub,kT,raw,nodes,workers,stencil,limiter,
            prepare_steps,prepare_history;prepare_metric,observe=get(store,:prepare,identity))
        raw=_width_seed(preparation.state,ctx.p,sub,kT,nodes,stencil,limiter)
    end
    if contour_charge
        # После подготовки не подменять μ корнем грубой прямой оси.
        # Прямые инжекции и обе кинетики считаются и на последнем входе
        # подготовки, и на каждой последующей свободной подстановке.
        sides=_bdd_contour_sides(ctx.p,sub,length(nodes),kT)
        _area_repeat!(store,ctx,sub,raw,nodes,workers,rule,stencil;limiter,sides)
        root=(;raw.U,raw.mu,roots=0)
        direct=_area_return!(store,ctx,op,sub,kT,root,nodes,workers)
        result=_bdd_contour_return(ctx,sub,kT,direct,sides,workers)
        return prepare_steps>0 ? (;result...,preparation) : result
    end
    if area_refine
        mode===:neutral && rule===:midpoint && width_mix==1. && order==2raw.order ||
            throw(ArgumentError("неверный переход к удвоенной мере"))
        if compare_refinement
            before=linked_bdd_causal_nodes(raw.order;area_rule=rule)
            _area_repeat!(store,ctx,sub,raw,before,workers,rule,stencil;limiter)
            coarse=_width_frozen_profile(store,ctx,sub,kT,raw,before,workers)
        end
        _area_refine!(store,ctx,sub,kT,raw,nodes,workers,stencil;limiter)
        if compare_refinement
            fine=_width_frozen_profile(store,ctx,sub,kT,raw,nodes,workers)
            frozen=(;raw.mu,raw.U,coarse,fine,L1=norm(fine-coarse,1))
        end
    elseif hasproperty(raw,:get)
        _area_repeat!(store,ctx,sub,raw,nodes,workers,rule,stencil,width_mix;limiter)
    else
        _area_seed!(store,ctx,sub,kT,raw,nodes,workers;limiter)
    end
    root=mode===:neutral ? _area_neutral(ctx,sub,kT,store,raw,nodes,workers) :
        (;raw.U,raw.mu,roots=0)
    if prepare_constrained
        probe=_area_constrained!(store,ctx,op,sub,kT,root,nodes,workers)
        result=_area_return!(store,ctx,op,sub,kT,root,nodes,workers)
        constrained=_area_constraint_report(probe,result)
        fixed=(;result...,transfer=(;result.transfer...,correction=true,constrained))
        source_steps==0 && return fixed
        _source_compare(prepared,probe,root)
        return (;fixed...,source_preparation=prepared)
    end
    charge=prepare_charge ? _area_charge!(store,ctx,op,sub,kT,root,nodes,workers) : nothing
    kinetic=isnothing(kinetic_budget) ? nothing :
        _area_kinetic!(store,ctx,op,sub,kT,root,nodes,workers,kinetic_budget)
    result=_area_return!(store,ctx,op,sub,kT,root,nodes,workers;kinetic)
    if prepare_charge || !isnothing(kinetic)
        abs(result.metrics.I-1.)<=1e-10 || error("не воспроизведено прямое число полевой подготовки")
        preparation=prepare_charge ? (;charge) : (;kinetic)
        transfer=(;result.transfer...,correction=true,preparation...)
        return (;result...,transfer)
    end
    prepare_steps>0 && return (;result...,preparation)
    compare_refinement && return (;result...,area_refine=true,frozen)
    area_refine && return (;result...,area_refine=true)
    return width_mix==1 ? result : (;result...,width_mix)
end
