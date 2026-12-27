# Перевод тепловой Γ в обе инжекции перед прямым шагом.
function _width_seed(state,p,sub,kT,nodes,stencil,limiter)
    q=length(nodes)
    W=state.width
    size(W)==(sub.length*q,p.r*(p.r+1)÷2,p.nk) && sub.phase==.5 &&
        W isa Array{Float64,3} && all(isfinite,W) && isfinite(state.mu) &&
        iseven(q) && nodes==linked_bdd_causal_nodes(q÷2;area_rule=:midpoint) ||
        throw(ArgumentError("неверный вход теплового треугольника Γ"))
    weights=[_field_split_weights((;sub...,phase=sub.phase+node.phase),state.mu,kT,0)
        for node in nodes]
    function read_pair(key,j,k)
        key in (:fresh_n,:fresh_p) && 1<=j<=q && 1<=k<=p.nk ||
            throw(ArgumentError("неверная позиция источника Γ"))
        A=Array{ComplexF64}(undef,p.r,p.r,sub.length)
        _width_restore!(A,W,k,j,q)
        w=weights[j]
        f=key===:fresh_n ? w.f : w.fb
        for (i,e) in enumerate(w.centre)
            @views A[:,:,i].*=f[e]
        end
        return A
    end
    return (;get=read_pair,state.U,state.mu,order=q÷2,area_rule=:midpoint,area_stencil=stencil,limiter)
end

function _width_start(ctx,raw,sub,nodes,workers)
    (;r,nk)=ctx.p
    q=length(nodes)
    W=Array{Float64}(undef,sub.length*q,r*(r+1)÷2,nk)
    ring(x)=reshape(x,size(x)...,1)
    for k=1:nk,j=1:q
        a=_area_read(raw.get,:fresh_n,j,k,ctx,sub)
        b=_area_read(raw.get,:fresh_p,j,k,ctx,sub)
        _field_injection_axes(ring(a),ring(b),sub.y,workers)
        _width_compress!(W,k,j,q,a+b)
    end
    return (;width=W,U=copy(raw.U),raw.mu)
end

function _width_checked_action!(ctx,op,buf,state,trial,workers;observe=identity)
    out=_width_action!(ctx,op,buf,state,trial,workers;observe)
    held=hasproperty(out,:held) ? out.held : buf.M*_contour_fermi.((buf.energy.-state.mu)./buf.kT)
    abs(sum(out.profile)-1)<=1e-10 || error("не воспроизведён тепловой корень Γ")
    out.check<=1e-10 || error("нарушена вещественная симметрия Γ")
    return out,held
end

function _width_guard_scores(ctx,op,buf,state,trial,workers)
    out,held=_width_checked_action!(ctx,op,buf,state,trial,workers)
    d=_width_defects(ctx,state,out,held)
    x=_width_joint_diagnostics(state.width,trial,ctx.p,buf.energy,buf.kT,d)
    return [out.residual,x.wn_thermal,x.wp_thermal,x.dU,abs(d.number),x.profile_L1,abs(out.G.r_P)]
end

# История принадлежит только этой подготовке. На повторном входе
# начальное состояние определяется свежими инжекциями, а не смесью.
function _width_prepare!(ctx,op,sub,kT,raw,nodes,workers,stencil,limiter,steps,depth;
                         observe=identity,progress=identity,prepare_metric=:width)
    metric=_width_prepare_metric(prepare_metric)
    use_floor=metric!==prepare_metric
    use_floor && !(0<depth<=steps) &&
        throw(ArgumentError("для ограничения весов нужна ненулевая история"))
    contour=metric===:contour
    if contour
        p=ctx.p
        W=Array{Float64}(undef,sub.length*length(nodes),p.r*(p.r+1)÷2,p.nk)
        _width_root_load!(W,raw,ctx,sub,nodes,workers,raw.mu,kT)
        state=(;width=W,U=copy(raw.U),raw.mu)
    else
        state=_width_start(ctx,raw,sub,nodes,workers)
    end
    plan=_width_prepare_plan(ctx.p,op,sub,nodes,kT,state.mu,stencil)
    buf=(;plan...,disp=(;plan.disp...,kind=limiter))
    contour && (buf=(;buf...,contour=_width_contour_plan(buf,ctx.p)))
    trial=similar(state.width)
    history=depth==0 ? nothing : _width_history(state.width,state.U,depth)
    joint=(contour || metric===:joint) ? _width_joint_history(depth) : nothing
    probe(x,y)=_width_guard_scores(ctx,op,buf,x,y,workers)
    guard=metric===:guarded ? probe : nothing
    log=NamedTuple[]
    for j in 1:steps
        out,held=_width_checked_action!(ctx,op,buf,state,trial,workers;observe=x->progress((;j,part=x)))
        previous=(;state.mu,state.U)
        control=nothing
        diagnostics=(;)
        if !isnothing(joint) || !isnothing(guard)
            d=_width_defects(ctx,state,out,held)
            if !isnothing(joint)
                current=use_floor ? _width_joint_floor(joint) : joint
                control=(;joint=current,d,buf.energy,kT)
            end
            diagnostics=_width_joint_diagnostics(state.width,trial,ctx.p,buf.energy,kT,d)
            all(isfinite,diagnostics) || error("нечисловая совместная невязка")
        end
        if depth==0
            state=_width_relax!(state,trial,out,.5)
            coeff=(;c=[1.],extra=false,accepted=false)
            backtracks=0
        else
            state,coeff,backtracks=_width_anderson!(history,state,trial,out,ctx.p,.5;control,guard)
        end
        row=(;j,mu_in=previous.mu,mu=out.mu,Iold=sum(held),I=sum(out.profile),
            rP=out.G.r_P,residual=out.residual,psd=out.psd,check=out.check,
            limited=out.limited,coeff...,diagnostics...)
        use_floor && (row=(;row...,floor=control.joint.floor))
        contour && (row=(;row...,out.contour))
        push!(log,row)
        observe((;row,out,previous,state,backtracks))
    end
    return (;state,log)
end
