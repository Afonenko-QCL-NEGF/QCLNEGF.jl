# Внешний корень при V=0. В каждой пробе обе дисперсии строятся заново,
# затем при неизменной Γ решаются μ,U и вызываются обе прямые кинетики.
# Область вывода не принадлежит предыдущему поколению. Пробы перезаписывают
# её по очереди, наружу виден только итоговый набор позиций.
function _width_root_probe!(store,ctx,op,sub,kT,state,nodes,workers,stencil,limiter)
    raw=_width_seed(state,ctx.p,sub,kT,nodes,stencil,limiter)
    _area_repeat!(store,ctx,sub,raw,nodes,workers,:midpoint,stencil;limiter)
    root=_area_neutral(ctx,sub,kT,store,raw,nodes,workers)
    out=_area_return!(store,ctx,op,sub,kT,root,nodes,workers)
    m=out.metrics
    score=max(m.wn,m.wp,m.width)
    valid=isfinite(score) && m.psd>=-1.e-10 && max(m.kms,m.jump)<=1.e-10 &&
        abs(m.I-1)<=1.e-10 && m.rP<=1.e-9
    return (;out,score,valid)
end

# Треугольник допустим только после проверки тепловой связи в исходной
# паре. На последующих шагах эта проверка уже включена в probe.
function _width_root_load!(W,source,ctx,sub,nodes,workers,mu,kT)
    q=length(nodes)
    ring(x)=reshape(x,size(x)...,1)
    for (j,u) in enumerate(nodes)
        w=_field_split_weights((;sub...,phase=sub.phase+u.phase),mu,kT,0)
        for k in 1:ctx.p.nk
            a=_area_read(source.get,:fresh_n,j,k,ctx,sub)
            b=_area_read(source.get,:fresh_p,j,k,ctx,sub)
            _field_injection_axes(ring(a),ring(b),sub.y,workers)
            _field_energy_defect(ring(a),ring(b),w).kms<=1.e-10 ||
                throw(ArgumentError("нарушена тепловая связь исходной пары Γ"))
            _width_compress!(W,k,j,q,a+b)
        end
    end
end

# Весами Андерсона экстраполируем только Γ. Разности принятых состояний
# записываются после выбора длины шага. Прямая проба использует Float64.
function _width_root_direction!(history,W,trial,p)
    (;rows,gram,candidate)=history
    if history.size[]==length(rows)
        push!(rows,popfirst!(rows))
        gram[1:end-1,1:end-1].=gram[2:end,2:end]
    else
        history.size[]+=1
    end
    m=history.size[]
    @. rows[m].r=trial-W
    for i in 1:m
        gram[i,m]=gram[m,i]=_width_pair(rows[i].r,rows[m].r,p)
    end
    c=_width_extrapolate(gram[1:m,1:m])
    @. candidate=W+c[m]*(trial-W)
    cs=0.
    for i in 1:m-1
        cs+=c[i]
        @. candidate+=c[i]*rows[i].r-cs*rows[i].dx
    end
    return c
end

function _width_root_search!(probe,history,W,trial,p,score)
    c=_width_root_direction!(history,W,trial,p)
    extra=any(!iszero,view(c,1:length(c)-1))
    X=history.candidate
    for accelerate in (true,false)
        accelerate && !extra && continue
        if !accelerate
            # После неудачной экстраполяции прошлые разности не используются.
            extra && (history.size[]=0)
            c=[1.]
            copyto!(X,trial)
        end
        for halvings in 0:4
            if !accelerate || (all(isfinite,X) && _width_positive(X,p.r))
                attempt=probe(X)
                if attempt.valid && attempt.score<score
                    m=history.size[]
                    if m>0
                        @. history.rows[m].dx=X-W
                    end
                    copyto!(W,X)
                    return attempt,(;direction=accelerate ? :anderson : :direct,
                        reset=extra && !accelerate,halvings,c)
                end
            end
            @. X=.5*X+.5*W
        end
    end
    return nothing,(;direction=:stalled,reset=extra,halvings=4,c=[1.])
end

function _width_root!(store,ctx,op,sub,kT,raw,nodes,workers,stencil,limiter,steps)
    (;p)=ctx
    W=Array{Float64}(undef,sub.length*length(nodes),p.r*(p.r+1)÷2,p.nk)
    _width_root_load!(W,raw,ctx,sub,nodes,workers,raw.mu,kT)
    work=(;store.get,store.put)
    probe(X,start)=_width_root_probe!(work,ctx,op,sub,kT,(;width=X,start.U,start.mu),
        nodes,workers,stencil,limiter)
    history=_width_history(W,raw.U,3)
    trial=similar(W)
    log=NamedTuple[]
    previous=(;raw.U,raw.mu)
    current=probe(W,previous)
    current.valid || throw(ArgumentError("не пройдены внутренние проверки корня Γ"))
    move=(;direction=:initial,reset=false,halvings=0,c=[1.])
    for j in 1:steps+1
        out=current.out
        m=out.metrics
        state=(;width=W,U=out.used.U,mu=out.used_mu)
        status=move.direction===:stalled ? :stalled : current.score<=1.e-8 ? :sources :
            j>steps ? :limit : :continue
        row=(;j,mu_in=previous.mu,state.mu,m.I,m.rP,m.wn,m.wp,m.width,m.psd,m.kms,m.jump,
            m.roots,m.L1,area=norm(out.data.T-out.data.FA,1),move...,status)
        if hasproperty(out,:potential_factors)
            row=(;row...,out.potential_factors)
        end
        push!(log,row)
        output=(;profile=vec(sum(out.data.I;dims=2)),out.fresh.U)
        get(store,:prepare,identity)((;row,out=output,previous,state))
        if status!==:continue
            if hasproperty(store,:observe)
                root=(;state.mu,state.U,output.profile,m.roots)
                if hasproperty(out,:potential_factors)
                    root=(;root...,out.potential_factors)
                end
                out=_area_return!(store,ctx,op,sub,kT,root,nodes,workers)
            end
            return (;out...,preparation=(;state,log))
        end
        _width_root_load!(trial,work,ctx,sub,nodes,workers,state.mu,kT)
        candidate,move=_width_root_search!(x->probe(x,state),history,W,trial,p,current.score)
        if isnothing(candidate)
            # В буфере могла остаться неудачная проба. Восстанавливаем
            # обе фактические инжекции из последней принятой Γ и её старта.
            restored=probe(W,previous)
            restored.valid && restored.out.metrics==out.metrics ||
                error("не воспроизведён последний принятый корень Γ")
            current=restored
        else
            current=candidate
        end
        previous=(;state.mu,state.U)
    end
    error("исчерпан журнал корня Γ")
end

# Обе квадратуры строятся с одной свежей Γ и с прежними μ,U. Сравнение
# fA проводится до подбора нового корня и до обновления источников.
function _width_frozen_profile(store,ctx,sub,kT,raw,nodes,workers)
    energy=zeros(sub.length*length(nodes))
    A=zeros(ctx.p.nz,length(energy))
    for j in eachindex(nodes)
        _area_diagonals!(A,energy,ctx,sub,kT,raw.U,raw.mu,store,nodes,j,workers)
    end
    result=A*_contour_fermi.((energy.-raw.mu)./kT)
    all(isfinite,result) || error("нечисловая тепловая плотность на фиксированной Γ")
    return result
end
