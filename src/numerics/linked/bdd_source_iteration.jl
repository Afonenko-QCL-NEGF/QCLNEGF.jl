# На один вызов храним обе линии, две применённые и две полученные
# инжекции. На следующем вызове все шесть массивов перезаписываются.
function _source_memory(p,sub,nodes)
    dims = (p.r,p.r,sub.length,p.nk,length(nodes))
    keys = (:n,:p,:r,:h,:fresh_n,:fresh_p)
    blocks = NamedTuple{keys}(ntuple(_->Array{ComplexF64}(undef,dims),length(keys)))
    slice(a,j,k) = k==0 ? view(a,:,:,:,:,j) : view(a,:,:,:,k,j)
    read(key,j,k) = copy(slice(blocks[key],j,k))
    function put(key,j,k,A)
        block = slice(blocks[key],j,k)
        size(block)==size(A) || throw(DimensionMismatch("блок источников поля"))
        copyto!(block,A)
        return nothing
    end
    return (;get=read,put,blocks)
end

function _source_start(raw,p,sub,nodes)
    load(key) = cat((raw.get(key,j,0) for j in eachindex(nodes))...;dims=5)
    n,pair = load(:fresh_n),load(:fresh_p)
    size(n)==size(pair)==(p.r,p.r,sub.length,p.nk,length(nodes)) ||
        throw(DimensionMismatch("размер начальной пары источников"))
    return (;n,p=pair,U=copy(raw.U),raw.mu)
end

function _source_raw(Y)
    function read(key,j,k)
        A = key===:fresh_n ? Y.n : key===:fresh_p ? Y.p :
            throw(ArgumentError("неизвестное поле источника"))
        return k==0 ? copy(view(A,:,:,:,:,j)) : copy(view(A,:,:,:,k,j))
    end
    return (;get=read,Y.U,Y.mu)
end

function _source_probe!(store,ctx,op,sub,kT,Y,nodes,workers,stencil,limiter)
    _area_repeat!(store,ctx,sub,_source_raw(Y),nodes,workers,:midpoint,stencil;limiter)
    root = (;Y.U,Y.mu,roots=0)
    (;after,info,samples) = _area_constrained!(store,ctx,op,sub,kT,root,nodes,workers)
    m = after.metrics
    # Это правило выбора между двумя пробами. Для физической приёмки
    # нужны исходные уравнения, обе меры, балансы и свободные шаги.
    score = max(abs(info.before),abs(info.alpha),abs(info.lambda),
        info.raw_n,info.raw_p,info.raw_width,info.input_n,info.input_p,
        m.wn,m.wp,m.width,m.rP,m.dU/kT,abs(m.I-1.))
    isfinite(score) || error("нечисловая невязка источников поля")
    return (;after,info,samples,score)
end

function _source_fresh(store,probe,mu)
    return (;n=copy(store.blocks.fresh_n),p=copy(store.blocks.fresh_p),U=probe.after.U,mu)
end

function _source_probe_choice!(probe,move,fallback,previous)
    y = move.candidate
    if length(move.coefficients)==1
        return (;input=y,result=probe(y),accepted=false,rejected=:none,rejected_score=0.)
    end
    trial = try
        probe(y)
    catch err
        err isa _FieldTransferRange || rethrow()
        nothing
    end
    if !isnothing(trial) && trial.score<previous
        return (;input=y,result=trial,accepted=true,rejected=:none,rejected_score=0.)
    end
    rejected = isnothing(trial) ? :range : :score
    rejected_score = isnothing(trial) ? 0. : trial.score
    return (;input=fallback,result=probe(fallback),accepted=false,rejected,rejected_score)
end

# Передаётся полный вход Y. Ни прогноз, ни нормировка не подменяют
# фактические F(X). Возврат fresh позволяет проверить прямой шаг и
# продолжить решение с пустой историей без изменения меры.
function _source_iteration!(store,ctx,op,sub,kT,start,nodes,workers;
        steps,depth,budget=steps,stencil=7,limiter=:continuous,tolerance=0.,observe=identity)
    steps isa Int && steps>0 && budget isa Int && budget>0 && depth isa Int && depth>=0 &&
        isfinite(kT) && kT>0 && isfinite(tolerance) && tolerance>=0 && iseven(length(nodes)) &&
        nodes==linked_bdd_causal_nodes(length(nodes)÷2;area_rule=:midpoint) &&
        stencil in (5,7) && limiter===:continuous ||
        throw(ArgumentError("параметры совместного хода источников"))
    widths = ctx.el.grids.wˣ
    length(start.U)==ctx.p.nz && isfinite(start.mu) && all(isfinite,start.U) &&
        abs(dot(start.U,widths))<=1.e-10sum(widths) ||
        throw(ArgumentError("неверный потенциал на входе совместного хода"))
    weights = ctx.p.wk*transpose([u.weight for u in nodes])
    probe(Y) = _source_probe!(store,ctx,op,sub,kT,Y,nodes,workers,stencil,limiter)
    rows = NamedTuple[]
    move = (;candidate=start,coefficients=[1.],count=0,change=0.)
    fallback = start
    previous = Inf
    trials = 0
    for j in 1:steps
        # Не начинаем пробу ускорения, если не осталось места на возврат.
        if trials+1==budget && length(move.coefficients)>1
            move = (;candidate=fallback,coefficients=[1.],count=0,change=0.)
        end
        choice = _source_probe_choice!(probe,move,fallback,previous)
        (;input,result,accepted,rejected,rejected_score) = choice
        rejected===:none || empty!(rows)
        trials += rejected===:none ? 1 : 2
        fresh = _source_fresh(store,result,start.mu)
        (;after,score,info,samples) = result
        log = (;j,trials,score,accepted,rejected,rejected_score,
            move.coefficients,move.count,move.change,info,samples,after.metrics,
            after.currents,after.profile,input=input.U,output=after.U)
        observe(log)
        if j==steps || trials==budget || score<=tolerance
            return (;input,fresh,log)
        end
        move = _source_prediction!(rows,input,fresh,info,weights,kT,depth,widths)
        fallback,previous = fresh,score
    end
    error("нет результата совместного хода")
end
