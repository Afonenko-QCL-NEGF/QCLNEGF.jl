function _source_controls(steps,history,budget,constrained)
    steps isa Int && history isa Int && budget isa Int &&
        0<=history<=steps<=budget &&
        (steps==0 ? budget==0 : constrained && history!=1) ||
        throw(ArgumentError("неверная история инжекций для совместной подготовки"))
    return nothing
end

# Оставляем полную пару Y последней пробы. Она нужна для независимой
# подстановки перед переносом. В журнале каждой пробы сохраняются
# значения до переноса, после него и действительный выход карты.
function _source_entry(row)
    (;info,metrics,currents) = row
    b = currents.balance
    return (;row.j,row.trials,row.score,row.accepted,row.rejected,row.rejected_score,
        row.coefficients,row.count,row.change,row.input,row.output,
        info.before,info.alpha,info.lambda,info.raw_n,info.raw_p,info.raw_width,
        info.input_n,info.input_p,metrics.I,metrics.H,metrics.L1,metrics.wn,metrics.wp,
        metrics.width,metrics.rP,metrics.dU,metrics.psd,metrics.signed,
        currents.current,b.spread,b.field_plus_used,b.field_plus_fresh)
end

function _source_prepare(ctx,op,sub,kT,raw,nodes,workers,stencil,limiter,
        steps,history,budget)
    start = _source_start(raw,ctx.p,sub,nodes)
    memory = _source_memory(ctx.p,sub,nodes)
    log = NamedTuple[]
    run = _source_iteration!(memory,ctx,op,sub,kT,start,nodes,workers;
        steps,budget,depth=history,stencil,limiter,tolerance=1.e-11,
        observe=row->push!(log,_source_entry(row)))
    last = run.log
    reason = last.score<=1.e-11 ? :residual : last.j==steps ? :steps : :budget
    report = (;initial_U=start.U,initial_mu=start.mu,reason,log)
    return (;run.input,report)
end

# При выходе на дисковый путь повторяем всю карту F(Y), перенос
# X=Y−αq и F(X). Результат в хранилище принадлежит этому повтору.
function _source_compare(prepared,probe,root)
    row = last(prepared.report.log)
    row.input==root.U && prepared.report.initial_mu==root.mu ||
        error("изменён вход повторной подстановки инжекций")
    (;info,after) = probe
    all(k->abs(row[k]-info[k])<=1.e-10,
        (:before,:alpha,:lambda,:raw_n,:raw_p,:raw_width,:input_n,:input_p)) &&
        all(k->abs(row[k]-after.metrics[k])<=1.e-10,(:I,:H,:L1,:wn,:wp,:width,:rP,:dU,:psd)) &&
        norm(row.current-after.currents.current,Inf)<=1.e-8 &&
        norm(row.output-after.U,Inf)<=1.e-10 ||
        error("не воспроизведена последняя подстановка инжекций")
    return nothing
end
