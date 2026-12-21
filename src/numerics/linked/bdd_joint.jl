function _bdd_joint_pair(p,chain,thermal,op,kT,S,H,X,plan,seed,support,observe)
    (;rule,shift,workers,max_dress,max_upper) = plan
    other = (;rule...,phase=0.)
    mid = _field_zero_real(p,chain,thermal,op,other,kT,seed,max_dress,workers;
        observe=row->observe((;stage=:joint_lower,row...)))
    push!(support,(;line=:lower,phase=other.phase,steps=length(mid.history),
        mid.passed,mid.free_count,last=last(mid.history)))
    mid.passed && mid.free_count>=8 || return nothing
    upper = Ref{NamedTuple}()
    function watch(row)
        # При первой подстановке предыдущей функции Грина ещё нет.
        upper[] = row.step==1 ? (;row.step,row.rs,row.free) : (;row.step,row.rs,row.free,row.rg)
        observe((;stage=:joint_upper,upper[]...))
    end
    u = _field_pair_context(p,chain,thermal,op,rule,kT,shift,S,H,mid.used,X,workers;
        observe=watch,max_steps=max_upper,require_upper=false)
    push!(support,(;line=:upper,phase=other.phase,steps=upper[].step,passed=!isnothing(u),
        free_count=upper[].free,last=upper[]))
    isnothing(u) && return nothing
    u.input.U==X.U && all(k->view(getproperty(u.input,k),:,:,2:2:2rule.length,:)==
        getproperty(X,k),(:r,:n,:p,:h)) ||
        error("вход на исходных узлах изменён при совмещении фаз")
    _field_check_input(u.ctx,u.input)
    return u
end

function _bdd_joint_rows!(rows,par,ann,axis,electrostatics,plan,observe,observe_step,
        observe_sample)
    X = par.input
    previous = nothing
    for index in 1:2
        length(rows)<plan.max_steps || return :steps
        tag = (;axis.q,ann.order,index)
        a = _bdd_joint_step(par.ctx,ann,X,electrostatics,previous,tag,observe_sample)
        row = (;a.row...,axis,par.cutoff,ann.weights,ann.nodes,ann.faces,ann.err)
        push!(rows,row)
        observe((;stage=:joint_step,row))
        observe_step((;row,a.step...))
        row.consistent || return :measure
        minimum(row.check.minimum_psd)>=-1e-10 || return :positivity
        X = a.step.fresh
        previous = a.step.data
    end
    return :ok
end

"""
    linked_bdd_joint(p,chain,thermal,lower; thermal_energy,phonon_energy,
        electrostatics,stride,state,seed,max_bytes,order=2,max_steps=8,
        max_dress=210,max_upper=72,workers=Threads.nthreads(:default),grid=:standard,
        observe=identity,observe_step=identity,observe_sample=nothing)

Сравнить исходную меру, совмещение двух фаз по E, усреднение по k² и
оба изменения на общем входе `state` из `r,n,p,h,U`. В каждом варианте
второе измерение получает все свежие источники и новый потенциал. Вершины
рассеяния, группы LA и химический потенциал фиксированы.

`:complete` означает восемь проверенных подстановок, `:budget` сообщает
об исчерпании лимита, `:unresolved` о нарушении замыкания меры или PSD.
`interaction.before` и `interaction.after` содержат смешанные разности
только при полном сравнении. Балансы и невязки приведены для каждого
шага независимо от завершения. Наблюдатели шага и узла читают матрицы
до возврата из вызова, не меняя их. См. [`linked_bdd_joint_plan`](@ref).
"""
function linked_bdd_joint(p::LinkedProblem,chain,thermal,lower;thermal_energy,phonon_energy,
        electrostatics,stride,state,seed,max_bytes,order=2,max_steps=8,max_dress=210,
        max_upper=72,workers=Threads.nthreads(:default),grid=:standard,
        observe=identity,observe_step=identity,observe_sample=nothing)
    plan = linked_bdd_joint_plan(p,chain,thermal;thermal_energy,phonon_energy,electrostatics,
        stride,max_bytes,order,max_steps,max_dress,max_upper,workers,grid)
    (;rule,shift) = plan
    _check_ifr_vertex(lower,p.v)
    H,S = thermal.contour.rules[1].used,lower.used
    kT,Ω,v = _matsubara_real_input.((thermal_energy,phonon_energy,seed))
    v>0 && lower.passed && lower.free_count>=8 && size(S)==size(H) && all(isfinite,S) ||
        throw(ArgumentError("неверный старт или нижняя опора БДД"))
    rows,support = NamedTuple[],NamedTuple[]
    result(status,reason,interaction=nothing) = (;status,reason,plan.method,plan,
        thermal.mu,support,rows,interaction,physical_validation=:pending)
    plan.fits || return result(:budget,:memory)
    iszero(max_steps) && return result(:budget,:steps)
    c = _field_centres(chain,electrostatics.grids)
    op = _matsubara_scattering(p,Ω,kT;grid)
    op.transfer.omega==thermal.omega && op.transfer.moment==thermal.moment ||
        throw(ArgumentError("изменена тепловая сетка"))
    rings = map(o->_field_annular_rule(c,electrostatics.grids.κ,p.wk,o),(0,order))
    for q in 1:2
        length(rows)<max_steps || return result(:budget,:steps)
        par = if q==1
            ctx = _field_context(p,c,thermal,op,rule,kT,shift,S,H,workers)
            _field_check_input(ctx,state)
            (;ctx,input=state,cutoff=min(Float64(π),2rule.y*rule.step/rule.tau))
        else
            _bdd_joint_pair(p,c,thermal,op,kT,S,H,state,plan,v,support,observe)
        end
        isnothing(par) && return result(:budget,last(support).line)
        axis = _bdd_joint_axes(par.ctx,plan,q)
        for ann in rings
            reason = _bdd_joint_rows!(rows,par,ann,axis,electrostatics,plan,observe,observe_step,
                observe_sample)
            reason===:ok || return result(reason===:steps ? :budget : :unresolved,reason)
        end
    end
    before,after = map(i->_bdd_joint_difference(rows,order,i),(1,2))
    return result(:complete,:measured,(;before,after))
end
