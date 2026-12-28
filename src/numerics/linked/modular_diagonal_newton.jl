# Метрика заморожена на одном шаге Ньютона. В двух инжекциях учитываем
# меру кольца и ячейки энергии, в U — ширины пространственных ячеек.
# Отдельные масштабы двух линий не дают большой p скрыть невязку n.
function _modular_newton_metric(q,x,F)
    (;op,units) = q
    dims = size(x.n)
    if ndims(x.n)==4
        x.nodes==F.nodes && x.weights==F.weights &&
            x.bounds==F.bounds==_modular_phase_bounds(x.nodes,x.weights) ||
            throw(ArgumentError("изменилась фазовая мера"))
        dims==(op.nz,op.ne,op.nk,length(x.weights)) ||
            throw(DimensionMismatch("фазовые оси инжекций"))
    elseif dims!=(op.nz,op.ne,op.nk)
        throw(DimensionMismatch("оси диагональных инжекций"))
    end
    for state in (x,F)
        _modular_metric_axes(dims,state)
    end
    a = sqrt.(op.wk .* (units.spin*op.step/(2π)))
    # Линейный порядок блоков (z,E) в Julia — сначала k, затем фаза.
    ndims(x.n)==4 && (a = vec(a .* transpose(sqrt.(x.weights))))
    b = sqrt.(op.widths ./ sum(op.widths))
    function measure(X)
        blocks = reshape(X,op.nz,op.ne,:)
        sqrt(sum(a[k]^2*sum(abs2,view(blocks,:,:,k)) for k in eachindex(a)))
    end
    sn = max(measure(x.n),measure(F.n))
    sp = max(measure(x.p),measure(F.p))
    su = max(op.kT,norm(b.*x.U),norm(b.*F.U))
    # При пустой линии её масштаб задаёт вторая инжекция.
    floor = sqrt(eps(Float64))*max(sn,sp)
    sn,sp = max(sn,floor),max(sp,floor)
    all(t->isfinite(t) && t>0,(sn,sp,su)) ||
        throw(ArgumentError("не определён масштаб координат Ньютона"))
    return (;dims=size(x.n),n=a./sn,p=a./sp,U=b./su,scales=(;n=sn,p=sp,U=su))
end

function _modular_metric_axes(dims,x)
    Base.require_one_based_indexing(x.n,x.p,x.U)
    size(x.n)==size(x.p)==dims && size(x.U)==(first(dims),) ||
        throw(DimensionMismatch("оси инжекций и общего потенциала"))
end

function _modular_newton_pack(metric,x)
    _modular_metric_axes(metric.dims,x)
    nz,ne = metric.dims[1:2]
    N = prod(metric.dims)
    z = Vector{Float64}(undef,2N+nz)
    for k in eachindex(metric.n)
        for i in (k-1)*nz*ne+1:k*nz*ne
            z[i] = metric.n[k]*x.n[i]
            z[N+i] = metric.p[k]*x.p[i]
        end
    end
    for i in 1:nz
        z[2N+i] = metric.U[i]*x.U[i]
    end
    return z
end

function _modular_newton_unpack(metric,z)
    nz,ne = metric.dims[1:2]
    N = prod(metric.dims)
    Base.require_one_based_indexing(z)
    size(z)==(2N+nz,) || throw(DimensionMismatch("длина вектора Ньютона"))
    n = Array{Float64}(undef,metric.dims)
    p = similar(n)
    U = Vector{Float64}(undef,nz)
    for k in eachindex(metric.n)
        for i in (k-1)*nz*ne+1:k*nz*ne
            n[i] = z[i]/metric.n[k]
            p[i] = z[N+i]/metric.p[k]
        end
    end
    for i in 1:nz
        U[i] = z[2N+i]/metric.U[i]
    end
    return (;n,p,U)
end

# При фиксированных Γ и U отклик L линеен по n. Поэтому DI[w]=1
# для w=(n,-n,0)/I без дополнительного действия якобиана.
function _modular_newton_border(x,I)
    n = x.n ./ I
    return (;n,p=-n,U=zero(x.U))
end

# A=B+w*DI, B=Id−DF, b=f+w*c, f=F−x, c=1−I. Арнольди для A,b даёт
# A V=Q H, t=DI V, q=Q'w. Внутри этого же пространства минимизируем
# ||f−B V y||² + |c−t y|², сохраняя все исходные строки. Компоненту
# w вне Q учитываем последней строкой малой задачи. Хранить B V не надо.
function _modular_newton_reduced(H,t,q,ww,beta,c,j)
    a = view(H,1:j+1,1:j)
    d = view(t,1:j)
    u = view(q,1:j+1)
    extra = max(0.,ww-dot(u,u))
    scale = sqrt(1+extra)
    M = Matrix{Float64}(undef,j+2,j)
    rhs = Vector{Float64}(undef,j+2)
    for i in 1:j+1
        rhs[i] = (i==1 ? beta : 0.)-u[i]*c
        for k in 1:j
            M[i,k] = a[i,k]-u[i]*d[k]
        end
    end
    rhs[end] = scale*c
    M[end,:] .= scale.*d
    y = qr(M,ColumnNorm()) \ rhs
    s = c-dot(d,y)
    r = -(a*y)
    r[1] += beta
    bordered = norm(r)
    raw = hypot(norm(r .- u.*s),sqrt(extra)*s)
    return y,(;raw,number=s,bordered)
end

# При закрытии AV = VH + z eⱼ'. Проецируем обе внешние компоненты
# вместе, иначе теряется 2⟨u,z⟩(c−t'y)yⱼ. Малый z не нормируем.
function _modular_newton_closed(H,t,q,V,w,beta,c,j,z)
    a,d,b = view(H,1:j,1:j),view(t,1:j),view(q,1:j)
    u = copy(w)
    for i in 1:j
        axpy!(-b[i],V[i],u)
    end
    R = qr!(hcat(u,z)).R
    M = [a-b*d'; R[:,1]*d'; d']
    M[j+1:end-1,j] .-= R[:,2]
    rhs = [-c.*b; c.*R[:,1]; c]
    rhs[1] += beta
    y = qr(M,ColumnNorm()) \ rhs
    s = c-dot(d,y)
    r = -(a*y)
    r[1] += beta
    raw = hypot(norm(r .- b.*s),norm(R*[s,y[end]]))
    return y,(;raw,number=s,bordered=hypot(norm(r),norm(z)*y[end]))
end

# action(v) возвращает Bv и DI[v]. На каждую колонку приходится
# единственный Jv. Повторная ортогонализация особенно важна у корня.
function _modular_newton_krylov(action,f,w,c,dim,rtol)
    base = hypot(norm(f),c)
    b = f .+ c.*w
    beta = norm(b)
    ww = dot(w,w)
    if !isfinite(ww) || !isfinite(beta) || beta<=eps(Float64)*base
        return nothing,(;iterations=0,base,ratio=1.,raw=norm(f),number=c,bordered=beta,
            stop=:border_cancelled)
    end
    V = Vector{Float64}[b./beta]
    H = zeros(dim+1,dim)
    t = zeros(dim)
    q = zeros(dim+1)
    q[1] = dot(first(V),w)
    for j in 1:dim
        z,number = action(V[j])
        t[j] = number
        axpy!(number,w,z)
        initial = norm(z)
        for pass in 1:2, i in 1:j
            a = dot(V[i],z)
            H[i,j] += a
            axpy!(-a,V[i],z)
        end
        h = norm(z)
        isfinite(h) && isfinite(initial) || error("нечисловая колонка Арнольди")
        closed = h<=32eps(Float64)*initial
        if !closed
            H[j+1,j] = h
            z ./= h
            push!(V,z)
            q[j+1] = dot(z,w)
        end
        y,r = if closed
            _modular_newton_closed(H,t,q,V,w,beta,c,j,z)
        else
            _modular_newton_reduced(H,t,q,ww,beta,c,j)
        end
        ratio = hypot(r.raw,r.number)/base
        isfinite(ratio) && all(isfinite,y) || error("нечисловое решение малой задачи GMRES")
        if ratio<=rtol || closed || j==dim
            step = zero(f)
            for i in 1:j
                axpy!(y[i],V[i],step)
            end
            # Глубина ограничена остатком бюджета минус одна прямая проба.
            # При сомнительном закрытии проверяем собранный вектор, а не y.
            if closed && ratio<=rtol
                j==dim && return step,(;iterations=j,base,ratio,r...,stop=:unchecked_closure)
                Bv,Dv = action(step)
                s = c-Dv
                Bv .= f .- Bv
                raw = norm(Bv)
                axpy!(s,w,Bv)
                bordered = norm(Bv)
                ratio = hypot(raw,s)/base
                isfinite(ratio) && isfinite(bordered) || error("нечисловая проверка GMRES")
                stop = ratio<=rtol ? :linear_tolerance : :invariant_space
                return step,(;iterations=j,base,ratio,raw,number=s,bordered,stop,verified=true)
            end
            stop = ratio<=rtol ? :linear_tolerance : closed ? :invariant_space : :krylov_limit
            return step,(;iterations=j,base,ratio,r...,stop)
        end
    end
    throw(ArgumentError("нужен хотя бы один шаг GMRES"))
end

function _modular_newton_linear(q,x,F,m,metric,dim,rtol,jv)
    f = _modular_newton_pack(metric,F)
    f .-= _modular_newton_pack(metric,x)
    w = _modular_newton_pack(metric,_modular_newton_border(x,m.I))
    function action(z)
        v = _modular_newton_unpack(metric,z)
        jv[] += 1
        a = _modular_diagonal_tangent(q,x,v)
        Bv = _modular_newton_pack(metric,a)
        Bv .= z .- Bv
        return Bv,a.I
    end
    step,info = _modular_newton_krylov(action,f,w,1-m.I,dim,rtol)
    return isnothing(step) ? nothing : _modular_newton_unpack(metric,step),info
end

_modular_newton_merit(m) = max(m.wn,m.wp,m.width,m.dU,m.rP,abs(m.mean),abs(1-m.I))

function _modular_newton_trial(x,v,alpha)
    y = (;n=x.n .+ alpha.*v.n,p=x.p .+ alpha.*v.p,U=x.U .+ alpha.*v.U,x.mu)
    all(isfinite,y.U) || error("нечисловой пробный потенциал")
    cn,cp = max(0.,-minimum(y.n)),max(0.,-minimum(y.p))
    clip_max = max(cn,cp)
    clip_relative = max(cn/max(maximum(abs,x.n),cn,floatmin(Float64)),
        cp/max(maximum(abs,x.p),cp,floatmin(Float64)))
    info = _modular_clip_diagonal!(y,length(x.U))
    return y,(;info...,clip_max,clip_relative)
end

# Ошибки формы задачи и программные ошибки пробрасываются вызывающему.
# Полюс пробной цепи, потеря конечности или отказ факторизации сокращают шаг.
function _modular_newton_numerical(err)
    err isa CompositeException && return all(_modular_newton_numerical,err.exceptions)
    if err isa TaskFailedException
        return all(a->_modular_newton_numerical(a.exception),Base.current_exceptions(err.task))
    end
    return err isa Union{ErrorException,DomainError,OverflowError,LinearAlgebra.SingularException,
        LinearAlgebra.PosDefException,LinearAlgebra.LAPACKException,ArgumentError}
end

const _MODULAR_TRANSFER_WARMUP = 224
const _MODULAR_TRANSFER_NEWTON = (;outer=32,krylov=128,linear_rtol=.03,backtracks=12)

export linked_modular_direct_plan

"""
    linked_modular_direct_plan()

Добавка к памяти и диску обычной подготовки `transfer_newton` при
`newton_acceptance=:direct`, в байтах. Журнал содержит только скаляры
и имена нарушений. Для 32 внешних шагов, 13 проб на шаг и двух крайних
измерений нужно не более 450 записей. Матрицы одного прямого отклика
помещаются в обычный резерв полного свободного шага.
"""
linked_modular_direct_plan() = (;extra_bytes=2^24,disk_bytes=2^24)

function _modular_newton_log_bytes(q,acceptance)
    acceptance===:raw && return 0
    acceptance===:direct && _modular_la_profile(q.model) &&
        q.dispersion===:causal && q.pad==q.line.h*abs(q.line.shift) && iszero(q.line.margin) &&
        !hasproperty(q,:offgrid) && !hasproperty(q,:la_sampling) ||
        throw(ArgumentError("прямая проверка Ньютона требует БДД M5…M8 или S с причинным дополнением на центрах"))
    return linked_modular_direct_plan().extra_bytes
end

# Ветвь :direct извлекает все семь строк и компактный образ из одного
# полного F. Хранить его матрицы между пробами не требуется.
function _modular_newton_direct(m,shift)
    metrics = NamedTuple{_MODULAR_FIELD_READINGS}(map(k->m[k],_MODULAR_FIELD_READINGS))
    return (;metrics,linked_modular_step_score(metrics,shift)...)
end

function _modular_newton_eval(q,x,acceptance)
    if acceptance===:raw
        F,m = _modular_damped(q,x,x.n)
        return F,m,nothing
    end
    acceptance===:direct || throw(ArgumentError("неизвестное правило приёма шага Ньютона"))
    result = linked_modular_step(q,_modular_expand(x);audit=true,check_pairs=true)
    v = result.metrics
    m = (;v.I,v.wn,v.wp,v.width,v.rP,v.dU,v.mean)
    return _modular_compact(q,result.fresh),m,_modular_newton_direct(v,q.line.shift)
end

_modular_newton_ready(merit,direct) = merit<=1.e-11 && (isnothing(direct) || direct.R<=1)

function _modular_direct_accept(previous,trial,alpha,measurable)
    return measurable && (previous.W>1 || trial.W<=1) && trial.R<previous.R &&
        (trial.R<=(1-1.e-4*alpha)*previous.R || trial.R<=1)
end

# Резерв исходных и пробных состояний, базиса, рабочих векторов и малой
# задачи. Одно F нужно на входе и ещё одно на проверку направления.
function _modular_newton_workspace(nz,ne,nk,budget,krylov)
    n = 2big(nz)*ne*nk+nz
    dim = Int(min(krylov,n,max(0,budget-2)))
    bytes = 8n*(dim+16)+8big(dim+2)*(6dim+16)
    return (;dim,bytes)
end

# Добавка к required_bytes плана точки. Если разогрев закончился раньше,
# это уже готовый вход свободной серии и расход не увеличится.
function _modular_transfer_newton_bytes(nz,ne,nk,steps)
    min(nz,ne,nk)>0 && 1<=steps<=1049 ||
        throw(ArgumentError("неверные размеры или бюджет подготовки transfer_newton"))
    budget = steps-_MODULAR_TRANSFER_WARMUP
    budget<=0 && return 0
    bytes = _modular_newton_workspace(nz,ne,nk,budget,_MODULAR_TRANSFER_NEWTON.krylov).bytes
    bytes<=typemax(Int) || throw(ArgumentError("слишком большой размер задачи Ньютона"))
    return Int(bytes)
end

function _modular_newton_groups(q)
    g,_ = _modular_group_graph(q.op,q.line.shift,q.groups)
    g.groups==g.rings.groups==1 ||
        throw(ArgumentError("одного условия числа недостаточно для несвязанных классов"))
    return nothing
end

# Проверяем до разогрева, даже если его первых шагов могло бы хватить.
function _modular_transfer_newton_plan(q,accelerator,steps;newton_acceptance=:raw)
    accelerator===:diagonal && _modular_la_profile(q.model) &&
        !iszero(q.line.shift) && q.line.backend===:band && q.groups.groups==1 ||
        throw(ArgumentError("transfer_newton требует поля, M5…M8 или S и полосной диагональной подготовки с одной группой"))
    (;nz,ne,nk) = q.op
    extra = _modular_transfer_newton_bytes(nz,ne,nk,steps)
    peak = big(q.storage.required_bytes)
    if steps>_MODULAR_TRANSFER_WARMUP
        peak = max(peak,_modular_diagonal_tangent_bytes(q))
    end
    peak += _modular_newton_log_bytes(q,newton_acceptance)
    peak+extra<=q.max_bytes ||
        throw(ArgumentError("для точки с подготовкой transfer_newton нужно до $(peak+extra) байт"))
    _modular_newton_groups(q)
    return nothing
end

function _modular_newton_validate(q,x,budget,outer,krylov,linear_rtol,backtracks;newton_acceptance=:raw)
    1<=budget<=1042 && outer>0 && krylov>0 && 0<linear_rtol<1 && 0<=backtracks<=52 ||
        throw(ArgumentError("неверный бюджет Ньютона, размер GMRES или параметры шага"))
    !iszero(q.line.shift) && q.model.representation===:bdd_coordinates &&
        q.line.backend===:band && q.op.covariance===:diagonal ||
        throw(ArgumentError("для Ньютона нужна полевая диагональная БДД"))
    _modular_newton_groups(q)
    (;nz,ne,nk) = q.op
    x isa NamedTuple && all(s->hasproperty(x,s),(:n,:p,:U,:mu)) &&
        x.mu isa Float64 && isfinite(x.mu) && x.U isa AbstractVector{Float64} &&
        length(x.U)==nz && all(isfinite,x.U) && all(A->A isa _ModularDiagonalArray &&
        size(A)==(nz,ne,nk) && all(z->isfinite(z) && z>=0,A),(x.n,x.p)) ||
        throw(ArgumentError("нужно конечное компактное состояние с неотрицательными n,p"))
    work = _modular_newton_workspace(nz,ne,nk,budget,krylov)
    peak = _modular_diagonal_tangent_bytes(q)
    log_bytes = _modular_newton_log_bytes(q,newton_acceptance)
    if newton_acceptance===:direct
        peak = max(peak,q.storage.required_bytes)
    end
    bytes = peak+work.bytes+log_bytes
    bytes<=q.max_bytes || throw(ArgumentError("для Ньютона нужно до $bytes байт"))
    return work.dim
end

"""
    _modular_diagonal_newton(q,x; budget=1042, outer=24, krylov=32,
                             linear_rtol=.03, backtracks=12, observe=identity,
                             newton_acceptance=:raw)

Пробная подготовка при ненулевом поле с одной связной группой. Вход
и `state` имеют компактные независимые n,p,U и неизменный mu. Бюджет
равен числу сырых вызовов F и действий Jv вместе с первой проверкой и
отклонёнными пробами. Если уже был разогрев, вычтите его из 1042.
Восемь свободных шагов выполняются отдельно.

Окаймление используется для построения базиса GMRES. В малой задаче
минимизируются исходные строки и условие числа. Проба принимается
по умолчанию при уменьшении максимума семи невязок с учётом числа после
фактической коррекции знака. Временный рост ошибки числа указан
в `number_growth`. В `history` сохраняются все попытки сокращения шага.
При остановке возвращается лучшее принятое состояние, включая начальное.
При `newton_acceptance=:direct` каждое F измеряет полный шаг. Проверяются
убывание R и сохранение уже выполненного условия окна. Для `:prepared`
требуются малость семи невязок и R≤1. Проверки окна и восьми свободных
шагов для физической приёмки остаются обязательными.
"""
function _modular_diagonal_newton(q,x;budget::Int=1042,outer::Int=24,krylov::Int=32,
        linear_rtol::Real=.03,backtracks::Int=12,observe=identity,on_initial=nothing,
        newton_acceptance::Symbol=:raw)
    dim = _modular_newton_validate(q,x,budget,outer,krylov,linear_rtol,backtracks;newton_acceptance)
    F,m,direct = _modular_newton_eval(q,x,newton_acceptance)
    initial = m
    initial_direct = direct
    f_calls,jv = 1,Ref(0)
    accepted = 0
    history = NamedTuple[]
    status,reason = :outer_limit,"исчерпано число внешних шагов"
    merit = _modular_newton_merit(m)
    if !isnothing(on_initial)
        isnothing(direct) ? on_initial(m,merit) : on_initial(m,merit,direct)
    end
    for step in 1:outer
        if _modular_newton_ready(merit,direct)
            status,reason = :prepared,"достигнут допуск сырой подстановки"
            break
        elseif !(m.I>0 && isfinite(inv(m.I)))
            status,reason = :zero_number,"нет измеримого направления изменения числа"
            break
        elseif budget-f_calls-jv[]<2
            status,reason = :budget,"нет бюджета на действие якобиана и проверку пробы"
            break
        end

        attempts = NamedTuple[]
        previous = merit
        number = abs(m.I-1.)
        previous_jv = jv[]
        depth = min(dim,budget-f_calls-jv[]-1)
        metric = _modular_newton_metric(q,x,F)
        direction,info = try
            _modular_newton_linear(q,x,F,m,metric,depth,linear_rtol,jv)
        catch err
            _modular_newton_numerical(err) || rethrow()
            status,reason = :linear_failure,sprint(showerror,err)
            nothing,(;iterations=jv[]-previous_jv,stop=:linear_failure)
        end
        improved = false
        alpha = 0.
        clip_max = 0.
        if isnothing(direction)
            if info.stop===:border_cancelled
                status,reason = :border_cancelled,"окаймлённая правая часть потеряла ранг"
            end
        else
            for cut in 0:backtracks
                f_calls+jv[]<budget || break
                a = ldexp(1.,-cut)
                correction = (;clipped=0,amount=0.,clip_max=0.,clip_relative=0.)
                local trial,Fnext,next,next_direct
                try
                    trial,correction = _modular_newton_trial(x,direction,a)
                    clip_max = max(clip_max,correction.clip_max)
                    f_calls += 1
                    Fnext,next,next_direct = _modular_newton_eval(q,trial,newton_acceptance)
                catch err
                    _modular_newton_numerical(err) || rethrow()
                    push!(attempts,(;alpha=a,accepted=false,valid=false,correction...,
                        calls=f_calls+jv[],reason=sprint(showerror,err)))
                    continue
                end
                test = _modular_newton_merit(next)
                # После ограничения знака может исчезнуть вся заполненная
                # линия. Даже уменьшив максимум невязок, такая проба
                # уничтожает направление числа следующего шага (9405).
                measurable = next.I>0 && isfinite(inv(next.I))
                improved = if isnothing(direct)
                    measurable && test<previous && (test<=(1-1.e-4*a)*previous || test<=1.e-11)
                else
                    _modular_direct_accept(direct,next_direct,a,measurable)
                end
                attempt = (;alpha=a,accepted=improved,valid=true,measurable,correction...,
                    calls=f_calls+jv[],merit=test,number_growth=abs(next.I-1.)-number,metrics=next)
                isnothing(next_direct) || (attempt=(;attempt...,direct=next_direct))
                push!(attempts,attempt)
                if improved
                    x,F,m,merit,alpha = trial,Fnext,next,test,a
                    direct = next_direct
                    accepted += 1
                    break
                end
            end
            if !improved
                if f_calls+jv[]==budget
                    status,reason = :budget,"исчерпан бюджет при сокращении шага"
                else
                    status,reason = :line_search_failed,"прямое измерение не подтвердило достаточного убывания"
                end
            elseif _modular_newton_ready(merit,direct)
                status,reason = :prepared,"достигнут допуск сырой подстановки"
            elseif budget-f_calls-jv[]<2
                status,reason = :budget,"нет бюджета на следующий шаг и проверку"
            end
        end
        row = (;step,accepted=improved,alpha,previous,merit,metrics=m,
            number_growth=abs(m.I-1.)-number,clip_max,scales=metric.scales,gmres=info,
            trials=attempts,f_calls,jv_calls=jv[],calls=f_calls+jv[])
        isnothing(direct) || (row=(;row...,direct))
        push!(history,row)
        observe(row)
        (!improved || status in (:prepared,:budget)) && break
    end
    result = (;state=x,status,reason,metrics=m,initial,merit,history,accepted,
        f_calls,jv_calls=jv[],calls=f_calls+jv[])
    return isnothing(direct) ? result : (;result...,acceptance=:direct,initial_direct,direct)
end

# Разогрев уже оплачен. При пропуске Ньютона сохраняем последние
# показания transfer до смешивания, без скрытого сырого вызова F.
function _modular_after_transfer(q,x,records,steps,observe;newton_acceptance=:raw)
    warmup = length(records)
    # Для :direct резерв GMRES рассчитан на остаток после всех 224 шагов.
    # Даже досрочно готовый transfer ещё не проверял фактический вход.
    budget = steps-(newton_acceptance===:direct ? _MODULAR_TRANSFER_WARMUP : warmup)
    parameters = _MODULAR_TRANSFER_NEWTON
    history = NamedTuple[]
    m = last(records).metrics
    ready = _modular_preready(m)
    if newton_acceptance===:raw && (ready || iszero(budget))
        status,reason = ready ? (:warmup_ready,"достигнут допуск при разогреве") :
            (:warmup_only,"весь бюджет израсходован на разогрев")
        return x,(;warmup,budget,parameters...,calls=0,f_calls=0,jv_calls=0,
            status,reason,accepted=0,initial=m,metrics=m,merit=_modular_newton_merit(m),history)
    end
    # Номера шагов общие с разогревом и свободными подстановками.
    # calls в строке и в её пробах отсчитывается от первого сырого F.
    function on_initial(metrics,merit,direct=nothing)
        row = (;step=warmup+1,mode=:newton,outer=0,metrics,merit,x.mu,
            calls=1,f_calls=1,jv_calls=0)
        observe(isnothing(direct) ? row : (;row...,direct))
    end
    function on_outer(row)
        item = (;row...,outer=row.step,step=warmup+row.calls)
        push!(history,item)
        observe((;item...,mode=:newton,x.mu))
    end
    r = _modular_diagonal_newton(q,x;budget,parameters...,observe=on_outer,on_initial,newton_acceptance)
    info = (;warmup,budget,parameters...,r.calls,r.f_calls,r.jv_calls,
        r.status,r.reason,r.accepted,r.initial,r.metrics,r.merit,history)
    if newton_acceptance===:direct
        info = (;info...,r.acceptance,r.initial_direct,r.direct)
    end
    return r.state,info
end
