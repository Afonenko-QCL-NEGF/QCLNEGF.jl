export linked_modular_phase_budget, linked_modular_phase_state, linked_modular_phase_sigma

"""
    linked_modular_phase_budget(nz,ne,nk,pad,workers,count;history=0,degree=0,
        real_history=false,charge_method=:legacy)

Запас сверх обычного плана точки БДД для `count` фаз. Включает обе
пары, общую дисперсию, таблицу ядер Коши, подготовку с историей,
поочерёдные полные отклики и их среднее. Для явного `charge_method`
добавляются пробные прямые ответы, а при работе с производной также
базис Крылова, отдельная дисперсия и рабочая память касательной.
Полные снимки прежних шагов,
внутреннюю память библиотек и журнал приложения учитывают отдельно.
"""
function linked_modular_phase_budget(nz::Int,ne::Int,nk::Int,pad::Int,workers::Int,count::Int;
        history::Int=0,degree::Int=0,real_history::Bool=false,charge_method::Symbol=:legacy)
    min(nz,ne,nk,workers,count)>0 && pad>=0 && 0<=history<=24 &&
        degree in (0,1,3,7,11) && big(ne)*count>degree ||
        throw(ArgumentError("неверный план передачи по фазам"))
    m = big(nz)*ne*nk
    span = big(ne)+2big(pad)
    span*16m*count<=big(typemax(Int))*ne ||
        throw(ArgumentError("переполнение дисперсионной полосы"))
    # Столько же мест, сколько в _modular_sigma_plan.
    len = nextprod((2,3,5),2*(ne+pad)-1)
    slots = min(big(workers),big(nz)*nk)
    fft = 16big(len)*(big(count)^2+slots*(count+1)+2)
    if degree>0
        # Общая ось, каналы Бернштейна, торцы и буферы каждого исполнителя.
        n = big(count)*ne
        extent = 2big(count)*(ne+big(pad))-1
        extent<=typemax(Int) || throw(ArgumentError("переполнение общей оси Γ"))
        len = nextprod((2,3,5),Int(extent))
        fft += 16big(len)*(degree+6+2slots)+8n*slots*(degree+2)+2^16
    end
    sigma = 16big(nz)*span*nk*count
    state = 16m*count+8big(nz)+8*(3big(count)+2)
    # На каждую запись истории по два вектора ComplexF64 из Γ,n,p,U
    # либо вещественная невязка Γ,n,p,U и вещественная проба n,p,U.
    # При вещественной истории 32nz байт на столбец покрывают два U
    # и одну дополнительную компоненту невязки числа (16nz+8 байт).
    # Ещё четыре диагональные линии одной фазы при общей свёртке LA.
    lines = real_history ? 5 : 12
    compact = 8m*count*(24+lines*big(history))+32big(nz)*(history+1)+32big(nz)*ne
    full = 16m*(6big(nz)+24)
    tables = 1024big(count)*(big(ne)+nz+1)+2^20
    # Поток через период, две сгруппированные диагонали, скалярные суммы.
    flux = 8big(ne)*(nk*count*(1+2big(nz))+8)
    extra = fft+sigma+compact+full+tables+flux
    charge_method in (:legacy,:anderson,:metric,:constrained,:krylov,:drift_krylov,:filling) ||
        throw(ArgumentError("неизвестный метод подготовки заряда"))
    if charge_method in (:krylov,:drift_krylov,:filling)
        # История ещё занята при проверке проб. Касательная строит свой
        # план БПФ, две дисперсии и пары вариаций с внешними периодами.
        extra += 32state+2sigma+fft
        # Дополнительная касательная в F(x) удерживает предыдущий
        # столбец. Для люфта Q нужна проекция столбца WA u / DI u.
        charge_method===:drift_krylov && (extra += 2state)
    elseif charge_method!==:legacy
        # Прямые проверки смешанной пробы, опоры и пробной комбинации.
        extra += (charge_method===:constrained ? 6 : 3)*state
    end
    extra<=typemax(Int) || throw(ArgumentError("переполнение плана передачи по фазам"))
    return (;extra_bytes=Int(extra),state_bytes=Int(state),sigma_bytes=Int(sigma))
end

function _modular_phase_bounds(nodes,weights)
    nodes isa Vector{Float64} && weights isa Vector{Float64} ||
        throw(ArgumentError("нужны вещественные узлы и веса Float64"))
    _modular_cell_rule(nodes,weights)
    bounds = [-.5; cumsum(weights) .- .5]
    bounds[end] = .5
    all(i->bounds[i]<nodes[i]<bounds[i+1],eachindex(nodes)) ||
        throw(ArgumentError("узел должен лежать строго внутри собственного интервала"))
    return bounds
end

function _modular_phase_axes(q,count;degree=0,history=q.storage.history,real_history=false)
    (;op,line,pad,storage,workers,units) = q
    (;nz,ne,nk) = op
    q.dispersion===:causal && _modular_diagonal_profile(q.model) && line.backend===:band &&
        op.covariance===:diagonal && 0<op.kT<Inf && all(u->0<u<Inf,units) ||
        throw(ArgumentError("нужна координатная БДД с причинной диагональной дисперсией"))
    plan = linked_modular_phase_budget(nz,ne,nk,pad,workers,count;history,degree,real_history)
    required = big(storage.required_bytes)+plan.extra_bytes
    required<=q.max_bytes || throw(ArgumentError("для передачи по фазам нужно $required байт"))
    _modular_fill_start_axes(q;allow_zero=true)
    _modular_cell_offset(q,0.)
    _modular_cell_reuse_layout(q)
    tol = 64eps(Float64)*maximum(abs,op.en)
    all(d->abs(d-op.step)<=tol,diff(op.en)) && all(w->0<w<Inf,op.wk) &&
        isapprox(dot(op.widths,q.el.profiles.Nᴰ),units.target_dimless;rtol=128eps(Float64)*nz) ||
        throw(ArgumentError("изменились мера интегрирования или донорный лист"))
    s = hasproperty(q,:offgrid) && !hasproperty(q,:la_sampling) ? q.offgrid.factor : 1
    _modular_phase_transfers(q,s)
    for t in op.terms
        _modular_phase_coarse_term(op,t,s)
    end
    return nothing
end

function _modular_phase_input(q,x;history=q.storage.history,real_history=false)
    x isa NamedTuple && all(k->hasproperty(x,k),(:n,:p,:U,:mu,:nodes,:weights,:bounds)) ||
        throw(ArgumentError("нужны обе инжекции, U, μ и разбиение общей ячейки"))
    na = length(x.nodes)
    degree = get(x,:degree,0)
    _modular_phase_axes(q,na;degree,history,real_history)
    x.bounds isa Vector{Float64} && x.bounds==_modular_phase_bounds(x.nodes,x.weights) ||
        throw(ArgumentError("изменились границы интервалов"))
    _modular_continuous_axes(q.op.ne,x.nodes,x.weights,degree)
    (;nz,ne,nk) = q.op
    all(A->A isa AbstractArray{Float64,4} && size(A)==(nz,ne,nk,na),(x.n,x.p)) &&
        x.mu isa Float64 && isfinite(x.mu) && x.U isa AbstractVector{Float64} && length(x.U)==nz &&
        all(isfinite,x.U) || throw(ArgumentError("неверное состояние на осях (z,E,k,фаза)"))
    Base.require_one_based_indexing(x.n,x.p,x.U)
    all(i->x.n[i]>=0 && x.p[i]>=0 && isfinite(x.n[i]+x.p[i]),eachindex(x.n,x.p)) ||
        throw(ArgumentError("нужна конечная неотрицательная пара на каждом узле"))
    for t in x.nodes
        _modular_cell_problem(q,t) # проверка представимости на всей оси
    end
    return nothing
end

"""
    linked_modular_phase_state(q,x,nodes,weights;degree=0)

Повторить исходную диагональную пару на общей положительной мере.
`nodes` возрастают от −1/2 до 1/2 в долях шага, каждый строго внутри
интервала шириной `weights[a]`. Инжекции n,p в E₀ на осях (z,E,k,фаза).
Слой не перезаполняется даже при нулевом поле. Для тепловой подготовки
используйте [`linked_modular_phase_prepare`](@ref). После сохранения нужен
полный набор `(;n,p,U,mu,nodes,weights,bounds,degree)` без повторения средних.
По умолчанию Γ постоянна внутри каждого подынтервала. Для равномерных
середин степени 1, 3, 7 и 11 задают непрерывную интерполяцию между
соседними узлами с переходом на линейную при отрицательном коэффициенте
Бернштейна или неполном шаблоне.
"""
function linked_modular_phase_state(q,x,nodes,weights;degree::Int=0)
    _modular_phase_axes(q,length(nodes);degree)
    t,w = collect(Float64,nodes),collect(Float64,weights)
    bounds = _modular_phase_bounds(t,w)
    if x.n isa _ModularDiagonalArray
        _modular_cell_compact(q,x)
        compact = x
    else
        _modular_validate_state(q,x)
        compact = _modular_compact(q,x)
    end
    expand(A) = repeat(A,1,1,1,length(t))
    state = (;n=expand(compact.n),p=expand(compact.p),U=copy(x.U),x.mu,nodes=t,weights=w,bounds,degree)
    _modular_phase_input(q,state)
    return state
end

_modular_phase_slice(x,a) = (;n=selectdim(x.n,4,a),p=selectdim(x.p,4,a),x.U,x.mu)

# d = i-j. При d=±1 расстояние до ближайшей грани вычисляем
# без вычитания двух больших индексов. Главная часть при d=0
# относится только к интервалу наблюдения.
function _modular_phase_kernel!(v,radius,t,l,r)
    width = r-l
    v[1] = (log(abs(t-l))-log(abs(t-r)))/(2π)
    right = (t+.5)+(.5-r)
    left = (.5-t)+(l+.5)
    for d in 1:radius
        v[d+1] = log1p(width/((d-1)+right))/(2π)
        v[end-d+1] = -log1p(width/((d-1)+left))/(2π)
    end
    return v
end

# K̂[d,b,a] переводит ширину фазы b в дисперсию фазы a.
# В подготовке таблица остаётся той же при каждой замене обеих линий.
function _modular_phase_fft(q,x)
    degree = get(x,:degree,0)
    degree>0 && return _modular_bernstein_fft(q,x,degree)
    plan = _modular_cell_reuse_layout(q).plan
    (;count,radius) = plan
    (;forward,backward) = _modular_sigma_kernel(plan)
    na = length(x.nodes)
    K = zeros(ComplexF64,count,na,na)
    tmp = Vector{ComplexF64}(undef,count)
    for a in 1:na, b in 1:na
        fill!(tmp,0.)
        _modular_phase_kernel!(tmp,radius,x.nodes[a],x.bounds[b],x.bounds[b+1])
        forward*tmp
        @views K[:,b,a] .= tmp ./ count
    end
    return (;K,forward,backward,plan)
end

function _modular_phase_sigma(q,x,fft;reuse_pairs=false,usage=nothing)
    hasproperty(fft,:bernstein) && return _modular_continuous_sigma(q,x,fft;reuse_pairs,usage)
    reuse_pairs && throw(ArgumentError("повторное использование пары требует непрерывную Γ"))
    (;nz,ne,nk) = q.op
    (;K,forward,backward) = fft
    (;slots,count,pad,span) = fft.plan
    na = length(x.nodes)
    sigma = Array{ComplexF64}(undef,nz,span,nk,na)
    N._production_worker_ranges!(nz*nk,slots;nested=true) do _,lo,hi
        y = Vector{ComplexF64}(undef,count)
        spectrum = Matrix{ComplexF64}(undef,count,na)
        for job in lo:hi
            i,k = mod1(job,nz),cld(job,nz)
            for b in 1:na
                @inbounds for e in 1:ne
                    y[e] = x.n[i,e,k,b]+x.p[i,e,k,b]
                end
                fill!(view(y,ne+1:count),0.)
                forward*y
                copyto!(view(spectrum,:,b),y)
            end
            for a in 1:na
                fill!(y,0.)
                for b in 1:na
                    @inbounds @simd for j in 1:count
                        y[j] += K[j,b,a]*spectrum[j,b]
                    end
                end
                backward*y
                @inbounds for row in 1:span
                    e = row-pad
                    w = 1<=e<=ne ? x.n[i,e,k,a]+x.p[i,e,k,a] : 0.
                    sigma[i,row,k,a] = complex(real(y[e>0 ? e : count+e]),-.5w)
                end
            end
        end
    end
    all(isfinite,sigma) || throw(ArgumentError("неконечная дисперсия фаз"))
    return sigma
end

"""
    linked_modular_phase_sigma(q,x)

Σᴿ в E₀ на осях (z,E с дополнением q.pad,k,фаза). Для Γ=n+p берётся
сумма интегралов Коши по всем интервалам, включая дисперсию на внешних
периодах. При положительной степени на крайних полушагах ширина постоянна.
За краями окна ширина нулевая для обеих схем.
"""
function linked_modular_phase_sigma(q,x)
    _modular_phase_input(q,x)
    return _modular_phase_sigma(q,x,_modular_phase_fft(q,x))
end
