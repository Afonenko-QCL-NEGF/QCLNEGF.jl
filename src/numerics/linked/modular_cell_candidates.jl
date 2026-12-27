export linked_modular_cell_candidates_plan

const _ModularCellCandidate = NamedTuple{(:phase,:spread,:score,:e,:k,:kind),
    Tuple{Float64,Float64,Float64,Int,Int,Symbol}}

"""
    linked_modular_cell_candidates_plan(nz,ne,nk;cell_candidate_limit=4096)

Лимит списка опасных фаз и дополнительная рабочая память в байтах.
Две полные дуги уже хранятся у вызывающего кода. Последовательно
разбираем одну пару (ячейка, кольцо), включая эрмитову задачу размера
2nz. В списке до трёх отметок на направление и двух краевых на пару.
Положительный `cell_candidate_limit` ограничивает число сохранённых
отметок сверху. Реальная ёмкость `C = min(cell_candidate_limit,(3nz+2)*ne*nk)`.
В бюджет входят двойной буфер списка, сортировка и сводка. Для N отметок
отсечка требует O(N log(C+1)) сравнений и O(C) дополнительного хранения.
"""
function linked_modular_cell_candidates_plan(nz::Integer,ne::Integer,nk::Integer;
        cell_candidate_limit::Int=4096)
    all(a->!(a isa Bool) && a>0,(nz,ne,nk)) ||
        throw(ArgumentError("неверные размеры отбора фаз ячеек"))
    cell_candidate_limit>0 || throw(ArgumentError("нужен положительный предел числа отметок"))
    z = big(nz)
    count = (3z+2)*ne*nk
    capacity = min(big(cell_candidate_limit),count)
    extra = 2^20 + 16*(64z^2+512z) + 1024capacity
    max(count,extra,16z^2*ne*nk)<=typemax(Int) ||
        throw(ArgumentError("переполнение бюджета отбора фаз ячеек"))
    return (;capacity=Int(capacity),extra_bytes=Int(extra))
end

_modular_candidate_key(c) = (-c.score,c.phase,c.spread,c.e,c.k,c.kind)

# В кратком журнале видна только вершина списка. Для пилота есть
# возможность дополнительно сверить длину и порядок всех сохранённых меток.
function _modular_candidate_record(summary,capacity,candidates=nothing;op=nothing)
    capacity isa Int && capacity>0 && summary isa NamedTuple &&
        all(k->get(summary,k,nothing) isa Int,(:count,:retained,:dropped,:status)) &&
        0<=summary.retained==min(summary.count,capacity) &&
        summary.dropped==summary.count-summary.retained &&
        0<=summary.status<32 && iszero(summary.status & 8)==iszero(summary.dropped) &&
        get(summary,:top,nothing) isa AbstractVector &&
        length(summary.top)==min(8,summary.retained) ||
        throw(ArgumentError("число сохранённых и отброшенных отметок не совпало с планом"))
    if !isnothing(op)
        cells = big(op.ne)*op.nk
        get(summary,:cells,nothing)==cells && max(summary.count,capacity)<=(3big(op.nz)+2)*cells ||
            throw(ArgumentError("число отметок несовместимо с осями"))
    end
    points = isnothing(candidates) ? summary.top : candidates
    points isa AbstractVector && firstindex(points)==1 &&
        all(c->c isa _ModularCellCandidate && -.5<c.phase<.5 && 0<c.spread<=.5 &&
            0<c.score<Inf && c.e>=1 && c.k>=1 && c.kind in (:line,:split,:edge) &&
            (isnothing(op) || (c.e<=op.ne && c.k<=op.nk)),points) &&
        issorted(points;by=_modular_candidate_key) ||
        throw(ArgumentError("неверные отметки или порядок отбора"))
    get(summary,:score_max,nothing)==(isempty(points) ? 0. : first(points).score) ||
        throw(ArgumentError("не совпала максимальная оценка отбора"))
    isnothing(candidates) || (length(points)==summary.retained &&
        summary.top==view(points,1:length(summary.top))) ||
        throw(ArgumentError("список пилота расходится со сводкой отбора"))
    return nothing
end

# В фазе φ=t/2 оба конца открыты. В частности, масса ровно на грани
# не должна порождать запрос G на соседнем торце или в самом полюсе.
function _modular_candidate_add!(out,t,spread,score,e,k,kind)
    iszero(score) && return
    isfinite(t) && 0<spread<=.5 && 0<score<Inf ||
        throw(ArgumentError("неверная оценка опасной фазы"))
    phase = clamp(t/2,-prevfloat(.5),prevfloat(.5))
    push!(out,(;phase=iszero(phase) ? 0. : phase,spread,score,e,k,kind))
    return nothing
end

# Остаток M₂−μ² не определяет Γ. При разрешимом разбросе строим
# дополнительную пару с той же дисперсией v. Сначала пробуем μ±√v,
# затем закрепляем ближайший край. В обоих случаях l*r=v и
# веса r/(l+r), l/(l+r) сохраняют среднее μ. Доля оценки центра
# и сумма оценок пары равны, чтобы не удваивать вес направления.
function _modular_candidate_direction!(out,e,k,mass,mean,second,err)
    μ = clamp(mean,-1.,1.)
    v = clamp(second-μ^2,0.,1-μ^2)
    # Отклонение от равномерного фона в первых двух полиномах
    # Лежандра. При μ=0, M₂/M₀=1/3 выделенной фазы из этих данных нет.
    contrast = max(abs(μ),abs(3*(μ^2+v)-1)/2)
    contrast<=128eps(Float64) && return true
    split = v>err
    score = mass*contrast/(split ? 2 : 1)
    spread = .5sqrt(max(v,err))
    _modular_candidate_add!(out,μ,spread,score,e,k,:line)
    if split
        l = r = sqrt(v)
        if l>1+μ
            l = 1+μ
            r = v/l
        elseif r>1-μ
            r = 1-μ
            l = v/r
        end
        width = .5sqrt(err)
        _modular_candidate_add!(out,μ-l,width,score*(r/(l+r)),e,k,:split)
        _modular_candidate_add!(out,μ+r,width,score*(l/(l+r)),e,k,:split)
    end
    return split || abs(mean-μ)>err || abs(second-μ^2-v)>err || err>=1
end

# M₀=QΛQ†, W=QΛ^(-1/2). Собственные значения W†M₁W лежат в
# [−1,1]. Различные линии с линейно независимыми пространственными
# профилями разделяются и при неортогональных профилях. Для простого
# собственного вектора r, u=Wr и u†M₀u=1. Вес равен ‖M₀u‖², второй
# момент u†M₂u. В почти вырожденном подпространстве R агрегируем
# следом с весом T=R†ΛR, без выбора направления внутри кластера.
function _modular_candidate_modes!(out,e,k,M,scale,diff)
    m0,m1,m2 = M
    n = size(m0,1)
    tol = 128n*eps(Float64)*max(scale,norm(m0),norm(m1),norm(m2))
    invalid = (;invalid=true,ambiguous=false,excluded=0.)
    all(a->norm(a-a')<=tol,M) || return invalid
    # Неравенства для положительной меры на [−1,1] проверяем на
    # полной опоре, до отсечки. Диагоналей недостаточно.
    eigmin(Hermitian(m0-m2))>=-tol &&
        eigmin(Hermitian([m0 m1; m1 m2]))>=-tol || return invalid
    λ,Q = eigen(Hermitian(m0))
    first = searchsortedlast(λ,tol)+1
    excluded = sum(x->max(x,0.),view(λ,1:first-1);init=0.)
    first>n && return (;invalid=false,ambiguous=false,excluded)
    weights = @view λ[first:n]
    W = view(Q,:,first:n) ./ transpose(sqrt.(weights))
    t,Z = eigen(Hermitian(W'*m1*W))
    C = Hermitian(W'*m2*W)
    ambiguous = false
    i = 1
    while i<=length(t)
        j = i
        while j<length(t) && t[j+1]-t[i]<=128eps(Float64)
            j += 1
        end
        R = view(Z,:,i:j)
        T = R'*(weights.*R)
        mass = real(tr(T))
        mean = real(dot(diag(T),view(t,i:j)))/mass
        second = real(dot(T,R'*(C*R)))/mass
        # Усиление ошибки в данном направлении. Оцениваем вариацию
        # ∫(t−μ)²dM при тех же векторах через (1+|μ|)²≤4.
        amp = real(dot(T,R'*(R./weights)))/mass
        err = clamp(4*(tol+diff)*amp,128eps(Float64),1.)
        ambiguous |= _modular_candidate_direction!(out,e,k,mass/scale,mean,second,err)
        i = j+1
    end
    return (;invalid=false,ambiguous,excluded)
end

function _modular_candidate_cell!(out,e,k,high,low,scale,step)
    empty!(out)
    H = map(a->view(a,:,:,e,k),(high.mass,high.m1,high.m2))
    L = map(a->view(a,:,:,e,k),(low.mass,low.m1,low.m2))
    diff = maximum(i->norm(H[i]-L[i]),1:3)
    isfinite(diff/scale) || throw(ArgumentError("нечисловая разность моментов дуг"))
    modes = try
        _modular_candidate_modes!(out,e,k,H,scale,diff)
    catch ex
        ex isa LinearAlgebra.LAPACKException && ex.info>0 || rethrow()
        empty!(out)
        (;invalid=true,ambiguous=false,excluded=0.)
    end
    # Две зеркальные точки в edge уже сложены. Даже при совпадении
    # обеих дуг у линии на грани неизвестна сторона. Отмечаем обе
    # независимо от допустимости моментов. Если ни одна ячейка кольца
    # не помечена, сумма индикаторов кольца не превосходит 10⁻³.
    risk = 2high.edge[e,k]/scale
    edge = risk>1.e-3/size(high.edge,1)
    if edge
        h = clamp(high.edge_height/step,eps(.5),.5)
        for t in (2h-1,1-2h)
            _modular_candidate_add!(out,t,h,risk/2,e,k,:edge)
        end
    end
    return (;modes...,edge,difference=diff/scale)
end

function _modular_candidate_limit!(out,capacity)
    sort!(out;by=_modular_candidate_key,alg=Base.Sort.MergeSort)
    length(out)>capacity && resize!(out,capacity)
    return out
end

"""
    _modular_cell_candidates(q,control;cell_candidate_limit=4096)

Отбор для общей сетки фаз φ=(E−Eᵢ)/ΔE по полным матричным моментам
двух дуг текущего входа. На следующем входе отбор выполняется заново.
Для внутренней отметки score равен спектральному весу в единицах
‖Π‖, умноженному на контраст с постоянной плотностью. Краевые
отметки делят поровну индикатор 2 edge/‖Π‖. Положительный spread
оценивает разброс или неопределённость положения в единицах фазы.
У одиночной линии с Γ=0 и при очень малой Γ моменты могут совпадать
в пределах ошибок дуг. Даже точное совпадение не доказывает разрешение
линии на вещественной оси или полноту списка.

В summary поля count, score_sum, score_max учитывают все отметки до
отсечки, top содержит до восьми первых сохранённых. excluded_mass суммирует малые
положительные собственные значения M₀ без деления на ‖Π‖. Биты status
обозначают недопустимые старшие дуги (1), неоднозначные направления
(2), краевой риск (4), превышение ёмкости (8) и расхождение дуг по
любой матрице больше 10⁻⁵‖Π‖ (16). invalid, ambiguous, edge считают
пары (ячейка, кольцо). Независимые проверки интеграла остаются нужны.
"""
function _modular_cell_candidates(q,control;cell_candidate_limit::Int=4096)
    (;nz,ne,nk,step) = q.op
    (;low,high,guard) = control
    scale = guard.scale
    (;capacity,extra_bytes) = linked_modular_cell_candidates_plan(nz,ne,nk;cell_candidate_limit)
    if hasproperty(q,:max_bytes)
        used = hasproperty(q,:storage) ? q.storage.required_bytes : 0
        big(used)+extra_bytes<=q.max_bytes ||
            throw(ArgumentError("недостаточно памяти для отбора $capacity отметок"))
    end
    0<scale<Inf && 0<step<Inf ||
        throw(ArgumentError("нужны положительные норма проектора и шаг ячейки"))
    shape = (nz,nz,ne,nk)
    for arc in (low,high)
        Base.require_one_based_indexing(arc.mass)
        size(arc.mass)==shape || throw(DimensionMismatch("неверные оси массы ячеек"))
        _modular_cell_moment_contour(arc,shape,ne,nk)
        all(a->all(isfinite,a),(arc.mass,arc.m1,arc.m2)) ||
            throw(ArgumentError("нечисловые матричные моменты"))
    end
    candidates = sizehint!(_ModularCellCandidate[],2capacity)
    cell = sizehint!(_ModularCellCandidate[],3nz+2)
    count = edge = ambiguous = invalid = 0
    excluded_mass = arc_difference = score_sum = score_max = 0.
    for k in 1:nk, e in 1:ne
        r = _modular_candidate_cell!(cell,e,k,high,low,scale,step)
        edge += r.edge
        ambiguous += r.ambiguous
        invalid += r.invalid
        excluded_mass += r.excluded
        arc_difference = max(arc_difference,r.difference)
        for c in cell
            count += 1
            score_sum += c.score
            score_max = max(score_max,c.score)
            push!(candidates,c)
            length(candidates)==2capacity && _modular_candidate_limit!(candidates,capacity)
        end
    end
    isfinite(score_sum) && isfinite(excluded_mass) ||
        throw(ArgumentError("переполнение сумм отбора опасных фаз"))
    _modular_candidate_limit!(candidates,capacity)
    retained = length(candidates)
    dropped = count-retained
    status = (invalid>0) + 2*(ambiguous>0) + 4*(edge>0) + 8*(dropped>0) + 16*(arc_difference>1.e-5)
    summary = (;status,cells=ne*nk,count,retained,dropped,edge,ambiguous,invalid,
        excluded_mass,arc_difference,score_sum,score_max,top=first(candidates,8))
    return (;candidates,summary)
end
