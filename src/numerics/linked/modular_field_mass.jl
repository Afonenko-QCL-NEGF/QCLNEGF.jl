export linked_modular_field_mass

# Для r=1:rem(N,d) класс длиннее на один период. На каждом из
# получившихся интервалов origin(r+1)=origin(r)+1. Список наблюдаемых
# периодов, проекция, H и обе физические стенки в интервале постоянны.
function _modular_field_strips(line)
    (;N,d,shift,counts,spaces) = line
    split = rem(N,d)
    lanes = iszero(split) ? (1:d,) : (1:split,split+1:d)
    strips = map(lanes) do r
        (;centres,origin) = _modular_class(N,shift,first(r))
        lastlane = _modular_class(N,shift,last(r))
        lastlane.centres==centres && lastlane.origin==origin+length(r)-1 ||
            throw(ArgumentError("торцы изменяются внутри полосы остатков"))
        index = length(centres)-first(counts)+1
        space = spaces[index]
        space.periods==length(centres)+2line.h && space.offsets==(first(centres)-line.h:last(centres)+line.h) ||
            throw(ArgumentError("периоды полосы не совпадают с общими торцами"))
        return (;lanes=r,origin,centres,space)
    end
    sum(a->length(a.lanes)*length(a.centres),strips)==N ||
        error("полосы не покрывают энергетическое окно")
    return strips
end

function _modular_field_mass_input(q,r,inside,outside,reference,bound,continuation)
    (;op,line) = q
    (;nz,ne,nk,step) = op
    all(n->n isa Int && 2<=n<=128,(inside,outside)) && reference isa Bool &&
        (reference || isnothing(bound)) && continuation in (:auto,:direct,:fft) ||
        throw(ArgumentError("неверная квадратура, граница опоры или способ продолжения"))
    line.backend in (:band,:direct) && 0<abs(line.shift)==line.d<ne &&
        q.dispersion===:causal && q.pad==line.h*line.d && line.h>=1 &&
        line.margin==0 && line.N==line.M==ne && line.nz==nz && line.nk==nk &&
        line.z==op.en && line.step==step && 0<step<Inf &&
        line.voltage==step*line.shift && isfinite(line.voltage) &&
        line.counts==unique([fld(ne,line.d),cld(ne,line.d)]) &&
        length(line.counts)==length(line.spaces) ||
        throw(ArgumentError("нужны ненулевое поле и полная дисперсия до общих торцов без внешних центров"))
    r isa NamedTuple && hasproperty(r,:used) && hasproperty(r,:data) && hasproperty(r.data,:G) &&
        hasproperty(r,:metrics) && !hasproperty(r.metrics,:kms) ||
        throw(ArgumentError("нужен результат полевого linked_modular_step"))
    _modular_validate_state(q,r.used)
    r.data.G isa AbstractArray{ComplexF64,4} && size(r.data.G)==(nz,nz,ne,nk) ||
        throw(DimensionMismatch("ожидались резольвенты шага на осях (z,z,E,k)"))
    Base.require_one_based_indexing(r.data.G)
    lo,hi = first(op.en)-step/2,first(op.en)-step/2+ne*step
    isfinite(lo) && isfinite(hi) && lo<first(op.en)<last(op.en)<hi &&
        maximum(abs,diff(op.en).-step)<=128eps(Float64)*max(maximum(abs,op.en),step) ||
        throw(ArgumentError("непредставимые границы или неравномерный шаг ячеек"))
    for s in line.spaces
        s.nz==nz && size(s.geometry.diagonal)==(nz,nk) &&
            (line.backend===:band ? hasproperty(s,:metric) : hasproperty(s,:W)) ||
            throw(ArgumentError("изменились рама или кольца полевого оператора"))
    end
    return (;lo,hi,strips=_modular_field_strips(line))
end

# Для отдельного контроля берём именно 2h+1 периодов. Положение
# наблюдаемой ячейки m=0 и оба торца постоянны на всей вещественной оси.
# На укороченной цепи заново строим метрику R†R либо ортонормальную W.
function _modular_field_fixed(line)
    s = first(line.spaces)
    (;nz,geometry) = s
    periods = 2line.h+1
    s.periods==periods && return s
    (;modes,phases,nested,tails,max_bytes) = s.plan
    planner = line.backend===:band ? linked_modular_band_plan : linked_modular_space_plan
    plan = planner(geometry;periods,modes,phases,nested,tails,max_bytes)
    plan.fits || throw(ArgumentError("фиксированная опорная цепь не помещается в бюджет"))
    base = (;nz,periods,geometry,plan,offsets=-line.h:line.h)
    if line.backend===:band
        fixed = (;base...,s.kernel)
        metric,_ = _modular_band_metric(fixed)
        return (;fixed...,metric)
    end
    W = iszero(modes) ? Matrix{ComplexF64}(I,plan.rank,plan.rank) :
        first(_modular_wannier(geometry,plan))
    norm(W'*W-I,Inf)<=128eps(Float64)*size(W,1) ||
        error("потеря ортонормированности на фиксированной опоре")
    return (;base...,W)
end

function _modular_field_radius(q,used,s,k,lo,hi)
    (;nz,ne,step) = q.op
    H = _modular_open_hamiltonian(s,k,used.U,q.line.voltage)
    # Носитель континуума периода m сдвинут на −mV относительно [lo,hi].
    extent = max(abs(lo),abs(hi))+q.line.h*abs(q.line.voltage)
    weight = zeros(ComplexF64,nz,nz)
    for e in 1:ne, j in 1:nz, i in 1:j
        weight[i,j] += _modular_width(used.n,used.p,i,j,e,k)
    end
    radius = max(opnorm(H,Inf),extent)+sqrt(opnorm(Hermitian(weight),Inf)*step/(2π))
    isfinite(radius) || throw(ArgumentError("нечисловая граница опорной цепи"))
    return radius
end

# Для длинного класса значения на периодах составляют разреженную
# выборку линейной свёртки. Длина дополнения разделяет оба крайних лага.
function _modular_field_convolution(ne,periods,d,continuation)
    span = Base.checked_add(1,Base.checked_mul(periods-1,d))
    count = nextprod((2,3,5),Base.checked_add(ne-1,span))
    fft = continuation===:fft ||
        (continuation===:auto && big(ne)*periods>8big(count)*ceil(Int,log2(count)))
    return (;span,count=fft ? count : 0)
end

function _modular_field_fft(plan)
    iszero(plan.count) && return nothing
    A = zeros(ComplexF64,plan.count)
    opts = (;flags=N.FFTW.ESTIMATE | N.FFTW.UNALIGNED,num_threads=1)
    return (;forward=N.FFTW.plan_fft!(A;opts...),backward=N.FFTW.plan_bfft!(A;opts...))
end

# Пропускаем только тождественно нулевые строки Γ во всём окне. При
# комплексных внедиагональных инжекциях обе ориентации независимы.
function _modular_field_width(op,used,k)
    model = _modular_mass_model(op,used,k)
    ids = findall(i->!iszero(view(model.W,i,:)),axes(model.W,1))
    return (;ids,W=model.W[ids,:],op.nz,op.ne)
end

function _modular_field_workspace(width,offsets,shift,layout,fft)
    (;W,ids,nz,ne) = width
    P = length(offsets)
    delta = collect(offsets).*shift
    tile = min(P,32)
    result = zeros(ComplexF64,nz*nz,P)
    sigma = reshape(result,nz,nz,P)
    base = (;W,ids,nz,ne,delta,result,sigma,fft)
    if isnothing(fft)
        return (;base...,tile,coeff=Matrix{ComplexF64}(undef,ne,tile),
            localmap=Matrix{ComplexF64}(undef,length(ids),tile))
    end
    kernel = zeros(ComplexF64,layout.count)
    work = similar(kernel)
    spectra = Matrix{ComplexF64}(undef,layout.count,length(ids))
    for j in eachindex(ids)
        copyto!(view(work,1:ne),view(W,j,:))
        fill!(view(work,ne+1:layout.count),0.)
        fft.forward*work
        copyto!(view(spectra,:,j),work)
    end
    return (;base...,layout.span,kernel,work,spectra)
end

# Для x=(z−lo)/step коэффициент j равен
# [log(x+m·shift−j+1)−log(x+m·shift−j)]/(2π). Прямой путь и FFT
# применяют одну и ту же формулу сверху, в том числе за краями.
function _modular_field_sigma!(ws,x)
    (;ids,delta,result,sigma,fft,ne) = ws
    isempty(ids) && return sigma
    if isnothing(fft)
        for cols in Iterators.partition(eachindex(delta),ws.tile)
            rows = 1:length(cols)
            coeff = _field_band_kernel!(view(ws.coeff,:,rows),x .+ view(delta,cols))
            piece = view(ws.localmap,:,rows)
            mul!(piece,ws.W,coeff)
            view(result,ids,cols) .= piece
        end
    else
        (;span,kernel,work,spectra) = ws
        n = length(kernel)
        base = minimum(delta)
        # Для выхода t=0…span−1 и входа j=1…ne лаг равен t−j+1.
        t0 = x+base
        _field_band_kernel!(reshape(view(kernel,1:span),1,:),t0 .+ (0:span-1))
        fill!(view(kernel,span+1:n-ne+1),0.)
        _field_band_kernel!(reshape(view(kernel,n-ne+2:n),1,:),t0 .+ (1-ne:-1))
        fft.forward*kernel
        kernel ./= n
        @inbounds for j in eachindex(ids)
            work .= kernel .* view(spectra,:,j)
            fft.backward*work
            for i in eachindex(delta)
                result[ids[j],i] = work[1+delta[i]-base]
            end
        end
    end
    return sigma
end

function _modular_field_sigma_error(ws,x)
    isempty(ws.ids) && return 0.
    m = length(ws.delta)
    cols = unique([1,cld(m,2),m])
    C = Matrix{ComplexF64}(undef,ws.ne,length(cols))
    exact = ws.W*_field_band_kernel!(C,x .+ ws.delta[cols])
    observed = view(ws.result,ws.ids,cols)
    return norm(exact-observed)/max(norm(exact),norm(observed),floatmin(Float64))
end

function _modular_field_mass_plan(q,r,inside,outside,reference,bound,continuation,near=false)
    near isa Bool || throw(ArgumentError("near должен быть логическим значением"))
    (;lo,hi,strips) = _modular_field_mass_input(q,r,inside,outside,reference,bound,continuation)
    (;op,line,max_bytes) = q
    (;ne,nk,nz,step) = op
    slots = min(line.slots,_matsubara_resolvent_workers(q.workers,nk))
    P = maximum(s->s.periods,line.spaces)
    layout(s) = _modular_field_convolution(ne,s.periods,line.d,continuation)
    longest = maximum(s->layout(s).count,line.spaces)
    if reference
        longest = max(longest,_modular_field_convolution(ne,2line.h+1,line.d,continuation).count)
    end
    # Основная линия уже учитывает одновременные обращения на всех
    # слотах. Добавляем Γ, элементы FFT или прямую панель, текущие Σ,
    # интегралы для отдельных m и выходные матрицы по всем кольцам.
    z2 = big(nz)^2
    working = z2*(2big(ne)+4big(P)+64) + (z2+4)*longest + 40big(ne)
    base = big(q.storage.required_bytes)+16*(slots*working+z2*(6big(nk)+8))+512big(P+nk)
    extension = if near
        base += linked_modular_field_near_plan(nz,nk,line.h,q.workers).extra_bytes
        _modular_field_near_layout(line,strips,lo,hi)
    end
    base<=max_bytes || throw(ArgumentError("не хватает памяти для полевой массы"))
    for X in (r.used.n,r.used.p)
        _modular_occupation(op,X)
    end
    minimum(_field_positivity((r.used.n,r.used.p),slots))>=-1e-10 ||
        throw(ArgumentError("отрицательная инжекция причинной самоэнергии"))
    all(isfinite,r.data.G) || throw(ArgumentError("нечисловая резольвента на центрах"))
    support = max(abs(lo),abs(hi))+step
    isfinite(support/step) || throw(ArgumentError("непредставимые границы окна"))
    fixed = nothing
    radii = Float64[]
    limit = support
    if reference
        fixed = _modular_field_fixed(line)
        base += fixed.plan.required_bytes
        radii = [_modular_field_radius(q,r.used,fixed,k,lo,hi) for k in 1:nk]
        limit = isnothing(bound) ? 2maximum(radii) : _matsubara_real_input(bound)
        isfinite(limit) && isfinite(limit/step) && limit>maximum(radii) ||
            throw(ArgumentError("опорные внешние лучи пересекают оценку носителя в поле"))
    end
    cap = (20+2ceil(Int,log2(ne)))*inside + 4*(6+ceil(Int,log2(limit/step)))*outside
    required = base + 192big(cap)*(length(strips)+1)+64big(max(inside,outside))^2
    required<=max_bytes || throw(ArgumentError("для полевой массы нужно $required байт при бюджете $max_bytes"))
    function path(length,first,far)
        arc = _area_mass_path(length,first,step,limit,inside,far;cluster_edges=true)
        all(z->isfinite(z) && imag(z)>0,arc.z) && all(isfinite,arc.weights) && all(isfinite,arc.x) ||
            throw(ArgumentError("непредставимые точки полевого контура"))
        return arc
    end
    bands = map(strips) do s
        start = s.origin-1
        arc = path(length(s.lanes),lo+start*step,2)
        # Внешние лучи этой полосы не используются. Куски разных
        # операторов за окном не обладают общим правилом замыкания.
        rows = findall(==(1),arc.group)
        rule = layout(s.space)
        (;s...,x=arc.x[rows].+start,z=arc.z[rows],weights=arc.weights[rows],
            layout=rule,fft=_modular_field_fft(rule))
    end
    fixedrule = if reference
        rule = layout(fixed)
        (;space=fixed,radii,bound=limit,arc=path(ne,lo,outside),layout=rule,fft=_modular_field_fft(rule))
    end
    plan = (;lo,hi,bands,fixed=fixedrule,slots,required_bytes=Int(required))
    return near ? (;plan...,near=extension) : plan
end

@inline function _modular_field_add!(target,G,w)
    target .+= im .* (w .* G .- conj(w) .* G')
    return nothing
end

function _modular_field_band!(inner,node,q,r,width,band,k,solve,near=nothing)
    (;line,op) = q
    (;space,origin,centres,lanes,layout,fft) = band
    ws = _modular_field_workspace(width,space.offsets,line.shift,layout,fft)
    selected = isnothing(near) ? centres : space.offsets
    pieces = zeros(ComplexF64,op.nz,op.nz,length(selected))
    mismatch = dyson = sigma_error = 0.
    # На вещественной оси переизмеряем каждое m на первой, средней
    # и последней позициях полосы. Стены те же, что у исходного шага.
    for i in unique([1,cld(length(lanes),2),length(lanes)])
        row = origin+i-1
        x = row-.5
        S = _modular_field_sigma!(ws,x)
        sigma_error = max(sigma_error,_modular_field_sigma_error(ws,x))
        vals = solve(space,k,line.z[row],r.used.U,line.voltage,S;centres)
        for (m,v) in zip(centres,vals)
            measured = view(r.data.G,:,:,row+m*line.shift,k)
            mismatch = max(mismatch,norm(v.G-measured)/max(norm(v.G),norm(measured),floatmin(Float64)))
        end
    end
    for i in eachindex(band.z)
        S = _modular_field_sigma!(ws,band.x[i])
        if i==1 || i==cld(length(band.z),2) || i==length(band.z)
            sigma_error = max(sigma_error,_modular_field_sigma_error(ws,band.x[i]))
        end
        vals = solve(space,k,band.z[i],r.used.U,line.voltage,S;centres=selected)
        for (j,v) in enumerate(vals)
            dyson = max(dyson,v.residual)
            _modular_field_add!(view(pieces,:,:,j),v.G,band.weights[i])
        end
    end
    piece_error = 0.
    temp = zeros(ComplexF64,op.nz,op.nz)
    for m in centres
        fill!(temp,0.)
        for t in 0:length(lanes)-1
            index = origin+m*line.shift+t
            _modular_field_add!(temp,view(r.data.G,:,:,index,k),op.step/(2π))
        end
        A = view(pieces,:,:,m-first(selected)+1)
        piece_error += norm(temp-A)
        node .+= temp
        inner .+= A
    end
    isnothing(near) || _modular_field_near_add!(near,pieces,band,k,line)
    return (;dyson,mismatch,sigma_error,piece_error)
end

function _modular_field_reference!(out,fixed,q,r,width,k,solve)
    (;line) = q
    (;space,arc,layout,fft) = fixed
    ws = _modular_field_workspace(width,space.offsets,line.shift,layout,fft)
    masses = (view(out.inner,:,:,k),view(out.left,:,:,k),view(out.right,:,:,k))
    dyson = 0.
    for i in eachindex(arc.z)
        S = _modular_field_sigma!(ws,arc.x[i])
        v = solve(space,k,arc.z[i],r.used.U,line.voltage,S)
        dyson = max(dyson,v.residual)
        _modular_field_add!(masses[arc.group[i]],v.G,arc.weights[i])
    end
    return dyson
end

function _modular_field_mass_ring!(out,plan,q,r,k,solve)
    width = _modular_field_width(q.op,r.used,k)
    inner,node = view(out.inner,:,:,k),view(out.node,:,:,k)
    dyson = mismatch = sigma_error = piece_error = 0.
    for band in plan.bands
        row = _modular_field_band!(inner,node,q,r,width,band,k,solve,get(out,:near,nothing))
        dyson = max(dyson,row.dyson)
        mismatch = max(mismatch,row.mismatch)
        sigma_error = max(sigma_error,row.sigma_error)
        piece_error += row.piece_error
    end
    fixed_dyson = isnothing(plan.fixed) ? 0. :
        _modular_field_reference!(out.reference,plan.fixed,q,r,width,k,solve)
    return (;dyson,mismatch,sigma_error,piece_error,fixed_dyson)
end

function _modular_field_mass_row(out,plan,k,info)
    (;projector,reference) = out
    node,inner = view(out.node,:,:,k),view(out.inner,:,:,k)
    scale = norm(projector)
    low(X) = eigmin(Hermitian(X))
    check = if isnothing(reference)
        (;enabled=false)
    else
        fixed = plan.fixed
        centre = view(reference.inner,:,:,k)
        left,right = view(reference.left,:,:,k),view(reference.right,:,:,k)
        P = reference.projector
        (;enabled=true,radius=fixed.radii[k],dyson=info.fixed_dyson,
            window=norm(centre-P)/norm(P),closure=norm(centre+left+right-P)/norm(P),
            inner_difference=norm(inner-centre)/scale,minimum_psd=minimum(low,(centre,left,right)),
            inner_trace=real(tr(centre)),left_trace=real(tr(left)),right_trace=real(tr(right)))
    end
    row = (;k,info.dyson,info.mismatch,info.sigma_error,piece_error=info.piece_error/scale,
        node_inner=norm(node-inner)/scale,window=norm(node-projector)/scale,
        minimum_psd=min(low(node),low(inner)),node_trace=real(tr(node)),inner_trace=real(tr(inner)))
    all(isfinite,row) && all(isfinite,check) || error("нечисловой контроль полевой массы на кольце $k")
    result = (;row...,reference=check)
    return hasproperty(out,:near) ? (;result...,near=_modular_field_near_row(out,k,inner,scale)) : result
end

function _modular_field_mass_metrics(out,plan,by_ring,inside,outside,variation)
    fixed = plan.fixed
    ref = if isnothing(fixed)
        (;enabled=false)
    else
        rows = [r.reference for r in by_ring]
        P = out.reference.projector
        (;enabled=true,periods=fixed.space.periods,fixed.bound,points=length(fixed.arc.z),
            method=isnothing(fixed.fft) ? "direct" : "fft",
            projector_trace=real(tr(P)),projector_gap=norm(P-out.projector)/norm(out.projector),
            radius=maximum(x->x.radius,rows),dyson=maximum(x->x.dyson,rows),
            window=maximum(x->x.window,rows),closure=maximum(x->x.closure,rows),
            inner_difference=maximum(x->x.inner_difference,rows),minimum_psd=minimum(x->x.minimum_psd,rows))
    end
    return (;domain="shared_inner",full_sum_rule=false,inside,outside,plan.lo,plan.hi,plan.slots,
        plan.required_bytes,points=sum(s->length(s.z),plan.bands),variation,
        projector_trace=real(tr(out.projector)),node_inner=maximum(x->x.node_inner,by_ring),
        piece_error=maximum(x->x.piece_error,by_ring),window=maximum(x->x.window,by_ring),
        dyson=maximum(x->x.dyson,by_ring),mismatch=maximum(x->x.mismatch,by_ring),
        sigma_error=maximum(x->x.sigma_error,by_ring),minimum_psd=minimum(x->x.minimum_psd,by_ring),
        reference=ref)
end

"""
    linked_modular_field_mass(q,r; inside=6, outside=6, reference=true,
                              bound=nothing, continuation=:auto, near=false)

Независимый контроль спектра внутри окна после [`linked_modular_step`](@ref)
при ненулевом целочисленном сдвиге и `dispersion=:causal`. Матрицы
`node` и `inner` имеют оси (z,z,k), меру dE/(2π) и не включают сумму по
спину и кольцам. Первая берётся по измеренным центрам. Вторая использует
верхнюю дугу по каждой полосе остатков с неизменными общими торцами.
На каждой точке одновременно используются все центры этой цепи.
Ширина `r.used.n+r.used.p` постоянна на физических ячейках и нулевая
снаружи. Дисперсия включена и за обоими краями. Для неё доступны
`:direct` и линейная свёртка `:fft`, по умолчанию выбор по размерам.

`node_inner` измеряет норму разности, `piece_error` складывает нормы
разностей отдельных участков до компенсации между ними. Нормировка
по Фробениусу относительно Π центрального периода первой длины класса
совпадает с `window` исходного шага. `variation` показывает различие
локальных проекторов, `mismatch` сопоставляет Gᴿ на трёх позициях
каждой полосы со всеми их представителями. `sigma_error` сверяет Σ
на выбранных периодах с прямой формулой Коши.

При `reference=true` дополнительно возвращаются `reference.inner,left,right`
для центрального периода отдельной цепи из 2h+1 периодов. Положение
торцов этой опоры фиксировано на всей оси. Для неё `reference.closure`
измеряет замыкание трёх интегралов относительно собственного проектора.
`reference.inner_difference` сравнивает два внутренних интеграла в единицах
нормы Π. Внешние хвосты опоры нельзя прибавлять к интегралу для подвижных
торцов. Именно поэтому `metrics.full_sum_rule=false`.

При `near=true` на той же дуге и тех же стенках дополнительно измеряются
все периоды за рабочими центрами. Матрицы `near.left` и `near.right` с
осями (z,z,k) относятся к энергиям от `lo-h*abs(V)` до `lo` и от `hi`
до `hi+h*abs(V)` при любом знаке сдвига. С каждой стороны добавляется
`h*abs(shift)` ячеек. `metrics.near.variation` учитывает только внешние
проекторы, а `extended_window` сравнивает сумму трёх конечных интегралов
с центральным Π. Дальние энергии выходят за физические торцы, поэтому
это сравнение также сохраняет `full_sum_rule=false`. При попадании полюса
на границу участка требуется отдельно проверить предел на этой границе.

Порядки панелей внутренней и внешней квадратур задают `inside,outside`.
`inside` применяется также к обеим ближним полосам, `outside` только к опоре.
`bound` задаёт удалённый край обоих внешних интервалов опоры в E₀.
По умолчанию используется удвоенная оценка носителя вместе со сдвигами
континуумов. Для проверки точности требуется отдельное уточнение порядков.
"""
function linked_modular_field_mass(q,r;inside=6,outside=6,reference=true,
        bound=nothing,continuation=:auto,near=false)
    plan = _modular_field_mass_plan(q,r,inside,outside,reference,bound,continuation,near)
    (;nz,nk) = q.op
    projector = linked_modular_projector(first(q.line.spaces))
    0<norm(projector)<Inf || throw(ArgumentError("нечисловая норма полевого проектора"))
    variation = outer_variation = 0.
    for band in plan.bands
        iszero(band.space.plan.modes) && continue
        selected = near ? band.space.offsets : band.centres
        for (m,P) in zip(selected,linked_modular_projector(band.space,selected))
            gap = norm(P-projector)/norm(projector)
            if m in band.centres
                variation = max(variation,gap)
            else
                outer_variation = max(outer_variation,gap)
            end
        end
    end
    matrix() = zeros(ComplexF64,nz,nz,nk)
    fixed = if reference
        P = linked_modular_projector(plan.fixed.space)
        0<norm(P)<Inf || throw(ArgumentError("вырожденная фиксированная опора"))
        (;projector=P,inner=matrix(),left=matrix(),right=matrix())
    end
    base = (;projector,node=matrix(),inner=matrix(),reference=fixed)
    out = near ? (;base...,near=(;left=matrix(),right=matrix())) : base
    solve = q.line.backend===:band ? linked_modular_band_resolvent : linked_modular_resolvent
    sample = (;dyson=0.,mismatch=0.,sigma_error=0.,piece_error=0.,fixed_dyson=0.)
    info = Vector{typeof(sample)}(undef,nk)
    N._production_worker_ranges!(nk,plan.slots;nested=true) do _,lo,hi
        for k in lo:hi
            info[k] = _modular_field_mass_ring!(out,plan,q,r,k,solve)
        end
    end
    by_ring = [_modular_field_mass_row(out,plan,k,info[k]) for k in 1:nk]
    inner_metrics = _modular_field_mass_metrics(out,plan,by_ring,inside,outside,variation)
    metrics = near ? (;inner_metrics...,
        near=_modular_field_near_metrics(plan.near,by_ring,outer_variation)) : inner_metrics
    bands = [(;first=first(s.lanes),last=last(s.lanes),s.origin,count=length(s.centres),
        first_centre=first(s.centres),last_centre=last(s.centres),s.space.periods,
        points=length(s.z),method=isnothing(s.fft) ? "direct" : "fft") for s in plan.bands]
    return (;out...,bands,by_ring,metrics)
end
