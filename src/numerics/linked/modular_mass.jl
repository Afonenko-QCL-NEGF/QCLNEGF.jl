export linked_modular_mass

function _modular_mass_input(q,r,inside,outside)
    (;op,line) = q
    (;nz,ne,nk,step) = op
    all(n->n isa Int && 2<=n<=128,(inside,outside)) ||
        throw(ArgumentError("порядок квадратуры должен быть целым от 2 до 128"))
    iszero(line.shift) && iszero(line.voltage) && iszero(q.pad) &&
        line.margin==0 && line.N==line.M==line.d==ne && line.counts==[1] &&
        length(line.spaces)==1 && line.z==op.en && line.step==step && 0<step<Inf ||
        throw(ArgumentError("нужны нулевое поле и единое окно с неподвижными торцами"))
    space = only(line.spaces)
    space.offsets==(-line.h:line.h) && space.periods==2line.h+1 &&
        space.nz==nz && size(space.geometry.diagonal)==(nz,nk) &&
        ((line.backend===:band && hasproperty(space,:metric)) ||
         (line.backend===:direct && hasproperty(space,:W))) ||
        throw(ArgumentError("изменились рама, кольца или торцы цепи"))
    r isa NamedTuple && hasproperty(r,:used) && hasproperty(r,:data) &&
        hasproperty(r.data,:G) && hasproperty(r,:metrics) && hasproperty(r.metrics,:kms) ||
        throw(ArgumentError("нужен результат linked_modular_step в нулевом поле"))
    _modular_validate_state(q,r.used)
    r.data.G isa AbstractArray{ComplexF64,4} && size(r.data.G)==(nz,nz,ne,nk) ||
        throw(DimensionMismatch("ожидались резольвенты шага на осях (z,z,E,k)"))
    Base.require_one_based_indexing(r.data.G)
    lo = first(op.en)-step/2
    hi = lo+ne*step
    isfinite(lo) && isfinite(hi) && lo<first(op.en)<last(op.en)<hi &&
        maximum(abs,diff(op.en).-step)<=128eps(Float64)*max(maximum(abs,op.en),step) ||
        throw(ArgumentError("непредставимые границы или неравномерный шаг ячеек"))
    return (;space,lo,hi)
end

# Для каждого k продолжаем конечную цепь тем же континуумом на всех
# периодах. Норма связи в квадрате ограничена нормой ∫Γ dE/(2π).
# Сжатие H и связи на ортонормированную раму не увеличивает нормы.
function _modular_mass_radius(q,used,space,k,edge)
    (;nz,ne,step) = q.op
    H = _modular_open_hamiltonian(space,k,used.U,0.)
    weight = zeros(ComplexF64,nz,nz)
    for e in 1:ne, j in 1:nz, i in 1:j
        weight[i,j] += _modular_width(used.n,used.p,i,j,e,k)
    end
    radius = max(opnorm(H,Inf),edge)+sqrt(opnorm(Hermitian(weight),Inf)*step/(2π))
    isfinite(radius) || throw(ArgumentError("нечисловая граница спектра на кольце $k"))
    return radius
end

function _modular_mass_plan(q,r,inside,outside,bound)
    (;space,lo,hi) = _modular_mass_input(q,r,inside,outside)
    (;op,max_bytes) = q
    (;ne,nk,nz,step) = op
    slots = _matsubara_resolvent_workers(q.workers,nk)
    tile = 16
    # В storage уже учтены исходный шаг и резольвенты для рабочих потоков.
    # Дополнительно остаются четыре массы на k, проектор и по одной Γ,
    # блок коэффициентов Коши и блок Σ на каждое активное кольцо.
    z2 = big(nz)^2
    buffers = z2*(4big(nk)+1) + slots*(z2*(big(ne)+space.periods+tile+24)+big(ne)*tile)
    base = big(q.storage.required_bytes)+16buffers+256big(nk)
    base<=max_bytes || throw(ArgumentError("недостаточно памяти для спектральных масс"))
    for A in (r.used.n,r.used.p)
        _modular_occupation(op,A)
    end
    minimum(_field_positivity((r.used.n,r.used.p),slots))>=-1e-10 ||
        throw(ArgumentError("отрицательная инжекция причинной самоэнергии"))
    all(isfinite,r.data.G) || throw(ArgumentError("нечисловые резольвенты на центрах"))
    edge = max(abs(lo),abs(hi))
    radii = [_modular_mass_radius(q,r.used,space,k,edge) for k in 1:nk]
    limit = isnothing(bound) ? 2maximum(radii) : _matsubara_real_input(bound)
    limit>maximum(radii) && isfinite(limit/step) && isfinite(limit) ||
        throw(ArgumentError("внешние лучи должны лежать за оценкой носителя на каждом кольце"))
    # Панели вдоль мнимой оси в _area_mass_path растут в 4 или 3 раза.
    # Оценка с удвоением покрывает эти панели и последние бесконечные лучи.
    capacity = (20+2ceil(Int,log2(ne)))*inside + 4*(6+ceil(Int,log2(limit/step)))*outside
    required = base + 192capacity + 64max(inside,outside)^2
    required<=max_bytes || throw(ArgumentError("для контроля масс нужно $required байт при бюджете $max_bytes"))
    path = _area_mass_path(ne,lo,step,limit,inside,outside;cluster_edges=true)
    length(path.z)<=capacity && all(z->isfinite(z) && imag(z)>0,path.z) &&
        all(isfinite,path.weights) && all(isfinite,path.x) ||
        throw(ArgumentError("непредставимые узлы или веса спектрального контура"))
    return (;space,lo,hi,path,tile,slots,radii,bound=limit,required_bytes=Int(required))
end

# При x=(z−lo)/step вклад ячейки j равен
# Γⱼ [log(x−j+1)−log(x−j)]/(2π). _field_band_sigma учитывает
# верхнее граничное значение и сохраняет дисперсию на обоих хвостах.
function _modular_mass_model(op,used,k)
    (;nz,ne) = op
    W = Array{ComplexF64}(undef,nz,nz,ne)
    for e in 1:ne, j in 1:nz, i in 1:j
        w = _modular_width(used.n,used.p,i,j,e,k)
        W[i,j,e],W[j,i,e] = w,conj(w)
    end
    return (;n=ne,r=nz,W=reshape(W,nz*nz,ne))
end

@views function _modular_mass_ring!(out,plan,q,r,k,solve)
    (;space,path,tile) = plan
    (;nz,ne,step) = q.op
    model = _modular_mass_model(q.op,r.used,k)
    S = Array{ComplexF64}(undef,nz,nz,space.periods)
    node = out.node[:,:,k]
    for e in 1:ne
        G = r.data.G[:,:,e,k]
        node .+= (im*step/(2π)).*(G.-G')
    end
    # Сопоставляем прямую формулу Коши с уже выполненным шагом в
    # начале, середине и конце окна. Этими пробами не меняем node.
    spots = unique([1,cld(ne,2),ne])
    test = _field_band_sigma(model,spots .- .5)
    mismatch = 0.
    for (i,e) in enumerate(spots)
        S .= test[:,:,i]
        G = solve(space,k,q.op.en[e],r.used.U,0.,S).G
        measured = r.data.G[:,:,e,k]
        mismatch = max(mismatch,norm(G-measured)/max(norm(G),norm(measured),floatmin(Float64)))
    end
    masses = (out.inner[:,:,k],out.left[:,:,k],out.right[:,:,k])
    dyson = 0.
    for rows in Iterators.partition(eachindex(path.z),tile)
        sigma = _field_band_sigma(model,path.x[rows];tile)
        for (i,j) in enumerate(rows)
            S .= sigma[:,:,i]
            value = solve(space,k,path.z[j],r.used.U,0.,S)
            dyson = max(dyson,value.residual)
            G,w = value.G,path.weights[j]
            # Складываем только спектральную часть. Вещественные члены
            # порядка 1/z на каждом бесконечном луче отдельно не интегрируем.
            target = masses[path.group[j]]
            target .+= im .* (w .* G .- conj(w) .* G')
        end
    end
    return (;dyson,mismatch)
end

@views function _modular_mass_row(out,projector,k,radius,dyson,mismatch)
    node,inner,left,right = (A[:,:,k] for A in out)
    scale = norm(projector)
    defect(A) = norm(A)/scale
    window = defect(node-projector)
    node_inner = defect(node-inner)
    spectral = defect(node+left+right-projector)
    closure = defect(inner+left+right-projector)
    minimum_psd = minimum(A->eigmin(Hermitian(A)),(node,inner,left,right))
    row = (;k,radius,window,node_inner,spectral,closure,minimum_psd,dyson,mismatch,
        node_trace=real(tr(node)),inner_trace=real(tr(inner)),
        left_trace=real(tr(left)),right_trace=real(tr(right)))
    all(isfinite,row) || error("нечисловой контроль спектральной массы на кольце $k")
    return row
end

"""
    linked_modular_mass(q,r; inside=6, outside=6, bound=nothing)

Для результата `r` одного [`linked_modular_step`](@ref) при нулевом поле
сравнить квадратуру по центрам с независимым контурным интегралом.
Все массы безразмерны, с мерой dE/(2π) и без суммы по кольцам и спину.
Поля `node,inner,left,right` имеют оси (z,z,k). В `node` используется
измеренное Gᴿ. Остальные три матрицы интегрируются отдельно для ширины
`r.used.n+r.used.p`, постоянной внутри ячейки и нулевой вне окна.
Сохраняются исходный потенциал, проекция, дисперсия и оба торца.

`inside` и `outside` задают порядки квадратур на панелях внутренней
дуги и двух пар внешних лучей. Энергии в E₀. По умолчанию `bound` равен
удвоенной верхней оценке радиуса спектра всей цепи с континуумом.
Более близкая граница допустима строго за всеми оценками `by_ring[k].radius`.

В `by_ring` и сводке `metrics` нормы Фробениуса делятся на норму
центрального блока Π полного проектора удержанного пространства.
`window` измеряет node−Π, `node_inner` измеряет node−inner, `spectral`
измеряет node+left+right−Π, а `closure` измеряет inner+left+right−Π.
`mismatch` сравнивает Gᴿ с прямой формулой Коши на трёх центрах,
`dyson` берётся на контуре. Положительность проверяется по минимальному
собственному значению четырёх масс. Диагностика одного порядка не даёт
оценки сходимости квадратуры. Для неё повторите контроль с уточнением.
"""
function linked_modular_mass(q,r;inside=6,outside=6,bound=nothing)
    plan = _modular_mass_plan(q,r,inside,outside,bound)
    (;space,slots,path) = plan
    (;nz,nk) = q.op
    projector = linked_modular_projector(space)
    0<norm(projector)<Inf || throw(ArgumentError("вырожденная опора спектральной массы"))
    matrix() = zeros(ComplexF64,nz,nz,nk)
    out = (;node=matrix(),inner=matrix(),left=matrix(),right=matrix())
    solve = q.line.backend===:band ? linked_modular_band_resolvent : linked_modular_resolvent
    dyson,mismatch = zeros(nk),zeros(nk)
    N._production_worker_ranges!(nk,slots;nested=true) do _,lo,hi
        for k in lo:hi
            info = _modular_mass_ring!(out,plan,q,r,k,solve)
            dyson[k],mismatch[k] = info.dyson,info.mismatch
        end
    end
    by_ring = [_modular_mass_row(out,projector,k,plan.radii[k],dyson[k],mismatch[k]) for k in 1:nk]
    metrics = (;inside,outside,plan.bound,plan.lo,plan.hi,plan.required_bytes,slots,
        points=length(path.z),radius=maximum(plan.radii),window=maximum(x->x.window,by_ring),
        node_inner=maximum(x->x.node_inner,by_ring),spectral=maximum(x->x.spectral,by_ring),
        closure=maximum(x->x.closure,by_ring),minimum_psd=minimum(x->x.minimum_psd,by_ring),
        dyson=maximum(dyson),mismatch=maximum(mismatch))
    return (;projector,out...,by_ring,metrics)
end
