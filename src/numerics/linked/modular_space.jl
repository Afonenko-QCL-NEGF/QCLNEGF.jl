export linked_modular_space_plan, linked_modular_space, linked_modular_hamiltonian,
    linked_modular_velocity, linked_modular_project, linked_modular_resolvent

"""
    linked_modular_space_plan(chain; modes=0, periods=chain.periods, phases=nothing,
                              nested=5, tails=nothing, max_bytes=1<<30)

Оценить полезную память прямого обращения одной открытой цепи до сборки
матриц. `modes=0` оставляет все координаты. Положительное число выбирает
столько функций Ванье на период. По умолчанию берём `2periods+1` фаз и
сохраняем хвосты до `periods-1` в обе стороны. Оценка включает раму и
все выходные срезы одной пары (энергия, кольцо), без внешнего хранения
траектории, кэшей библиотек и одновременных обращений из других потоков.
"""
function linked_modular_space_plan(chain; modes::Int=0, periods::Int=chain.periods,
        phases=nothing, nested::Int=5, tails=nothing, max_bytes::Int=1<<30)
    nz,nk = size(chain.diagonal)
    nz>=2 && nk>0 && 0<=modes<=nz && nested>=0 && periods>=3 && max_bytes>=0 ||
        throw(ArgumentError("неверный ранг, размер цепи или бюджет прямого обращения"))
    tails = isnothing(tails) ? periods-1 : tails
    phases = isnothing(phases) ? Base.checked_add(Base.checked_mul(2,periods),1) : phases
    tails isa Int && phases isa Int && phases>=3 && 0<=tails<periods && tails<cld(phases,2) ||
        throw(ArgumentError("хвосты Ванье должны помещаться в цепь и не замыкаться по фазам"))
    width = iszero(modes) ? nz : modes
    cut = 0<nested<width && modes>0 ? nested : 0
    n,r = big(nz)*periods,big(width)*periods
    # При сборке одновременно живут срезы Bloch, ядра переноса,
    # переставленная рама, QR и малые матрицы сингулярных чисел.
    # На прямом шаге нужны H, три источника, факторизация, оба
    # произведения Келдыша, развёрнутые блоки и массивы результата.
    temp = iszero(modes) ? big(0) :
        3big(nz)*width*phases + 4n*r + 8r^2 + 20big(nz)^2
    solve = 3n*r + 14r^2 + 12big(nz+2)^2 + 6big(nz+2)^2*periods
    required_bytes = sizeof(ComplexF64)*(n*r + big(nz)*(nk+12) + max(temp,solve))
    return (;nz,nk,modes,width,periods,phases,nested=cut,tails,rank=Base.checked_mul(width,periods),
        required_bytes,max_bytes,fits=required_bytes<=max_bytes)
end

# Данные приходят из linked_bdd_chain, где грани уже сопоставлены слоям.
# Проверяем их внутреннюю согласованность и при построении рамы.
function _modular_geometry(chain,plan)
    (;nz) = plan
    hasproperty(chain,:radial) && hasproperty(chain,:spatial) ||
        throw(ArgumentError("для Ванье и БДД нужны исходная диагональ при κ=0 и грани сетки"))
    (;diagonal,links,hop,left,right,x,radial,spatial) = chain
    (;centres,widths) = spatial
    length(x)==length(widths)==length(centres)==nz && length(links)==nz-1 ||
        throw(DimensionMismatch("несогласованные оси пространственной цепи"))
    all(a->all(isfinite,a),(x,centres,widths,links)) && all(isfinite,(hop,left,right)) &&
        hop<0 && all(<(0),links) && all(>(0),widths) ||
        throw(ArgumentError("неверные связи, торцы или ширины БДД"))
    faces = [0.; cumsum(widths)]
    d = last(faces)
    isfinite(d) && d>0 && all(>(0),diff(faces)) &&
        maximum(abs,centres .- widths./2 .- faces[1:end-1]) <= 64eps(Float64)*d &&
        maximum(abs,(x .- first(x)) .- (centres .- first(centres))./d) <= 64eps(Float64) ||
        throw(ArgumentError("позиции, ширины и наклон поля заданы на разных сетках"))
    _bdd_radial_geometry(chain,radial.nodes,radial.weights)
    return (;diagonal=copy(diagonal),links=copy(links),hop,left,right,x=copy(x),
        base=copy(radial.base),widths=copy(widths),faces)
end

# Фазы Блоха относятся к бесконечной периодической задаче. Внутренние
# связи и связь через шов имеют тот же знак, что в открытом H.
function _modular_bloch(geometry,plan)
    (;nz,width,phases,nested) = plan
    cell = SymTridiagonal(geometry.base,geometry.links)
    frames = Array{ComplexF64}(undef,nz,width,phases)
    bands = iszero(nested) ? (1:width,) : (1:nested,nested+1:width)
    gaps = fill(Inf,length(bands))
    @views for j in 1:phases
        h = Matrix{ComplexF64}(cell)
        t = geometry.hop*cispi(2*(j-1)/phases)
        h[end,1] += t
        h[1,end] += conj(t)
        b = eigen(Hermitian(h))
        frames[:,:,j] .= b.vectors[:,1:width]
        for (i,group) in enumerate(bands)
            n = last(group)
            n==nz && continue
            gap = b.values[n+1]-b.values[n]
            gap > 64eps(Float64)*maximum(abs,b.values) ||
                throw(ArgumentError("пересечение на границе группы Блоха из $n зон при фазе $j"))
            gaps[i] = min(gaps[i],gap)
        end
    end
    overlaps = [_modular_parallel_transport!(view(frames,:,group,:)) for group in bands]
    return (;frames,bands,overlaps,gaps=map(g->isfinite(g) ? g : nothing,gaps))
end

# Параллельный перенос внутри каждой из вложенных групп. Унитарный
# остаток обхода распределяется равномерно, в том числе при кратных
# фазах. Векторы Шура ортонормированы, обратная матрица не нужна.
function _modular_parallel_transport!(frames)
    n = size(frames,3)
    overlap = 1.
    @views for j in 1:n
        k = mod1(j+1,n)
        polar = svd(frames[:,:,j]'*frames[:,:,k])
        overlap = min(overlap,minimum(polar.S))
        overlap > 128eps(Float64)*size(frames,1) ||
            throw(ArgumentError("соседние рамы Блоха потеряли ранг, увеличьте число фаз"))
        change = polar.V*polar.U'
        if j<n
            frames[:,:,k] .= frames[:,:,k]*change
        else
            s = schur(change)
            angles = angle.(s.values)
            for l in 2:n
                phase = Diagonal(cis.((-((l-1)/n)) .* angles))
                frames[:,:,l] .= frames[:,:,l]*(s.Z*phase*s.Z')
            end
        end
    end
    return overlap
end

function _modular_wannier(geometry,plan)
    (;nz,width,periods,phases,tails,rank) = plan
    (;frames,bands,overlaps,gaps) = _modular_bloch(geometry,plan)
    coeff = zeros(ComplexF64,nz,width,2tails+1)
    @views for d in -tails:tails, j in 1:phases
        weight = cispi(2*((j-1)/phases)*d)/phases
        coeff[:,:,d+tails+1] .+= weight .* frames[:,:,j]
    end
    # Индекс разности линейный. Перенос через противоположный край
    # окна при сборке мод запрещён, даже если исходный H был периодическим.
    raw = zeros(ComplexF64,nz*periods,rank)
    @views for r in 1:periods, m in max(1,r-tails):min(periods,r+tails)
        rows = (m-1)*nz+1:m*nz
        cols = (r-1)*width+1:r*width
        raw[rows,cols] .= coeff[:,:,m-r+tails+1]
    end
    kept = vec(sum(abs2,coeff;dims=(1,3)))
    discarded = maximum(max.(0.,1 .- kept))
    retention = vec(sum(abs2,raw;dims=1))
    # Сначала ортонормируем все копии младших мод, потом добавляем
    # старшие. Обычный QR в порядке периодов нарушил бы вложенность.
    order = [(r-1)*width+i for group in bands for r in 1:periods for i in group]
    f = qr!(raw[:,order])
    R = f.R
    σ = svdvals(R)
    minimum(σ) > 128eps(Float64)*rank*maximum(σ) ||
        throw(ArgumentError("ограничение Ванье на открытую цепь потеряло ранг"))
    W = Matrix(f.Q)
    # Закрепляем ориентацию относительно исходных столбцов.
    @views for i in 1:rank
        W[:,i] .*= R[i,i]/abs(R[i,i])
    end
    diagnostics = (;bloch_gaps=gaps,minimum_overlap=minimum(overlaps),
        minimum_singular=minimum(σ),discarded_tail=discarded,
        minimum_retained_weight=minimum(retention))
    return W[:,invperm(order)],diagnostics
end

"""
    linked_modular_space(chain; modes=0, periods=chain.periods, phases=nothing,
                         nested=5, tails=nothing, max_bytes=1<<30)

Собрать ортонормированную раму для прямой проверки открытой цепи
[`linked_bdd_chain`](@ref). Строки `W` задают координаты с множителем
√Δz по периодам `offsets`. Столбцы идут по периодам, затем по модам.
При `modes=0` берётся единичная рама. При `0<nested<modes` младшие
зоны переносятся отдельно, что сохраняет вложенность при одинаковых
фазах, физических торцах и отсечке хвостов. `diagnostics` характеризует
минимальные щели на выбранных фазах, перекрытия, потери до QR и ранг.
"""
function linked_modular_space(chain; kwargs...)
    plan = linked_modular_space_plan(chain;kwargs...)
    plan.fits || throw(ArgumentError("прямая цепь требует $(plan.required_bytes) байт при бюджете $(plan.max_bytes)"))
    geometry = _modular_geometry(chain,plan)
    (;nz,rank,modes,periods) = plan
    W,data = if iszero(modes)
        Matrix{ComplexF64}(I,rank,rank), (;bloch_gaps=nothing,minimum_overlap=nothing,
            minimum_singular=1.,discarded_tail=0.,minimum_retained_weight=1.)
    else
        _modular_wannier(geometry,plan)
    end
    orthogonality = norm(W'*W-I,Inf)
    orthogonality<=128eps(Float64)*size(W,1) ||
        error("потеря ортонормированности после ограничения рамы")
    offsets = -fld(periods,2):cld(periods,2)-1
    return (;W,nz,periods,offsets,geometry,plan,diagnostics=(;data...,orthogonality))
end

include("modular_space_step.jl")
