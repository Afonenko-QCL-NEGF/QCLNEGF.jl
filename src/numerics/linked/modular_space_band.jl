export linked_modular_band_plan, linked_modular_band_space, linked_modular_band_resolvent
export linked_modular_projector

"""
    linked_modular_band_plan(chain; modes=0, periods=chain.periods, phases=nothing,
                             nested=5, tails=nothing, max_bytes=1<<30)

Проверить бюджет для одного класса энергии общей цепи. В координатах
берётся блок из одного периода. В Ванье по умолчанию остаётся хвост до
одного периода с каждой стороны. Блок из `2tails+1` периодов покрывает
все связи проецированного H. Оценка учитывает полную кинетику, локальную
непрерывность и выводы для всех периодов. Память среды и библиотек,
хранение внешних входов и параллельные классы требуют отдельного бюджета.
"""
function linked_modular_band_plan(chain; modes::Int=0,periods::Int=chain.periods,
        phases=nothing,nested::Int=5,tails=nothing,max_bytes::Int=1<<30)
    tails = isnothing(tails) ? (iszero(modes) ? 0 : 1) : tails
    p = linked_modular_space_plan(chain;modes,periods,phases,nested,tails,max_bytes)
    (;nz,nk,width,rank) = p
    span = iszero(modes) ? 1 : min(periods,2tails+1)
    block = Base.checked_mul(span,width)
    count = cld(periods,span)
    b,z = big(block),big(nz)
    # Пять операторов S,h,Σ,n,p. При проверке баланса до девяти матриц
    # в каждом из трёх выбранных блоков. Последний блок может быть неполным.
    packed = big(rank)*b + 2big(rank-block)*b
    geometry = z*(nk+12)+z*width*(2big(tails)+1)
    bloch = iszero(modes) ? 0 : 3z*width*p.phases+20z^2
    step = 14packed+40b^2+10b*z+12(z+2)^2+6(z+2)^2*periods
    required_bytes = sizeof(ComplexF64)*(geometry+max(bloch,step))+_modular_positive_bytes(p,nz)
    return (;p...,span,block,count,required_bytes,fits=required_bytes<=max_bytes)
end

# Смежные периоды образуют один блок. Шаг по столбцам рамы внутри
# физического периода отрицательный по индексу коэффициента m−r.
function _modular_band_coefficients(geometry,plan)
    (;nz,width,modes,phases,tails) = plan
    if iszero(modes)
        return Matrix{ComplexF64}(I,nz,nz),
            (;bloch_gaps=nothing,minimum_overlap=nothing,discarded_tail=0.)
    end
    (;frames,overlaps,gaps) = _modular_bloch(geometry,plan)
    coeff = zeros(ComplexF64,nz,width,2tails+1)
    @views for d in -tails:tails, j in 1:phases
        weight = cispi(2*((j-1)/phases)*d)/phases
        coeff[:,:,tails+1-d] .+= weight .* frames[:,:,j]
    end
    kept = vec(sum(abs2,coeff;dims=(1,3)))
    discarded_tail = maximum(max.(0.,1 .- kept))
    return reshape(coeff,nz,:), (;bloch_gaps=gaps,minimum_overlap=minimum(overlaps),discarded_tail)
end

function _modular_band_rows(space,j)
    (;width,tails,modes) = space.plan
    t = iszero(modes) ? 0 : tails
    lo,hi = max(j-t,1),min(j+t,space.periods)
    cols = (lo-1)*width+1:hi*width
    offset = (lo-j+t)*width
    return cols,view(space.kernel,:,offset+1:offset+length(cols))
end

function _modular_band_empty(plan)
    (;rank,block,count) = plan
    sizes = [min(block,rank-(i-1)*block) for i in 1:count]
    diag = [zeros(ComplexF64,r,r) for r in sizes]
    upper = [zeros(ComplexF64,sizes[i],sizes[i+1]) for i in 1:count-1]
    lower = [zeros(ComplexF64,sizes[i+1],sizes[i]) for i in 1:count-1]
    return (;diag,upper,lower)
end

function _modular_band_get(B,i,j)
    i==j && return B.diag[i]
    i+1==j && return B.upper[i]
    i==j+1 && return B.lower[j]
    throw(ArgumentError("связь вне полосы проекции"))
end

# Ровно те части диапазона, которые попали в один блок.
function _modular_band_piece(block,r,i)
    shift = (i-1)*block
    range = max(first(r),shift+1):min(last(r),shift+block)
    return range .- shift,range .- (first(r)-1)
end

function _modular_band_add!(B,block,rows,cols,X)
    @views for i in cld(first(rows),block):cld(last(rows),block)
        ri,rs = _modular_band_piece(block,rows,i)
        for j in cld(first(cols),block):cld(last(cols),block)
            ci,cs = _modular_band_piece(block,cols,j)
            target = _modular_band_get(B,i,j)
            target[ri,ci] .+= X[rs,cs]
        end
    end
    return B
end

# Проверяем строгую положительность S−δI блочным разложением Холецкого.
# Эта проверка действует на всей цепи. Отдельных норм столбцов недостаточно.
function _modular_band_metric(space)
    floor = 128eps(Float64)*space.plan.block
    if iszero(space.plan.modes)
        # У единичной рамы S−δI=(1−δ)I. Для каждого периода
        # достаточно диагоналей, без произведений и факторизаций.
        isone(space.kernel) && floor<1 ||
            throw(ArgumentError("неверная координатная рама БДД"))
        count = space.periods
        identity = [Diagonal(ones(ComplexF64,space.nz)) for _ in 1:count]
        seams() = [Diagonal(zeros(ComplexF64,space.nz)) for _ in 1:count-1]
        return (;diag=identity,upper=seams(),lower=seams()),
            (;gram_floor=floor,minimum_retained_weight=1.)
    end
    S = _modular_band_empty(space.plan)
    for j in 1:space.periods
        cols,R = _modular_band_rows(space,j)
        _modular_band_add!(S,space.plan.block,cols,cols,R'*R)
    end
    correction = nothing
    for i in eachindex(S.diag)
        D = S.diag[i]-floor*I
        isnothing(correction) || (D .-= correction)
        F = cholesky!(Hermitian(D);check=false)
        issuccess(F) || throw(ArgumentError("полосная метрика потеряла ранг в блоке $i"))
        i==length(S.diag) || (correction = S.lower[i]*(F\S.upper[i]))
    end
    retained = minimum(D->minimum(real,diag(D)),S.diag)
    return S,(;gram_floor=floor,minimum_retained_weight=retained)
end

"""
    linked_modular_band_space(chain; modes=0, periods=chain.periods, phases=nothing,
                              nested=5, tails=nothing, max_bytes=1<<30)

Построить конечные хвосты и блочную метрику для общего класса энергии.
Рама R до QR задаётся ядром `kernel` с линейным обрезанием у торцов.
Проверяется положительность R†R после вычитания `diagnostics.gram_floor`
с диагонали. Для сравнения с [`linked_modular_space`](@ref) явно задайте
одинаковые `periods`, `phases`, `tails` и `nested`.
"""
function linked_modular_band_space(chain;kwargs...)
    plan = linked_modular_band_plan(chain;kwargs...)
    plan.fits || throw(ArgumentError("полосная цепь требует $(plan.required_bytes) байт при бюджете $(plan.max_bytes)"))
    geometry = _modular_geometry(chain,plan)
    kernel,bloch = _modular_band_coefficients(geometry,plan)
    (;nz,periods) = plan
    offsets = -fld(periods,2):cld(periods,2)-1
    space = (;nz,periods,offsets,geometry,plan,kernel)
    metric,check = _modular_band_metric(space)
    return (;space...,metric,diagnostics=(;bloch...,check...))
end

include("modular_space_band_inverse.jl")
include("modular_space_band_coordinates.jl")
include("modular_space_band_pivot.jl")
include("modular_space_band_positive.jl")
include("modular_space_band_step.jl")

# Отдельный случай выбранного обращения для метрики без источников.
struct _ModularBandMetric{T}
    S::T
end

_modular_band_block(ops::_ModularBandMetric,i,j) = (;b=_modular_band_get(ops.S,i,j))
_modular_band_selected(ops::_ModularBandMetric) = _modular_band_schur(ops;guard=false)

"""
    linked_modular_projector(space, m=0)

Координатный блок проектора удержанного пространства в периоде `m`.
Это эталон матричной суммы спектра в координатах с мерой √Δz. Для
вектора номеров, например `space.offsets`, возвращается вектор блоков
в том же порядке. В полосной раме R выбранные блоки S⁻¹ извлекаются
один раз для всех указанных периодов. Поддерживаются пространства
из [`linked_modular_space`](@ref) и [`linked_modular_band_space`](@ref).
"""
function linked_modular_projector(space,m=0)
    (;nz,offsets) = space
    valid = m isa Int ? m in offsets :
        m isa AbstractVector{Int} && !isempty(m) && length(m)<=space.periods &&
            all(in(offsets),m) && allunique(m)
    valid || throw(ArgumentError("неверные номера периодов проектора"))
    direct = hasproperty(space,:W)
    selected = direct || iszero(space.plan.modes) ? nothing :
        _modular_band_selected(_ModularBandMetric(space.metric))
    function project(offset)
        j = offset-first(offsets)+1
        if direct
            W = view(space.W,(j-1)*nz+1:j*nz,:)
            return W*W'
        elseif isnothing(selected)
            return Matrix{ComplexF64}(I,nz,nz)
        end
        cols,R = _modular_band_rows(space,j)
        M = R*_modular_band_slice(space,selected,:b,cols,cols)*R'
        all(isfinite,M) || error("нечисловая развёртка проектора")
        return (M+M')/2
    end
    return m isa Int ? project(m) : map(project,m)
end
