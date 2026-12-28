export LinkedModularKernels, linked_modular_kernels, linked_modular_scatter

# Одна ковариация на неупорядоченную пару групп. Внутренние веса
# нормированы только для построения ядра. Во время свёртки берётся wk.
struct _ModularRings
    blocks::Vector{UnitRange{Int}}
    group::Vector{Int}
    relative::Vector{Float64}
end

function _ModularRings(wk,ng)
    blocks = _radial_blocks(wk,ng)
    group = zeros(Int,length(wk))
    relative = zeros(length(wk))
    for (a,A) in enumerate(blocks)
        group[A] .= a
        relative[A] .= wk[A] ./ sum(wk[A])
    end
    return _ModularRings(blocks,group,relative)
end

function _modular_weight(rings,i,j)
    a,b = rings.group[i],rings.group[j]
    # Для одной группы обе перестановки входят в одно и то же среднее.
    α = rings.relative[i]*rings.relative[j]
    return _la_pair(a,b), a==b && i!=j ? 2α : α
end

struct _ModularTerm
    channel::Symbol
    rings::_ModularRings
    shifts::Vector{Int}
    emission::Vector{Float64}
    absorption::Vector{Float64}
    # При диагональном выборе вторая размерность равна единице.
    covariance::Array{Float64,4}
    # Только амплитудная IFR использует отдельные физические зонды.
    probes::Union{Nothing,Matrix{Float64}}
end

_modular_pairs(n) = n*(n+1)÷2

function _modular_term(channel,rings,nz,diagonal;
        shifts=[0],emission=[.5],absorption=[.5],probes=nothing)
    pairs = _modular_pairs(length(rings.blocks))
    C = zeros(nz,diagonal ? 1 : nz,length(shifts),pairs)
    return _ModularTerm(channel,rings,shifts,emission,absorption,C,probes)
end

"""
Ядра в исходных физических координатах. Поля `en`, `step`, `kT` даны в
единицах E₀, `x` и `widths` в L₀, `radii` в 1/L₀. Мера `wk` равна
κ dκ/(2π) без спина. `shifts` содержит модули активных сдвигов в ячейках.
`la_opened_pairs` считает неупорядоченные пары колец с нулевым исходным
весом и положительным средним по группам для каждого сдвига LA от нуля.
"""
struct LinkedModularKernels
    nz::Int
    ne::Int
    nk::Int
    x::Vector{Float64}
    widths::Vector{Float64}
    radii::Vector{Float64}
    en::Vector{Float64}
    wk::Vector{Float64}
    kT::Float64
    step::Float64
    stride::Int
    channels::Tuple{Vararg{Symbol}}
    shifts::Vector{Int}
    la::Symbol
    covariance::Symbol
    lo_groups::Int
    other_groups::Int
    la_opened_pairs::Vector{Int}
    terms::Vector{_ModularTerm}
end

# При отключённой LO проверяем только равномерность оси. Шаг проверки
# не должен превращаться в фиктивный сдвиг на одну ячейку.
function _modular_spacing(en,phonon)
    !isnothing(phonon) && return _thermal_spacing(en,phonon)
    length(en)>=2 || throw(ArgumentError("нужны хотя бы два узла энергии"))
    step,_ = _thermal_spacing(en,(last(en)-first(en))/(length(en)-1))
    return step,0
end

function _modular_axes(x,widths,radii,en,wk,kT,phonon)
    nz,nk,ne = length(x),length(wk),length(en)
    nz==length(widths)>0 && nk==length(radii)>0 && ne>=2 ||
        throw(DimensionMismatch("размеры координат, колец и энергий"))
    all(isfinite,x) && all(t->isfinite(t) && t>0,widths) &&
        all(t->isfinite(t) && t>=0,radii) && all(i->radii[i]>radii[i-1],2:nk) &&
        all(t->isfinite(t) && t>0,wk) && isfinite(sum(wk)) && isfinite(kT) && kT>0 ||
        throw(ArgumentError("неверная мера ячеек, колец или температура"))
    step,stride = _modular_spacing(en,phonon)
    return (;nz,nk,ne,x=collect(Float64,x),widths=collect(Float64,widths),
        radii=collect(Float64,radii),en=collect(Float64,en),wk=collect(Float64,wk),
        kT=Float64(kT),step=Float64(step),stride)
end

function _modular_modes(axes,lo,la,impurity,alloy,ifr,covariance,lo_groups,other_groups,
        impurity_groups=other_groups)
    la in (:off,:elastic_cutoff,:inelastic_paired) && covariance in (:diagonal,:full) ||
        throw(ArgumentError("неизвестная модель LA или пространственной ковариации"))
    lo || la!==:off || impurity || alloy || ifr ||
        throw(ArgumentError("нужен хотя бы один механизм рассеяния"))
    lr = _ModularRings(axes.wk,lo_groups)
    other = _ModularRings(axes.wk,other_groups)
    impurity || impurity_groups==other_groups ||
        throw(ArgumentError("отдельные группы примеси требуют активного канала"))
    ir = impurity_groups==other_groups ? other : _ModularRings(axes.wk,impurity_groups)
    return (;lo,la,impurity,alloy,ifr,covariance,diagonal=covariance===:diagonal,lr,other,ir)
end

# Ограничение относится к хранимым ядрам и основным матрицам сборки.
# Входные G, выходные Σ и внутренние буферы библиотек оплачиваются отдельно.
function _modular_budget(axes,mode,nshift,workers,max_bytes)
    z,k = big(axes.nz),big(axes.nk)
    block = mode.diagonal ? z : z^2
    lo = mode.lo ? _modular_pairs(big(length(mode.lr.blocks))) : 0
    imp = mode.impurity ? _modular_pairs(big(length(mode.ir.blocks))) : 0
    other = _modular_pairs(big(length(mode.other.blocks)))
    m = mode.la===:off ? 0 : mode.la===:elastic_cutoff ? 1 : nshift
    kernels = 8*(block*(lo+imp+other*(m+mode.ifr))+mode.alloy*z)
    scratch = 8*(workers*(z^2+256z)*(!iszero(m)) + (mode.ifr ? k^2 : 0) +
        (mode.lo || mode.impurity || mode.ifr ? 6z^2 : 0))
    need = kernels+scratch
    need<=max_bytes || throw(ArgumentError("для основных массивов ядер нужно $need байт при лимите $max_bytes"))
    return need
end

@inline function _modular_add!(dest,block,α)
    if size(dest,2)==1
        @inbounds for i in axes(dest,1)
            dest[i,1] += α*block[i,i]
        end
    else
        dest .+= α .* block
    end
    return nothing
end

include("modular_scatter_kernels.jl")
include("modular_scatter_apply.jl")
