public linked_cell_charge

"""
    linked_cell_charge(upper, occupied, empty, rule, weights;
        sigma=2.5, order=8, phase=0., tests=())

Положительная квадратура локальных спектральных мер при фиксированных
источниках. Все три массива имеют оси z × энергия × кольцо без запаса.
Передайте комплексную диагональ запаздывающей G на высоте
`rule.y * rule.step` и действительные занятый и пустой спектры на
вещественной оси. Значения в 1/E₀. Сетка общая, индексы энергий от
`rule.first`, смещение `rule.phase`. Веса колец gₛ wₖ/N₀.

Веса локальных квадратур определяются только верхней G. Заполнение
вычисляется по измеренному отношению двух кинетик. `tests` — кортеж
дополнительных функций энергии в E₀ для проверки готовых весов.
Ширина гауссовой пробы `sigma` и сдвиг её центров `phase` заданы
в шагах сетки. Непокрытая часть энергетической оси не оценивается.

Результат `by_ring` дан в долях N₀. Статус `conditional` относится
к локальным моментам, включая учёт пропущенных масс и потерь при
вычислении весов. Он не подтверждает точность между узлами кинетики,
уравнение Пуассона, полноту спектра или физическую приёмку.
"""
function linked_cell_charge(upper::AbstractArray{<:Complex,3},occupied::AbstractArray{<:Real,3},
        empty::AbstractArray{<:Real,3},rule,weights::AbstractVector{<:Real};
        sigma=2.5,order=8,phase=0.,tests=())
    Base.require_one_based_indexing(upper,occupied,empty,weights)
    nz,n,nk = size(upper)
    nz>0 && nk>0 && n==rule.length && length(weights)==nk &&
        size(upper)==size(occupied)==size(empty) || throw(DimensionMismatch("оси G, L, P"))
    all(x->isfinite(x) && x>0,weights) &&
        isfinite(rule.step) && rule.step>0 && rule.first isa Int &&
        0<=rule.phase<1 && tests isa Tuple ||
        throw(ArgumentError("неверное окно, радиальная мера или пробы"))
    plan = _cell_plan(rule.y,sigma,order,phase)
    n>2plan.pad || throw(ArgumentError("недостаточная длина линии"))
    probes = map(f->x->f((rule.first+rule.phase+x-1)*rule.step),tests)
    out = zeros(nz,nk,3+length(tests))
    counts = zeros(Int,order+1)
    reduced = lost = negative = sum_error = least = 0.
    for k in 1:nk, i in 1:nz
        G = view(upper,i,:,k).*rule.step
        q = _cell_diagonal(plan,G,view(occupied,i,:,k),view(empty,i,:,k),probes)
        w = weights[k]
        @views out[i,k,:] .= q.acc .* w
        counts .+= q.counts
        least = min(least,q.least)
        reduced += w*q.reduced
        lost += w*q.missing_mass
        negative += w*q.negative
        sum_error += w*q.weight_error
    end
    all(isfinite,out) && all(isfinite,(reduced,lost,negative,sum_error,least)) ||
        throw(ArgumentError("нечисловая квадратура измерения"))
    by_ring = out[:,:,1]
    profile = vec(sum(by_ring;dims=2))
    number = sum(profile)
    isfinite(number) || throw(ArgumentError("переполнение заряда"))
    linear_L1 = norm(by_ring-out[:,:,2],1)
    cubic_L1 = norm(by_ring-out[:,:,3],1)
    control = [out[:,:,j] for j in 4:size(out,3)]
    reason = least < -1e-10 ? :moments : negative>1e-10 ? :negative :
        lost>1e-10 ? :missing : sum_error>1e-10 ? :weights : :ok
    status = reason===:ok ? :conditional : :unresolved
    return (;method=:gaussian_cells,status,reason,sigma,order,phase,
        guard=plan.pad,by_ring,profile,number,linear_L1,cubic_L1,control,
        counts,least,reduced,lost,negative,sum_error,physical_validation=:pending)
end
