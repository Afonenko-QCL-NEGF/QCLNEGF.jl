export linked_modular_power

# Прямая подстановка в тот же баланс, что в _field_moments, для одного
# канала. Границы окна входят с полным весом. Суммы по энергии отделены
# от суммы по кольцам, чтобы вычитание не скрывало нарушенную взаимность.
@views function _modular_moments(op,L,P,source,units)
    (;spin,current_scale,energy_scale_eV,voltage) = units
    rows = zeros(op.ne,6)
    for k in 1:op.nk, e in 1:op.ne
        a = spin*op.wk[k]*op.step*current_scale/(2π)
        energy = (op.en[e]-voltage/2)*energy_scale_eV
        gain = real(dot(source.n[:,:,e,k],P[:,:,e,k]))
        loss = real(dot(source.p[:,:,e,k],L[:,:,e,k]))
        b = a*(gain-loss)
        rows[e,1] += b
        rows[e,2] += energy*b
        rows[e,3] += a*gain
        rows[e,4] += a*loss
        rows[e,5] += abs(b)
        rows[e,6] += abs(energy*b)
    end
    collision,power,gain,loss,collision_L1,power_L1 = map(sum,eachcol(rows))
    return (;collision,power,gain,loss,collision_L1,power_L1)
end

# Поток между двумя заданными состояниями, без промежуточных n и p.
# Для независимых амплитудных зондов IFR берём произведение двух
# квадратичных форм. Для локальных вершин достаточно следа (C ⊙ L)P.
function _modular_event(L,P,C,probes)
    rate = 0.
    if !isnothing(probes)
        for f in axes(probes,1)
            filled = empty = 0.
            @inbounds for j in axes(L,2), i in axes(L,1)
                w = probes[f,i]*probes[f,j]
                filled += w*real(L[i,j])
                empty += w*real(P[i,j])
            end
            rate += C[1,1]*filled*empty
        end
    elseif size(C,2)==1
        @inbounds for i in axes(C,1)
            rate += C[i,1]*real(L[i,i]*P[i,i])
        end
    else
        @inbounds for j in axes(C,2), i in axes(C,1)
            rate += C[i,j]*real(L[i,j]*P[j,i])
        end
    end
    return rate
end

# Левый индекс кольца принадлежит нижней энергии, правый — верхней.
# При m=0 достаточно каждого направленного перехода ровно один раз.
@views function _modular_event_rows!(events,op,t,L,P,scale,rows)
    for r in rows, i in 1:op.nk, j in 1:op.nk
        m = t.shifts[r]
        pair = _la_pair(t.rings.group[i],t.rings.group[j])
        C = t.covariance[:,:,r,pair]
        weight = scale*op.wk[i]*op.wk[j]
        up = down = 0.
        for low in 1:op.ne-m
            high = low+m
            up += _modular_event(L[:,:,low,i],P[:,:,high,j],C,t.probes)
            if !iszero(m)
                down += _modular_event(L[:,:,high,j],P[:,:,low,i],C,t.probes)
            end
        end
        if iszero(m)
            events[r,1] += weight*up
        else
            events[r,2] += weight*t.absorption[r]*up
            events[r,3] += weight*t.emission[r]*down
        end
    end
    return nothing
end

function _modular_event_totals(events,op,t,units,moments)
    elastic,absorption,emission = map(sum,eachcol(events))
    total = elastic+absorption+emission
    energies = t.shifts .* (op.step*units.energy_scale_eV)
    absorption_power = dot(energies,events[:,2])
    emission_power = dot(energies,events[:,3])
    power = dot(energies,events[:,2].-events[:,3])
    return (;elastic,absorption,emission,absorption_power,emission_power,power,
        gain_error=moments.gain-total,loss_error=moments.loss-total,power_error=moments.power-power)
end

function _modular_events(op,t,L,P,units,moments)
    scale = units.current_scale*units.spin*op.step/(2π)
    events = zeros(length(t.shifts),3)
    _modular_event_rows!(events,op,t,L,P,scale,eachindex(t.shifts))
    return _modular_event_totals(events,op,t,units,moments)
end

# Прямой и параллельный пути используют одну формулу _modular_event.
# Для диагональной ковариации выдаём элементы исходных L,P из двух
# коротких столбцов, без восстановления полных матриц и копий на поток.
struct _ModularPairDiagonal <: AbstractArray{ComplexF64,4}
    values::Array{ComplexF64,3}
end
Base.size(x::_ModularPairDiagonal) = (size(x.values,1),size(x.values)...)
@inline function Base.getindex(x::_ModularPairDiagonal,i::Int,j::Int,e::Int,k::Int)
    i==j || throw(ArgumentError("для пары требуется полная кинетика"))
    return x.values[i,e,k]
end

function _modular_events_diagonal(op,t,L,P,units,moments,workers)
    op.covariance===:diagonal && isnothing(t.probes) && size(t.covariance,2)==1 ||
        throw(ArgumentError("для сокращения пар нужна диагональная ковариация без зондов"))
    size(L)==size(P)==(op.nz,op.ne,op.nk) && size(t.covariance,1)==op.nz ||
        throw(DimensionMismatch("оси диагоналей для парного обмена"))
    count = length(t.shifts)
    slots = _matsubara_resolvent_workers(workers,count)
    l,p = _ModularPairDiagonal(L),_ModularPairDiagonal(P)
    scale = units.current_scale*units.spin*op.step/(2π)
    events = zeros(count,3)
    # Каждая строка имеет одного писателя. Суммы по энергиям и кольцам
    # внутри неё и заключительная редукция идут в исходном порядке.
    N._production_worker_ranges!(count,slots;nested=true) do _,lo,hi
        _modular_event_rows!(events,op,t,l,p,scale,lo:hi)
    end
    return _modular_event_totals(events,op,t,units,moments)
end

function _modular_pair_packable(op,L,P,limit)
    op.covariance===:diagonal && eltype(L)===eltype(P)===ComplexF64 &&
        all(t->isnothing(t.probes) && size(t.covariance,2)==1,op.terms) || return false
    # В общем шаге временные суммы n+p для _modular_pair_errors нужны
    # только после баланса. Занимаем не больше одной из этих матриц.
    line = sizeof(ComplexF64)*big(op.nz)*op.ne*op.nk
    return 2line<=min(limit,op.nz*line)
end

"""
    linked_modular_power(op,L,P,by_channel; current_scale,energy_scale_eV,spin,voltage,
                         check_pairs=false,workers=nothing,pair_workspace_bytes=typemax(Int))

Баланс столкновений за один период для каждого активного механизма.
Передайте физические L,P и `by_channel` из `linked_modular_scatter` на том
же входе. Задайте масштаб тока в А/см², энергию E₀ в эВ, вырождение
по спину и подписанный спад энергии за период в единицах E₀.

`collision` равен сумме прихода минус уход в А/см², `power` — изменению
энергии электронов в Вт/см². Отдача в решётку отрицательна. Поля
`collision_L1` и `power_L1` суммируют модули до сложения по энергии и
кольцам. При `check_pairs=true` поле `pairs` независимо пересчитывает
потоки по парам состояний без использования инжекций. Ошибки указаны
как прямая подстановка минус сумма по парам.

Без `workers` используется прямой обход полных матриц. Явное положительное
число работников разрешает упаковать диагонали L,P типа ComplexF64 для
диагональной ковариации и распределить независимые сдвиги. На упаковку
требуется `32*nz*ne*nk` байт сверх прямого пути. При нехватке
`pair_workspace_bytes`, полной ковариации или амплитудных зондах
сохраняется прямой обход. Порядок сложения не зависит от числа работников.
"""
function linked_modular_power(op::LinkedModularKernels,L,P,by_channel;
        current_scale,energy_scale_eV,spin,voltage,check_pairs::Bool=false,
        workers::Union{Nothing,Int}=nothing,pair_workspace_bytes::Int=typemax(Int))
    (isnothing(workers) || workers>0) && pair_workspace_bytes>=0 ||
        throw(ArgumentError("нужны положительное число работников и неотрицательный резерв для пар"))
    by_channel isa NamedTuple && keys(by_channel)==op.channels ||
        throw(ArgumentError("нужны вклады всех активных каналов из linked_modular_scatter"))
    usable(x) = x isa Real && !(x isa Bool) && isfinite(Float64(x))
    all(x->usable(x) && Float64(x)>0,(current_scale,energy_scale_eV,spin)) && usable(voltage) ||
        throw(ArgumentError("неверный масштаб тока, энергии, спин или напряжение"))
    units = (;current_scale=Float64(current_scale),energy_scale_eV=Float64(energy_scale_eV),
        spin=Float64(spin),voltage=Float64(voltage))
    packed = if check_pairs && !isnothing(workers) && _modular_pair_packable(op,L,P,pair_workspace_bytes)
        # _modular_cell_node_line проверяет эрмитовость всей матрицы.
        (_modular_cell_node_line(op,L),_modular_cell_node_line(op,P))
    else
        _modular_occupation(op,L)
        _modular_occupation(op,P)
        nothing
    end
    parts = map(op.terms) do t
        source = by_channel[t.channel]
        hasproperty(source,:n) && hasproperty(source,:p) ||
            throw(ArgumentError("отсутствует пара инжекций для $(t.channel)"))
        _modular_occupation(op,source.n)
        _modular_occupation(op,source.p)
        direct = _modular_moments(op,L,P,source,units)
        events = if !check_pairs
            nothing
        elseif isnothing(packed)
            _modular_events(op,t,L,P,units,direct)
        else
            _modular_events_diagonal(op,t,packed...,units,direct,workers)
        end
        all(isfinite,direct) && (isnothing(events) || all(isfinite,events)) ||
            throw(ArgumentError("неконечный баланс $(t.channel)"))
        (;direct...,pairs=events)
    end
    return NamedTuple{op.channels}(Tuple(parts))
end
