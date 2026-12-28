export linked_modular_cell_limits

function _modular_limits_shape(low,high,plan,values)
    shape = size(high.mass)
    length(shape)==4 && shape[1]==shape[2] && all(>(0),shape) ||
        throw(DimensionMismatch("для пилота нужны полные моменты ячеек"))
    for arc in (low,high), m in (arc.mass,arc.m1,arc.m2)
        Base.require_one_based_indexing(m)
        size(m)==shape || throw(DimensionMismatch("различаются размеры двух дуг пилота"))
    end
    nz,_,ne,nk = shape
    a,b,index = plan.low.nodes,plan.high.nodes,plan.low_index
    a isa AbstractVector && b isa AbstractVector && index isa AbstractVector &&
        values isa AbstractArray{Float64,4} && size(values)==(nz+1,ne,nk,length(a)) ||
        throw(DimensionMismatch("для пилота нужны диагонали и след каждого узла low"))
    Base.require_one_based_indexing(a,b,index,values)
    linked_modular_cell_support_plan(plan.low)
    support = linked_modular_cell_support_plan(plan.high)
    length(index)==length(a) && all(j->index[j] isa Int && 1<=index[j]<=length(b) &&
        a[j]==b[index[j]],eachindex(a)) ||
        throw(ArgumentError("нарушена вложенность пилотной и старшей опор"))
    return support
end

# Один буфер на все ячейки. По входу читаем смежные диагонали узла,
# по буферу затем перебираем узлы одной и той же физической компоненты.
function _modular_limits_read!(work,values,e,k,scale)
    nz = size(work,2)-1
    for j in axes(work,1)
        trace = 0.
        for z in 1:nz
            x = values[z,e,k,j]
            trace += x
            work[j,z] = _modular_support_real(x,scale)
        end
        x = values[nz+1,e,k,j]
        isfinite(trace) && abs(x-trace)<=_modular_support_tol(max(abs(x),abs(trace))) ||
            throw(ArgumentError("след пилотного отклика не совпал с суммой диагоналей узла"))
        work[j,nz+1] = _modular_support_real(x,scale)
    end
    return nothing
end

# Увеличиваем H на границу нормы разности дуг и поправку округления.
# У H+δI первый диагональный элемент x, множитель исключения r и
# дополнение Шура D. Для q=(1,t) получаем q'*(H+δI)⁻¹*q = 1/x+(t-r)²/D.
# Такая запись не вычитает два близких определителя вблизи атома.
function _modular_limits_parameters(h,d)
    roundoff = 4*_modular_support_tol(maximum(abs,h))
    delta = max(d[1]+d[2],d[2]+d[3])+roundoff
    beta = (h[1]-h[3])+(d[1]+d[3])+roundoff
    x = h[1]+delta
    r = x>0 ? h[2]/x : 0.
    D = (h[3]+delta)-r*h[2]
    return (;x,r,D,beta)
end

function _modular_limits_cap(p,t,F)
    F>_modular_support_tol(F) || return 1.
    # Вклад α=wF должен оставить неотрицательными как Ханкель,
    # так и ∫(1−t²)dM. Неопределённость не превращаем в запрет узла.
    hankel = p.x/(1+p.x*((t-p.r)^2/p.D))
    bound = min(1.,hankel/F,(p.beta/(1-t^2))/F)
    return bound>0 ? bound : 1.
end

"""
    linked_modular_cell_limits(low, high, scale, plan0, values; diagnostics=false)

Для одной подстановки ограничить допустимый вес каждого узла
`plan0.low.nodes`. Оба порядка дуг содержат поля `mass, m1, m2`
на осях (nz,nz,ne,nk) с мерой dE/(2π) и степенями t=2φ.
`values` имеет оси (nz+1,ne,nk,length(plan0.low.nodes)) и содержит
ΔE·(L+P)/(2π) до умножения на вес. Последняя строка — след в той же
фазе. Родительская норма `scale` применяется и к дугам, и к пилоту.

`limits[j]` содержит наименьший `cap` по всем диагоналям и следам,
адрес этой компоненты (`component=0` для следа) и её значение F/scale.
Предел применим к весам обеих исходных мер в общем узле.
`gap` независимо проверяет промежутки первоначальной **старшей** опоры.
`phase` — средняя фаза в указанной проекции, а не положение полюса.
Проверка по двум дугам не исключает их общей ошибки. Условия необходимы
для положительной остаточной меры, совместная достижимость не доказана.

`invalid` считает тройки (e,k,component) с недопустимой дугой либо
отрицательным отсчётом за пределом округления. При `invalid>0` менять
опору нельзя. Свидетельства остальных троек сохраняются для диагностики.
При `diagnostics=true` дополнительно возвращаются `causes.low`, `causes.high`
и `causes.values` с числом нарушений и первой тройкой для каждой причины.
Для отрицательного отсчёта указывается и индекс минимума на пилоте.
Одна тройка может иметь несколько причин, но входит в `invalid` один раз.
В `contour` отдельно измеряется расхождение полных матриц порядков
для M₀, M₁, M₂. Сначала берётся норма Фробениуса, затем сумма по
энергиям и максимум по кольцам. Для этого нужна одна матрица nz×nz.
"""
function linked_modular_cell_limits(low,high,scale::Real,plan0,values;diagnostics::Bool=false)
    s = Float64(scale)
    !(scale isa Bool) && 0<s<Inf || throw(ArgumentError("неверная родительская норма пилота"))
    support = _modular_limits_shape(low,high,plan0,values)
    rows,ne,nk,n = size(values)
    nodes = Float64[2*x for x in plan0.low.nodes]
    limits = [(;cap=1.,e=1,k=1,component=1,value=_modular_support_real(values[1,1,1,j],s))
              for j in 1:n]
    work = Matrix{Float64}(undef,n,rows)
    invalid = 0
    invalid_low = invalid_high = invalid_values = 0
    first_low = first_high = first_values = nothing
    gap = nothing
    for k in 1:nk, e in 1:ne
        _modular_limits_read!(work,values,e,k,s)
        lt = ht = (0.,0.,0.)
        for z in 1:rows
            if z==rows
                l,h,component = lt,ht,0
            else
                l = _modular_envelope_moments(low,z,e,k)
                h = _modular_envelope_moments(high,z,e,k)
                lt,ht = map(+,lt,l),map(+,ht,h)
                component = z
            end
            l = map(x->_modular_support_real(x,s),l)
            h = map(x->_modular_support_real(x,s),h)
            d = map((x,y)->abs(x-y),l,h)
            fmin = minimum(view(work,:,z))
            bad_low = _modular_support_invalid(l)
            bad_high = _modular_support_invalid(h)
            negative = fmin < -_modular_support_tol(fmin)
            bad = bad_low || bad_high || negative
            invalid += bad
            if diagnostics && bad
                if bad_low
                    invalid_low += 1
                    isnothing(first_low) && (first_low=(;e,k,component,moments=l))
                end
                if bad_high
                    invalid_high += 1
                    isnothing(first_high) && (first_high=(;e,k,component,moments=h))
                end
                if negative
                    invalid_values += 1
                    if isnothing(first_values)
                        index = argmin(view(work,:,z))
                        first_values = (;e,k,component,index,value=fmin)
                    end
                end
            end
            # В отсутствие отметок сохраняем первую тройку, даже если
            # она сама недопустима. Её положительный сигнал подавляется.
            if !bad || isnothing(gap)
                g = _modular_support_gap(support,h,d,component)
                flag = !bad && g.flag
                if isnothing(gap) || (flag && (!gap.flag || g.lower>gap.lower))
                    mu = h[1]>0 ? .5*clamp(h[2]/h[1],-1.,1.) : 0.
                    phase = clamp(mu,g.left,g.right)
                    gap = (;flag,e,k,component,g.left,g.right,phase,lower=flag ? g.lower : 0.)
                end
            end
            bad && continue
            p = _modular_limits_parameters(h,d)
            0<p.x<Inf && 0<p.D<Inf && 0<p.beta<Inf && isfinite(p.r) || continue
            for j in 1:n
                value = work[j,z]
                cap = _modular_limits_cap(p,nodes[j],value)
                if cap<limits[j].cap
                    limits[j] = (;cap,e,k,component,value)
                end
            end
        end
    end
    result = (;limits,gap,invalid)
    diagnostics || return result
    causes = (;low=(;count=invalid_low,first=first_low),
        high=(;count=invalid_high,first=first_high),
        values=(;count=invalid_values,first=first_values))
    buffer = Matrix{ComplexF64}(undef,rows-1,rows-1)
    contour = map((:mass,:m1,:m2)) do key
        _modular_cell_moment_error!(buffer,getproperty(low,key),getproperty(high,key),s)
    end
    return (;result...,causes,contour)
end
