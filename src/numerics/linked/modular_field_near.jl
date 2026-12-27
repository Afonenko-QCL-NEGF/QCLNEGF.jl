export linked_modular_field_near_plan

"""
    linked_modular_field_near_plan(nz::Integer,nk::Integer,h::Integer,workers::Integer)

Приращение плана для `near=true` в `linked_modular_field_mass`.
`h` — число дополнительных физических периодов с каждой стороны класса,
равное половине исходного нечётного числа периодов с округлением вниз.
`extra_bytes` относится к последовательному выполнению двух порядков
с записью матриц первого до начала второго. `disk_bytes` учитывает
четыре дополнительные комплексные матрицы (z,z,k) двух порядков.
"""
function linked_modular_field_near_plan(nz::Integer,nk::Integer,h::Integer,workers::Integer)
    all(x->!(x isa Bool) && 0<x<=typemax(Int),(nz,nk,h,workers)) ||
        throw(ArgumentError("неверные размеры ближних внешних полос"))
    slots = min(workers,nk)
    # Обращение по всем физическим периодам уже учтено планом линии.
    # Добавляем накопители для 2h срезов каждой занятой полосы и кольца,
    # два выхода, временные матрицы сравнения и записи контроля.
    z2 = big(nz)^2
    extra_bytes = 16z2*(2big(nk)+2big(h)*slots+4)+512big(nk)
    disk_bytes = 64z2*nk
    max(extra_bytes,disk_bytes)<=typemax(Int) ||
        throw(ArgumentError("план ближних внешних полос превышает адресное пространство"))
    return (;extra_bytes=Int(extra_bytes),disk_bytes=Int(disk_bytes))
end

function _modular_field_near_layout(line,strips,lo,hi)
    (;N,d,h,shift,voltage) = line
    big(N)+big(h)*d<=typemax(Int) || throw(ArgumentError("переполнение внешних индексов"))
    cells = h*d
    a,b = lo-h*abs(voltage),hi+h*abs(voltage)
    isfinite(a) && isfinite(b) && a<lo<hi<b ||
        throw(ArgumentError("непредставимые грани ближних внешних полос"))
    # Для любого остатка r наблюдения начинаются в r и кончаются
    # в последнем представителе того же класса внутри окна. Продление
    # на h периодов добавляет ровно h представителей с каждой стороны.
    for s in strips
        low,high = extrema(s.centres)
        left,right = shift>0 ? (low,high) : (high,low)
        r = first(s.lanes)
        u = s.origin+right*shift
        s.origin+left*shift==r && u==r+(length(s.centres)-1)*d &&
            N-d<u<=u+length(s.lanes)-1<=N ||
            throw(ArgumentError("несогласованное покрытие ближних внешних полос"))
    end
    return (;lo=a,hi=b,periods=h,cells)
end

# Здесь нужны диагональные блоки именно той резольвенты, которая дала
# внутренний интеграл. Для отрицательного поля m растёт к нижней энергии.
function _modular_field_near_add!(near,pieces,band,k,line)
    (;offsets) = band.space
    (;centres,origin,lanes) = band
    pad = line.h*line.d
    left,right = view(near.left,:,:,k),view(near.right,:,:,k)
    for range in (first(offsets):first(centres)-1,last(centres)+1:last(offsets)), m in range
        a = origin+m*line.shift
        b = a+length(lanes)-1
        target = if 1-pad<=a<=b<=0
            left
        elseif line.N<a<=b<=line.N+pad
            right
        else
            error("наблюдаемый период вне ближних внешних полос")
        end
        target .+= view(pieces,:,:,m-first(offsets)+1)
    end
    return nothing
end

function _modular_field_near_row(out,k,inner,scale)
    left,right = view(out.near.left,:,:,k),view(out.near.right,:,:,k)
    row = (;left_trace=real(tr(left)),right_trace=real(tr(right)),
        left_norm=norm(left)/scale,right_norm=norm(right)/scale,
        minimum_psd=min(eigmin(Hermitian(left)),eigmin(Hermitian(right))),
        extended_window=norm(inner+left+right-out.projector)/scale)
    all(isfinite,row) || error("нечисловая масса ближних внешних полос на кольце $k")
    return row
end

function _modular_field_near_metrics(layout,rows,variation)
    isfinite(variation) || error("нечисловое различие внешних проекторов")
    return (;layout...,variation,left_norm=maximum(r->r.near.left_norm,rows),
        right_norm=maximum(r->r.near.right_norm,rows),
        minimum_psd=minimum(r->r.near.minimum_psd,rows),
        extended_window=maximum(r->r.near.extended_window,rows))
end
