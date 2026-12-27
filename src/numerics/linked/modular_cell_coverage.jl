# Изменение плотности суммируем без компенсации по ячейкам, координатам
# и кольцам. Для риска потери спектра сначала норма каждой матрицы,
# затем сумма по энергиям и только потом максимум по кольцам.
function _modular_cell_profile_gap(q,L,R)
    (;op,units) = q
    v = 0.
    for k in 1:op.nk
        a = units.spin*op.wk[k]*op.step/(2π*units.target_dimless)
        @inbounds for e in 1:op.ne, z in 1:op.nz
            v += a*abs(_modular_local(L,z,e,k)-_modular_local(R,z,e,k))
        end
    end
    return v
end

function _modular_cell_guard_summary(q,low,high,x)
    (;op) = q
    scale = norm(linked_modular_projector(first(q.line.spaces)))
    scale>0 || throw(ArgumentError("нулевой проектор энергетической ячейки"))
    total = zeros(op.nk)
    minimum_psd,hermitian_error = Inf,0.
    weak = 0
    empty_rings = trues(op.nk)
    @views for k in 1:op.nk, e in 1:op.ne
        A = high.mass[:,:,e,k]
        total[k] += norm(A-low.mass[:,:,e,k])/scale
        minimum_psd = min(minimum_psd,eigmin(Hermitian(A)))
        hermitian_error = max(hermitian_error,norm(A-A')/scale)
        width = norm(x.n[:,:,e,k]+x.p[:,:,e,k])
        width>0 && (empty_rings[k]=false)
        # Метка для отдельной проверки. Положительность самой ширины
        # не исключает чрезвычайно узкое собственное направление.
        weak += width<=sqrt(eps(Float64))*op.step && norm(A)>1.e-10*scale
    end
    return (;guard_error=maximum(total),minimum_psd,hermitian_error,weak,empty_rings=count(empty_rings),
        dyson=max(low.dyson,high.dyson),points=low.points+high.points,scale)
end

function _modular_cell_mass_error(q,data,high,scale)
    a = q.op.step/(2π)
    mass,green = zeros(q.op.nk),zeros(q.op.nk)
    peak = (;e=1,k=1,value=-1.)
    @views for k in 1:q.op.nk, e in 1:q.op.ne
        A = high.mass[:,:,e,k]
        G = data.G[:,:,e,k]
        value = norm(a.*(data.L[:,:,e,k].+data.P[:,:,e,k]).-A)/scale
        mass[k] += value
        green[k] += norm((im*a).*(G.-G').-A)/scale
        value>peak.value && (peak=(;e,k,value))
    end
    return (;mass_error=maximum(mass),green_error=maximum(green),peak)
end

# Для компактной подготовки не объявляем проверенными внедиагональные
# элементы. Эти элементы и токи снова измеряются в полном свободном шаге.
function _modular_cell_compact_error(q,data,high,scale)
    a = q.op.step/(2π)
    mass = zeros(q.op.nk)
    peak = (;e=1,k=1,value=-1.)
    for k in 1:q.op.nk, e in 1:q.op.ne
        value = sqrt(sum(abs2(a*(data.L[i,e,k]+data.P[i,e,k])-high.mass[i,i,e,k])
            for i in 1:q.op.nz))/scale
        mass[k] += value
        value>peak.value && (peak=(;e,k,value))
    end
    return (;mass_error=maximum(mass),peak)
end

function _modular_cell_gates(guard,measured)
    bad = Symbol[]
    guard.guard_error<=1.e-5 || push!(bad,:contour)
    guard.dyson<=1.e-8 || push!(bad,:contour_dyson)
    guard.minimum_psd>=-1.e-10 || push!(bad,:contour_psd)
    guard.hermitian_error<=1.e-10 || push!(bad,:contour_hermitian)
    guard.empty_rings==0 || push!(bad,:empty_width)
    guard.weak==0 || push!(bad,:weak_width)
    measured.mass_error+guard.guard_error<=1.e-3 || push!(bad,:kinetic_mass)
    if hasproperty(measured,:green_error)
        measured.green_error+guard.guard_error<=1.e-3 || push!(bad,:green_mass)
    end
    return bad
end

function _modular_cell_guard_pair(q,x,order;moments=false)
    broad = ndims(x.n)==3 ? _modular_expand(x) : x
    low = linked_modular_cell_guard(q,broad;order,moments)
    high = linked_modular_cell_guard(q,broad;order=2order,moments)
    guard = _modular_cell_guard_summary(q,low,high,broad)
    return (;low,high,guard)
end
