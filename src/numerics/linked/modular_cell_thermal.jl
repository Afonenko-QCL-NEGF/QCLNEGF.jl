export linked_modular_cell_thermal

# Диагонали L+P уже записаны с мерой √Δz. Веса по энергии, кольцу
# и спину включаем один раз, до нахождения общего химпотенциала.
function _modular_cell_thermal_mass!(mass,q,data,weight)
    (;op,units) = q
    for k in 1:op.nk
        factor = weight*units.spin*op.wk[k]*op.step/(2π)
        for e in 1:op.ne, i in 1:op.nz
            mass[i,e] += factor*(_modular_local(data.L,i,e,k)+_modular_local(data.P,i,e,k))
        end
    end
    return mass
end

function _modular_cell_thermal_fill(energies,measure,kT,target)
    mass = reshape(measure,size(measure,1),:)
    size(mass,2)==length(energies) && all(isfinite,energies) && issorted(energies) ||
        throw(ArgumentError("неверная ось теплового заполнения"))
    mu,_ = _thermal_number(energies,vec(sum(mass;dims=1)),kT,target)
    profile = zeros(size(mass,1))
    for j in eachindex(energies)
        f = first(_thermal_pair(energies[j],mu,kT))
        @views profile .+= (f/target) .* mass[:,j]
    end
    number = sum(profile)
    abs(number-1.)<=1e-10 || error("не воспроизведено тепловое число на общей мере")
    return (;mu,number,profile)
end

"""
    linked_modular_cell_thermal(q,step)

При нулевом поле повторить по одному прямому обращению на каждом узле
из `step.cells.info` результата `linked_modular_cell_integral`.
На одной мере L+P и при той же исходной паре `step.used` независимо
определить два общих μ по полному заряду. В варианте `centre` множитель
Ферми берётся в центре ячейки, как при обычной тепловой подготовке.
В `nodes` он берётся при Eᵢ+φΔE. Разность `nodes−centre` включает профиль
в долях целевого числа и следующий потенциал Пуассона до смешивания.
Потенциалы и μ в единицах E₀. `replay` сверяет массу с исходным шагом
и даёт наибольшую невязку Дайсона на повторённых узлах.

Проверка сохраняет исходные веса, не меняет подготовку и не отменяет
отказы квадратуры. Исходный сохранённый результат учитывается в памяти
вызывающей стороны. Дополнительная таблица имеет оси (z,φ,E).
"""
function linked_modular_cell_thermal(q,step)
    iszero(q.line.shift) && q.dispersion===:causal && hasproperty(step,:cells) ||
        throw(ArgumentError("нужен адаптивный шаг при нуле с причинной дисперсией"))
    (;op,units) = q
    (;nz,ne,nk) = op
    x = step.used
    _modular_validate_state(q,x)
    size(step.data.L)==size(step.data.P)==(nz,nz,ne,nk) ||
        throw(DimensionMismatch("оси средних кинетик"))
    (;nodes,weights) = step.cells.info
    count = length(nodes)
    small = big(ne)*(count*(big(nz)+5)+6big(nz)+8)+64big(nz)
    required = big(q.storage.required_bytes)+sizeof(Float64)*small
    required<=min(q.max_bytes,typemax(Int)) ||
        throw(ArgumentError("тепловая проверка требует $required байт"))
    _modular_cell_rule(nodes,weights)
    mass = zeros(nz,count,ne)
    energies = Matrix{Float64}(undef,count,ne)
    dyson = 0.
    for (a,phase) in enumerate(nodes)
        data = linked_modular_cell_phase(q,x,phase)
        dyson = max(dyson,maximum(data.residual))
        _modular_cell_thermal_mass!(view(mass,:,a,:),q,data,weights[a])
        @views energies[a,:] .= op.en .+ phase*op.step
    end
    average = dropdims(sum(mass;dims=2);dims=2)
    stored = _modular_cell_thermal_mass!(zeros(nz,ne),q,step.data,1.)
    mass_relative = norm(average-stored)/max(norm(stored),floatmin(Float64))
    isfinite(dyson) && isfinite(mass_relative) || error("нечисловой повтор спектральной массы")
    function project(axis,A)
        filled = _modular_cell_thermal_fill(axis,A,op.kT,units.target_dimless)
        U,gauss = _field_poisson(q.el,x.U,units.target_dimless,filled.profile)
        all(isfinite,U) || error("нечисловой потенциал тепловой проверки")
        return (;filled...,U,gauss)
    end
    centre = project(op.en,average)
    actual = project(vec(energies),mass)
    profile = actual.profile-centre.profile
    U = actual.U-centre.U
    difference = (;mu=actual.mu-centre.mu,number=actual.number-centre.number,
        profile,profile_l1=sum(abs,profile),U,U_max=norm(U,Inf))
    replay = (;mass_relative,dyson,count,required_bytes=Int(required))
    return (;centre,nodes=actual,difference,replay)
end
