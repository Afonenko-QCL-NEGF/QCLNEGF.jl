export linked_modular_anderson_plan

"""
    linked_modular_anderson_plan(nz,ne,nk,history,steps,anderson)

Дополнительная память совместной истории `:joint` либо `:joint_floor`
поверх бюджета `linked_modular_plan`. Возвращает также верхнюю оценку
объёма журнала одной копии в TOML. На свободных шагах коэффициенты
не вычисляются. Учитывается полное хранение обеих кинетик, даже если
подготовка допускает компактную диагональ.
"""
function linked_modular_anderson_plan(nz::Int,ne::Int,nk::Int,history::Int,steps::Int,anderson::Symbol)
    nz>0 && ne>0 && nk>0 && 2<=history<=24 && 0<=steps<=1049 &&
        anderson in (:joint,:joint_floor) || throw(ArgumentError("неверный план совместной истории"))
    h,z,k = history,big(nz),big(nk)
    matrix = 16z*z*ne*k
    packed = 16*(3*(z*(z+1)÷2)*ne*k+z)
    # Буферы residual и trial переиспользуются при сдвиге окна.
    # Штатный план уже зарезервировал четыре матрицы на один шаг.
    buffers = max(0,(2h+1)*packed-4h*matrix)
    small = 8*(12h^2+2z*h+24h+k+z*z+8z)+2^17
    log = steps*(2048+64*(4h+2z+16))
    extra = buffers+small+3log
    extra<=typemax(Int) || throw(ArgumentError("слишком большой план совместной истории"))
    return (;method=anderson,history,steps,extra_bytes=Int(extra),log_bytes=Int(log))
end

function _modular_history_admission(q,steps,method,cell,radial)
    method===:fixed && return nothing
    (;nz,ne,nk) = q.op
    budget = linked_modular_anderson_plan(nz,ne,nk,q.storage.history,steps,method)
    needed = big(q.storage.required_bytes)+budget.extra_bytes
    isnothing(cell) || (needed+=cell.extra_bytes)
    isnothing(radial) || (needed+=radial.extra_bytes)
    needed<=q.max_bytes || throw(ArgumentError("недостаточно памяти для совместной истории"))
    return budget
end

# Дефект профиля после той же подстановки Пуассона, что задаёт y.U.
# То, что не вошло в нуль-моду оператора Пуассона, видно также в числе.
# Оба остатка выражены в долях N₀, дополнительного множителя N₀ нет.
function _modular_history_defects(q,x,y,profile,m)
    (;profiles,grids,scales) = q.el
    L = RefOps.build_poisson_matrix(profiles,grids)
    input = (profiles.Nᴰ+(L*x.U)/scales.λ_P).*grids.wˣ/q.units.target_dimless
    return (;dU=y.U-x.U,profile=profile-input,number=get(m,:before,m.I)-1.)
end
