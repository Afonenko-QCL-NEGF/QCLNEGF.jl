export linked_modular_cell_phase

# Действительный коэффициент лага d равен
# log|(d+φ+1/2)/(d+φ−1/2)|/(2π). При φ ≠ 0 оба знака d нужны
# независимо. Сначала считаем малые расстояния до граней ячейки,
# чтобы не потерять их при сложении с целым индексом.
function _modular_cell_kernel!(kernel,radius,phase)
    count = length(kernel)
    a,b = .5+phase,.5-phase
    kernel[1] = copysign(log1p(2abs(phase)/min(a,b))/(2π),phase)
    for d in 1:radius
        kernel[d+1] = log1p(inv((d-1)+a))/(2π)
        kernel[count-d+1] = -log1p(inv((d-1)+b))/(2π)
    end
    return kernel
end

function _modular_cell_offset(q,phase)
    t = _matsubara_real_input(phase)
    abs(t)<.5 && (iszero(phase) || !iszero(t)) ||
        throw(ArgumentError("нужна представимая фаза строго внутри ячейки"))
    (;op,line,pad,dispersion) = q
    line.N==line.M==op.ne && line.nz==op.nz && line.nk==op.nk &&
        iszero(line.margin) && line.z==op.en && line.step==op.step &&
        line.voltage==line.shift*op.step && dispersion in (:causal,:truncated) &&
        pad==(dispersion===:causal ? line.h*abs(line.shift) : 0) ||
        throw(ArgumentError("фаза требует общих центров, шага поля и полосы дисперсии"))
    # У всех колец и обоих электронных откликов одна сдвинутая ось.
    # Ядро БПФ, полоса Σ и рабочие массивы имеют прежние размеры.
    extra = iszero(t) ? 0 : sizeof(Float64)*op.ne
    big(q.storage.required_bytes)+extra<=q.max_bytes ||
        throw(ArgumentError("недостаточно памяти для отклика внутри ячейки"))
    return t
end

# Меняется только абсолютная энергия в электронной задаче. Исходные
# грани для интеграла по Γ, шаг поля и индексы переходов не сдвигаются.
function _modular_cell_problem(q,phase)
    t = _modular_cell_offset(q,phase)
    return iszero(t) ? q : _modular_offset_problem(q,t)
end

"""
    linked_modular_cell_phase(q,x,phase; balance=false)

Электронный отклик в точках Eᵢ + φ ΔE для общей фазы |φ| < 1/2.
На всём интервале ячейки инжекции `x.n,x.p` равны исходным полным
матрицам (z,z,E,k) в E₀, в том числе при нулевом поле. Тепловую связь
проверяют по центрам ячеек. Вещественная часть Σᴿ в операторном смысле
получена точным интегралом кусочно-постоянной Γ = n+p. Во внешней полосе
сохраняется дисперсия согласно `q.pad`. Искусственной ширины нет.

Возвращаются те же поля, что у `linked_modular_green`, без интегрирования
по фазам, рассеяния или решения Пуассона. Нулевая фаза вызывает исходный
путь. Для ненулевой фазы сверх основного плана нужны 8 ne байт на ось.
Сохранённые ответы остальных фаз учитывает вызывающая сторона.
"""
function linked_modular_cell_phase(q,x,phase;balance::Bool=false)
    t = _modular_cell_offset(q,phase)
    iszero(t) && return _modular_response(q,x;balance)
    _modular_validate_state(q,x)
    shifted = _modular_offset_problem(q,t)
    sigma = _modular_sigma(x.n,x.p;q.pad,q.workers,phase=t,
        max_bytes=q.max_bytes-sizeof(shifted.line.z))
    return linked_modular_green(shifted.line,x.U,sigma,x.n,x.p;balance)
end

function _modular_cell_compact(q,x)
    (;nz,ne,nk) = q.op
    q.model.representation===:bdd_coordinates && q.line.backend===:band &&
        q.op.covariance===:diagonal &&
        all(t->isnothing(t.probes) && size(t.covariance,2)==1,q.op.terms) ||
        throw(ArgumentError("для компактной фазы нужна полосная БДД с диагональными ядрами"))
    x isa NamedTuple && hasproperty(x,:n) && hasproperty(x,:p) &&
        x.n isa _ModularDiagonalArray && x.p isa _ModularDiagonalArray &&
        size(x.n)==size(x.p)==(nz,ne,nk) ||
        throw(ArgumentError("нужны компактные диагонали n,p на осях (z,E,k)"))
    return nothing
end

function _modular_cell_diagonal_sigma(q,x,phase)
    t = _modular_cell_offset(q,phase)
    _modular_cell_compact(q,x)
    iszero(t) && return _modular_prepare_sigma(q,x)
    return _modular_diagonal_sigma(x.n,x.p;q.pad,q.workers,phase=t,
        max_bytes=q.max_bytes-sizeof(Float64)*q.op.ne)
end

# Для второго направления коррекции числа передают готовую Σ от
# исходной Γ на той же фазе и вспомогательные n,p в составе x.
function _modular_cell_diagonal(q,x,phase;sigma=nothing)
    shifted = _modular_cell_problem(q,phase)
    if isnothing(sigma)
        sigma = _modular_cell_diagonal_sigma(q,x,phase)
    else
        _modular_cell_compact(q,x)
    end
    return _modular_prepare_green(shifted,sigma,x.n,x.p,x.U)
end
