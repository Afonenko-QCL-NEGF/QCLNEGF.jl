function _modular_band_cell(H,nz,j)
    rows = (j-1)*nz+1:j*nz
    return SymTridiagonal(H.dv[rows],H.ev[first(rows):last(rows)-1])
end

function _modular_band_operators(space,energy,H0,sigma,n,p,frame,balance)
    (;nz,periods,plan) = space
    iszero(plan.modes) &&
        return _modular_coordinate_operators(space,energy,H0,sigma,n,p,frame,balance)
    (;block) = plan
    H = _modular_band_empty(plan)
    Σ = _modular_band_empty(plan)
    N = isnothing(n) ? nothing : _modular_band_empty(plan)
    P = isnothing(p) ? nothing : _modular_band_empty(plan)
    sources = isnothing(n) ? ((Σ,sigma),) : ((Σ,sigma),(N,n),(P,p))
    for j in 1:periods
        cols,R = _modular_band_rows(space,j)
        h = _modular_band_cell(H0,nz,j)
        _modular_band_add!(H,block,cols,cols,R'*(h*R))
        if j<periods
            right,T = _modular_band_rows(space,j+1)
            seam = space.geometry.hop .* (R[end:end,:]'*T[1:1,:])
            _modular_band_add!(H,block,cols,right,seam)
            _modular_band_add!(H,block,right,cols,seam')
        end
        Q = isnothing(frame) ? R : frame'*R
        for (target,source) in sources
            B = view(source,:,:,j)
            iszero(B) && continue
            _modular_band_add!(target,block,cols,cols,Q'*(B*Q))
        end
    end
    return (;energy,S=space.metric,H,Σ,N,P,balance)
end

# Полосы слева и справа вычислены независимо, поэтому эрмитизуем
# после извлечения обоих направлений. У запаздывающей части этого нет.
function _modular_band_kinetic(space,chosen,key,a,b)
    M = _modular_band_slice(space,chosen,key,a,b)
    T = a==b ? M : _modular_band_slice(space,chosen,key,b,a)
    return (M+T')/2
end

function _modular_band_population(space,chosen,key,j,cols,R)
    (;geometry,nz) = space
    local_block = _modular_kinetic_return(R,_modular_band_kinetic(space,chosen,key,cols,cols))
    density = real.(diag(local_block))
    flow = zeros(nz+1)
    flow[2:end-1] .= imag.(diag(local_block,1))
    # Через один срез проходят пары из соседних физических периодов.
    # Их совместная опора по центрам занимает не более двух блоков.
    for side in (-1,1)
        next = j+side
        next in 1:space.periods || continue
        remote,T = _modular_band_rows(space,next)
        a,b,left,right = side<0 ? (remote,cols,T,R) : (cols,remote,R,T)
        K = _modular_band_kinetic(space,chosen,key,a,b)
        value = _modular_kinetic_seam(view(left,nz:nz,:),K,view(right,1:1,:))
        flow[side<0 ? 1 : nz+1] = side*geometry.hop*value
    end
    return (;local_block,density,flow)
end

function _modular_band_output(space,m,ops,H0,chosen,voltage,residual,positive=nothing)
    (;nz,offsets,geometry) = space
    j = m-first(offsets)+1
    coordinate = ops isa _ModularBandCoordinates
    cols,R = coordinate ? (nothing,nothing) : _modular_band_rows(space,j)
    expand(key) = coordinate ? getproperty(chosen.diag[j],key) :
        R*_modular_band_slice(space,chosen,key,cols,cols)*R'
    G = expand(:b)
    all(isfinite,G) || error("нечисловая развёртка полосной резольвенты")
    anti = diag(G,1)-diag(G,-1)
    amplitude_fallback = isnothing(positive) ? nothing : positive.fallback
    data = (;offset=m,energy=ops.energy+m*voltage,G,anti,residual)
    methods = (;band_method=chosen.method,band_fallback=chosen.fallback,amplitude_fallback)
    if isnothing(ops.N)
        return (;data...,L=nothing,P=nothing,A=nothing,density=nothing,density_p=nothing,
            flow=nothing,flow_p=nothing,current=nothing,jump=nothing,balance=nothing,
            jump_relative=nothing,jump_mixed=nothing,methods...)
    end
    function population(key)
        coordinate && return _modular_coordinate_population(space,chosen,key,j)
        isnothing(positive) || return _modular_positive_population(positive,key,j)
        return _modular_band_population(space,chosen,key,j,cols,R)
    end
    occupied = population(:n)
    empty = population(:p)
    L,P = occupied.local_block,empty.local_block
    A = im .* (G-G')
    jumps = _modular_spectral_jump(A,L,P)
    (;density,flow) = occupied
    current = 2 .* [-flow[1];geometry.links .* flow[2:end-1];flow[end]]
    all(isfinite,current) && all(isfinite,jumps) || error("нечисловые ток или скачок")
    balance = if !ops.balance
        nothing
    elseif coordinate
        _modular_coordinate_balance(ops,chosen,j,current,L,flow)
    else
        # Вычисляем физическую часть непосредственно из H и блока L,
        # включая швы. Проецированная часть взята из строк 1 и 2 системы.
        physical = 2 .* imag.(diag(_modular_band_cell(H0,nz,j)*L))
        physical[1] -= 2flow[1]
        physical[end] -= 2flow[end]
        collision = 2 .* imag.(diag(expand(:c)))
        excluded = physical - 2 .* imag.(diag(expand(:d)))
        _modular_continuity(current,collision,excluded)
    end
    return (;data...,L,P,A,density,density_p=empty.density,flow,flow_p=empty.flow,current,
        jumps.jump,balance,jumps.jump_relative,jumps.jump_mixed,methods...)
end

"""
    linked_modular_band_resolvent(space,k,energy,U,voltage,sigma,n=nothing,p=nothing;
                                  frame=nothing,centres=nothing,balance=false)

Один класс сдвинутых энергий с общими физическими торцами. Входы и выходы
имеют соглашения [`linked_modular_resolvent`](@ref). Передайте пространство
из [`linked_modular_band_space`](@ref). Укажите блоки во всех периодах,
включая запас до торцов. При `centres=space.offsets` возвращаются все периоды
в порядке возрастания координаты при любом знаке напряжения.

Решается система E S − R†(H+Σ)R при S=R†R. Сохраняются диагональ и две
соседние полосы обратной блочной системы. Отсечки связей внутри заданной
опоры R нет. Поле `residual` измеряет максимальную нормированную ошибку
диагональных блоков тождества B G=I и доступных строк на швах (в БДД
обе границы каждого периода, в Ванье обе внешние блочные строки).
При опасном росте обратного блока, потере точности кинетик или невязке выше 10⁻⁸
вместо исключения периодов (`band_method=:schur`) выполняется прямое
полосное LU с перестановками строк на том же окне (`:pivoted`).
`band_fallback` хранит причину, номер блока при проблеме исключения
и исходную невязку при отказе проверки BG. Без перехода поле равно `nothing`.

В раме Ванье для неотрицательных диагональных инжекций в физических
координатах L и P складываются через амплитуды источников. Рекурсия
вычисляет один и тот же шов для обоих направлений. Два независимых
выражения баланса по выбранным блокам по-прежнему проверяют результат.
Причину перехода на прямой расчёт амплитуд при проблеме на любой
из двух полуцепей показывает `amplitude_fallback`.
"""
function linked_modular_band_resolvent(space,k,energy,U,voltage,sigma,n=nothing,p=nothing;
        frame=nothing,centres=nothing,balance::Bool=false)
    hasproperty(space,:metric) && hasproperty(space,:kernel) ||
        throw(ArgumentError("нужна пространственная опора полосного решения"))
    energy isa Number && isfinite(energy) && imag(energy)>=0 ||
        throw(ArgumentError("энергия должна лежать на оси или в верхней полуплоскости"))
    isnothing(n)==isnothing(p) && (isnothing(n) || isreal(energy)) ||
        throw(ArgumentError("на действительной оси нужны обе инжекции или ни одной"))
    balance && isnothing(n) && throw(ArgumentError("для баланса нужны обе инжекции"))
    if !isnothing(centres)
        centres isa AbstractVector{Int} && !isempty(centres) &&
            length(centres)<=space.periods && all(in(space.offsets),centres) &&
            allunique(centres) || throw(ArgumentError("неверные центры открытой цепи"))
    end
    r = _modular_source_rank(space,frame)
    _modular_check_blocks(space,sigma,r)
    if !isnothing(n)
        _modular_check_blocks(space,n,r;injection=true)
        _modular_check_blocks(space,p,r;injection=true)
    end
    H = _modular_open_hamiltonian(space,k,U,voltage)
    all(m->isfinite(energy+m*voltage),space.offsets) ||
        throw(ArgumentError("переполнение энергии класса"))
    ops = _modular_band_operators(space,energy,H,sigma,n,p,frame,balance)
    chosen = _modular_band_selected(ops)
    residual = chosen.residual
    positive = !iszero(space.plan.modes) && _modular_positive_sources(n,p,frame) ?
        _modular_band_positive(space,ops,chosen,n,p,frame) : nothing
    output(m) = _modular_band_output(space,m,ops,H,chosen,voltage,residual,positive)
    return isnothing(centres) ? output(0) : map(output,centres)
end
