export linked_modular_exchange_plan, linked_modular_exchange_start

"""
    linked_modular_exchange_plan(nz,ne,nk)

Дополнительная память и диск в байтах для однократного обмена заполнений.
Размеры осей относятся ко всем подцентрам. Учитываются четыре полные
матрицы (две кинетики и рабочая пара), копия потенциала и служебная запись.
"""
function linked_modular_exchange_plan(nz::Int,ne::Int,nk::Int)
    min(nz,ne,nk)>0 || throw(ArgumentError("неверные размеры осей обмена"))
    matrix = sizeof(ComplexF64)*big(nz)^2*ne*nk
    extra = 4matrix+2^20+512big(nz)+32big(ne)
    disk = 4matrix+2^16
    max(extra,disk)<=typemax(Int) || throw(ArgumentError("переполнение плана обмена"))
    return (;version=1,extra_bytes=Int(extra),disk_bytes=Int(disk))
end

# При повторном чтении достаточна только мера, если сам оператор и
# происхождение четырёх массивов отдельно сверены вызывающей стороной.
# Неполная рабочая задача не должна проходить как такая сокращённая запись.
function _modular_exchange_axes(q)
    q isa NamedTuple && hasproperty(q,:op) && hasproperty(q,:units) ||
        throw(ArgumentError("для обмена нужны оси и единицы"))
    (;op,units) = q
    axes = (:nz,:ne,:nk,:wk,:step)
    all(k->hasproperty(op,k),axes) && units isa NamedTuple &&
        hasproperty(units,:spin) && hasproperty(units,:target_dimless) ||
        throw(ArgumentError("неполная мера заряда"))
    (;nz,ne,nk) = op
    nz isa Int && ne isa Int && nk isa Int && op.wk isa AbstractVector{Float64} &&
        length(op.wk)==nk && all(w->0<w<Inf,op.wk) && isfinite(sum(op.wk)) &&
        all(t->t isa Float64 && 0<t<Inf,(op.step,units.spin,units.target_dimless)) ||
        throw(ArgumentError("нарушены веса, шаг, спин или донорный лист"))
    Base.require_one_based_indexing(op.wk)
    plan = linked_modular_exchange_plan(nz,ne,nk)
    if op isa NamedTuple
        length(q)==2 && length(op)==length(axes) && length(units)==2 ||
            throw(ArgumentError("неверная сокращённая запись меры заряда"))
        return nothing
    end
    op isa LinkedModularKernels && all(k->hasproperty(q,k),(:line,:model,:radial,
        :offgrid,:storage,:el,:workers,:pad,:dispersion,:groups,:max_bytes,:la_plan,
        :la_audit,:la_pairs)) && get(q,:la_sampling,nothing)===:resolved &&
        _modular_la_profile(q.model) && q.storage.history===0 && !iszero(q.line.shift) ||
        throw(ArgumentError("нужны полевые подцентры БДД M5…M8 или S с уточнённой LA без истории"))
    old = q.offgrid
    s = old.factor
    s isa Int && s in (3,5) && big(old.ne)*s==ne && -old.ne<old.shift<old.ne &&
        big(old.shift)*s==q.line.shift &&
        old.classes==abs(old.shift) && big(old.pad)*s==q.pad && iszero(op.stride%s) &&
        all(==(op.step),q.el.grids.wᴱ) ||
        throw(ArgumentError("подцентры, поле или перенос LO не совпали с исходными"))
    c = length(q.la_audit.original.la_opened_pairs)-1
    f = length(op.la_opened_pairs)-1
    cost = _modular_resolved_cost(op,old,q.storage,c,f,q.max_bytes)
    q.la_plan==cost || throw(ArgumentError("неверный план уточнённой LA"))
    total = big(q.storage.required_bytes)+cost.extra_bytes+plan.extra_bytes
    total<=q.max_bytes || throw(ArgumentError("для обмена заполнений нужно $total байт"))
    _modular_resolved_axis(q)
    _modular_offgrid_check(view(op.en,s÷2+1:s:ne),old.step,s,op.en)
    _modular_phase_transfers(q,1)
    isequal(q.la_audit.fine,_modular_resolved_snapshot(op)) ||
        throw(ArgumentError("изменилось ядро на подцентрах LA"))
    return nothing
end

# Сохраняем меньшую инжекцию как сумму двух неотрицательных слагаемых.
# Если после восстановления большей их сумма округлилась мимо Γ,
# восстанавливаем из неё меньшую. U не меняется.
@inline function _modular_exchange_pair(x,y,a,b)
    g = x+y
    x>=0 && y>=0 && isfinite(g) ||
        throw(ArgumentError("нужна конечная неотрицательная пара и конечная ширина"))
    iszero(g) && return (x,y)
    l = (1-a)*x+b*y
    r = (1-b)*y+a*x
    if l<=r
        r = g-l
        l+r==g || (l = g-r)
    else
        l = g-r
        l+r==g || (r = g-l)
    end
    l>=0 && r>=0 && l+r==g || throw(ArgumentError("невозможно точно сохранить Γ"))
    return l,r
end

# Фробениус без весов. Масштаб одинаков в трёх суммах одной линии,
# порядок обхода совпадает при воспроизведении на другой площадке.
function _modular_exchange_delta(before,after,scale)
    iszero(scale) && return 0.
    a = b = d = 0.
    for k in axes(before,4), e in axes(before,3), i in axes(before,1)
        x,y = real(before[i,i,e,k]),real(after[i,i,e,k])
        a += abs2(x/scale)
        b += abs2(y/scale)
        d += abs2((x-y)/scale)
    end
    return sqrt(d/max(a,b))
end

"""
    linked_modular_exchange_start(q,x,L,P;fraction)

Второй вход полевой БДД M5…M8 или S по одной опоре. Передайте её
использованное состояние `x` с диагональными инжекциями в E₀ и обе
полные кинетики `L,P` на одной мере (z,z,E,k). Рабочая задача получена
через `linked_modular_resolved_la` на 3 или 5 подцентрах без истории.

N и H — листовые числа двух кинетик в единицах донорного листа.
Для 0 < f = `fraction` < 1 берём a = f H/(N+H), b = f N/(N+H).
Пара ((1−a)n+b p, (1−b)p+a n) сохраняет Γ, U и μ. При общих операторе
и квадратуре отклик линеен, (1−a)N+b H = N. Это сохраняет исходное
число даже при N ≠ 1. Равенство меры и результата на следующем шаге
следует проверять отдельно. По слою и по грани равенство не требуется.

Возвращает `(;state,report)` с независимым состоянием и числами
`fraction,number,holes,a,b,delta_n,delta_p`. Последние два поля —
нормы Фробениуса изменения, делённые на большую из норм до и после
для каждой линии. Обе должны превышать 128 ε машинной точности,
чтобы отличить второй старт от одного округления.

Для повтора по проверенным файлам разрешён сокращённый аргумент
`q=(;op=(;nz,ne,nk,wk,step),units=(;spin,target_dimless))`.
Подлинность опоры, её режим и меру шага проверяет вызывающая сторона.
"""
function linked_modular_exchange_start(q,x,L,P;fraction)
    fraction isa Float64 && 0<fraction<1 ||
        throw(ArgumentError("доля обмена должна быть Float64 строго между 0 и 1"))
    _modular_exchange_axes(q)
    _modular_validate_state(q,x)
    Base.require_one_based_indexing(x.n,x.p,x.U)
    for X in (L,P)
        X isa AbstractArray{ComplexF64,4} ||
            throw(ArgumentError("нужны полные физические матрицы L и P"))
        _modular_occupation(q.op,X)
    end
    number = sum(_modular_charge(q,L))
    holes = sum(_modular_charge(q,P))
    total = number+holes
    number>0 && holes>0 && isfinite(total) ||
        throw(ArgumentError("нужны конечные положительные листовые числа обеих кинетик"))
    a,b = fraction*(holes/total),fraction*(number/total)
    a>0 && b>0 || throw(ArgumentError("непредставимые доли обмена"))
    (;nz,ne,nk) = q.op
    n = copyto!(Array{ComplexF64}(undef,nz,nz,ne,nk),x.n)
    p = copyto!(similar(n),x.p)
    sn = sp = 0.
    for k in 1:nk, e in 1:ne, j in 1:nz, i in 1:nz
        u,v = n[i,j,e,k],p[i,j,e,k]
        if i!=j
            iszero(u) && iszero(v) || throw(ArgumentError("инжекции должны быть диагональными"))
            continue
        end
        isreal(u) && isreal(v) || throw(ArgumentError("нужны вещественные диагонали инжекций"))
        l,r = _modular_exchange_pair(real(u),real(v),a,b)
        n[i,i,e,k] = complex(l,imag(u))
        p[i,i,e,k] = complex(r,imag(v))
        sn = max(sn,real(u),l)
        sp = max(sp,real(v),r)
    end
    delta_n = _modular_exchange_delta(x.n,n,sn)
    delta_p = _modular_exchange_delta(x.p,p,sp)
    min(delta_n,delta_p)>128eps(Float64) ||
        throw(ArgumentError("обмен не различим по обеим инжекциям"))
    state = (;n,p,U=copyto!(Vector{Float64}(undef,nz),x.U),x.mu)
    report = (;fraction,number,holes,a,b,delta_n,delta_p)
    return (;state,report)
end
