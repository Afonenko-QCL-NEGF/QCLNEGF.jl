export linked_modular_fill_group, linked_modular_fill_group_bytes

"""
    linked_modular_fill_group_bytes(nz,ne,nk)

Дополнительные байты сверх плана точки для одного знака. Размеры
фактической сетки, включая подузлы. Рабочая пара, вспомогательная пара
диагоналей, граф и журнал хранятся кроме одного полного выходного состояния.
Обычная подстановка уже учитывает Σ, разрешение цепи и его результат.
"""
function linked_modular_fill_group_bytes(nz::Int,ne::Int,nk::Int)
    state = _modular_fill_start_bytes(nz,ne,nk)
    # У M3…M8 не более ne оболочек LA, по одной у остальных каналов.
    # Лес содержит ne*nk индексов, каждый вектор групп не длиннее ne.
    bytes = state+8big(ne)*(4big(nz)*nk+nk+96)+1024
    bytes<=typemax(Int) || throw(ArgumentError("переполнение плана группового старта"))
    return Int(bytes)
end

function _modular_fill_group_labels(q,a,b)
    (;op,line,units) = q
    (;grids,profiles) = q.el
    q.model.id in (:M3,:M4,:M5,:M6,:M7,:M8) &&
        q.model==linked_modular_model(q.model.id) &&
        q.dispersion===:causal && q.pad==line.h*abs(line.shift) &&
        all(x->isfinite(x) && x>0,units) && all(x->isfinite(x) && x>0,op.wk) &&
        isapprox(dot(grids.wˣ,profiles.Nᴰ),units.target_dimless;rtol=128eps(Float64)*op.nz) ||
        throw(ArgumentError("нужны M3…M8, причинная полоса и исходная мера заряда"))
    if iszero(line.shift)
        # У общего полевого старта нуль запрещён. Здесь он нужен для
        # независимой проверки возмущения готового теплового состояния.
        faces = [0.;cumsum(op.widths)]
        op.x==grids.x && op.widths==grids.wˣ && op.radii==grids.κ &&
            op.wk==grids.wᵏ && op.en==grids.ε &&
            all(s->s.geometry.widths==op.widths && s.geometry.faces==faces,line.spaces) ||
            throw(ArgumentError("изменены грани или оси теплового контроля"))
    else
        _modular_fill_start_axes(q)
    end
    graph,support = _modular_group_graph(op,line.shift,q.groups)
    graph.plan_matches && !graph.rings.split && graph.groups==q.groups.groups &&
        all(t->!t.active || t.mutual,support) ||
        throw(ArgumentError("нужны взаимные переходы и общие метки всех колец"))
    1<=a<=graph.groups && 1<=b<=graph.groups && a!=b ||
        throw(ArgumentError("нужны две разные связанные компоненты энергетического графа"))
    return [_modular_group_at(graph,e) for e in 1:op.ne]
end

# Прямое число берём в том же порядке, что и у linked_modular_step.
# Дополнительно считаем каждый вклад до объединения энергий в профиль.
function _modular_fill_group_charge(q,labels,L)
    (;op,units) = q
    charge = zeros(q.groups.groups)
    for k in 1:op.nk
        w = units.spin*op.wk[k]*op.step/(2π*units.target_dimless)
        for e in 1:op.ne
            z = 0.
            for i in 1:op.nz
                z += _modular_local(L,i,e,k)
            end
            charge[labels[e]] += w*z
        end
    end
    all(x->isfinite(x) && x>=0,charge) ||
        throw(ArgumentError("неверное заполнение компоненты"))
    return charge
end

function _modular_fill_group_measure(q,labels,x)
    L = _modular_response(q,x;balance=true).L
    I = sum(_modular_charge(q,L))
    bins = _modular_fill_group_charge(q,labels,L)
    isfinite(I) && abs(I-sum(bins))<=1.e-10*max(1.,I) ||
        throw(ArgumentError("не совпали прямое число и сумма по компонентам"))
    return I,bins
end

# Общая опора до выбора знака. Здесь меняются копии источников.
# Положительный amount означает перенос n → p, отрицательный — f p → n.
function _modular_fill_group_base!(q,z,I)
    if iszero(q.line.shift)
        abs(I-1.)<=1.e-10 ||
            throw(ArgumentError("нулевой контроль требует уже нормированной опоры"))
        return 0.,0.
    end
    abs(I-1.)<=1.e-14 && return 0.,0.
    if I>1.
        amount = (I-1.)/I
        for i in eachindex(z.n,z.p)
            z.p[i] += amount*z.n[i]
            z.n[i] /= I
        end
        return amount,0.
    end
    # Считаем отклик на f p на той же Γ, с теми же внешними периодами.
    n,p = zero(z.n),copy(z.p)
    _modular_reoccupy!(q.op,n,p,z.mu)
    S = _modular_prepare_sigma(q,z)
    extra = _modular_prepare_green(q,S,n,p,z.U)
    capacity = sum(_modular_charge(q,extra.L))
    isfinite(capacity) && capacity>0 && 1.0-I<=capacity*(1+1.e-12) ||
        throw(ArgumentError("для общей опоры недостаточно направления f p"))
    add = min(1.,(1.0-I)/capacity)
    for i in eachindex(z.n,z.p)
        z.n[i] += add*n[i]
        z.p[i] = (1-add)*z.p[i]+add*p[i]
    end
    return -add,capacity
end

function _modular_fill_group_width(z,x)
    error = 0.
    for k in axes(z.n,3),e in axes(z.n,2),i in axes(z.n,1)
        original = real(x.n[i,i,e,k])+real(x.p[i,i,e,k])
        a,b = z.n[i,e,k],z.p[i,e,k]
        a>=0 && b>=0 && isfinite(a+b) && isfinite(original) ||
            throw(ArgumentError("нужны конечные неотрицательные диагонали инжекций"))
        error = max(error,abs(a+b-original)/max(original,floatmin(Float64)))
    end
    error<=8eps(Float64) || throw(ArgumentError("при переносе изменилась ширина"))
    return error
end

function _modular_fill_group_direction(q,z,labels)
    R,P = similar(z.n),similar(z.p)
    for i in eachindex(R,P)
        n,p = z.n[i],z.p[i]
        width = n+p
        # Умножаем меньшую кинетику на число ≤ 1. Так даже при доле 1
        # округление не позволяет вычесть больше, чем доступно.
        R[i] = iszero(width) ? 0. : min(n,p)*(max(n,p)/width)
        P[i] = width-R[i]
    end
    S = _modular_prepare_sigma(q,z)
    response = _modular_prepare_green(q,S,R,P,z.U)
    return R,_modular_fill_group_charge(q,labels,response.L)
end

"""
    linked_modular_fill_group(q,x; a::Int,b::Int,sign::Int,fraction::Float64=0.01)

Один из двух стартов на графе фактических переходов M3…M8 в координатной
полосной БДД. `a,b` — разные компоненты от 1, `sign` равен +1, −1 или 0.
В поле сначала одна общая коррекция числа при неизменных Γ,U. При нуле
используется уже нормированная опора без этой коррекции. Знак 0 возвращает
саму опору. Вход и выход — полные матрицы диагональных инжекций в E₀.

Пусть R = n·p/Γ по каждой диагонали, H — отклик числа на R по компонентам.
При 0 < `fraction` ≤ 1 величина t = `fraction`·min(H[a],H[b]) задаёт
перенос в долях донорного листа. При положительном знаке группа a
получает t, группа b теряет t. При отрицательном знаке наоборот.
Во всех случаях прямой отклик с пересчитанной дисперсией проверяется до
рассеяния, Пуассона и смешивания. Коррекции на следующих шагах не задаются.

Результат `(;state,info)` содержит независимое `state=(;n,p,U,mu)`
для `linked_modular_step` и журнал с меткой каждой энергии, исходным
числом, общей опорой и первым прямым откликом. `amount` — доля n → p
или со знаком минус доля f p → n, `capacity` — доступное число из f p
при его использовании. Хранение нескольких знаков учитывается вызывающей
стороной. Для каждого знака нужен один и тот же исходный x.
"""
function linked_modular_fill_group(q,x;a::Int,b::Int,sign::Int,fraction::Float64=0.01)
    sign in (-1,0,1) && 0<fraction<=1 ||
        throw(ArgumentError("нужны знак −1, 0, +1 и доля в (0,1]"))
    _modular_validate_state(q,x)
    Base.require_one_based_indexing(x.U)
    (;nz,ne,nk) = q.op
    extra_bytes = linked_modular_fill_group_bytes(nz,ne,nk)
    need = big(q.storage.required_bytes)+extra_bytes
    need<=q.max_bytes || throw(ArgumentError("для старта по группам нужно $need байт"))
    labels = _modular_fill_group_labels(q,a,b)
    groups = q.groups.groups
    z = _modular_compact(q,x)
    _modular_fill_group_width(z,x)
    I_before,before = _modular_fill_group_measure(q,labels,x)
    amount,capacity = _modular_fill_group_base!(q,z,I_before)
    gamma_error = _modular_fill_group_width(z,x)
    state = _modular_expand((;z...,U=collect(x.U)))
    I_base,base = iszero(amount) ? (I_before,copy(before)) :
        _modular_fill_group_measure(q,labels,state)
    abs(I_base-1.)<=1.e-10 || throw(ArgumentError("не удалось получить нейтральную опору"))

    R,H = _modular_fill_group_direction(q,z,labels)
    t = fraction*min(H[a],H[b])
    t>0 && base[a]+t>base[a] && base[b]+t>base[b] ||
        throw(ArgumentError("неразрешимое изменение заполнения выбранных компонент"))
    if !iszero(sign)
        for e in 1:ne
            g = labels[e]
            g==a || g==b || continue
            weight = (g==a ? sign : -sign)*(t/H[g])
            for k in 1:nk,i in 1:nz
                delta = weight*R[i,e,k]
                z.n[i,e,k] += delta
                z.p[i,e,k] -= delta
                state.n[i,i,e,k] = z.n[i,e,k]
                state.p[i,i,e,k] = z.p[i,e,k]
            end
        end
        gamma_error = max(gamma_error,_modular_fill_group_width(z,x))
    end
    I_start,start = iszero(sign) ? (I_base,copy(base)) :
        _modular_fill_group_measure(q,labels,state)
    group_error = maximum(abs(start[g]-base[g]-(g==a ? sign*t : g==b ? -sign*t : 0.))
        for g in 1:groups)
    abs(I_start-1.)<=1.e-10 && group_error<=1.e-10 &&
        (iszero(sign) || (sign*(start[a]-base[a])>0 && sign*(base[b]-start[b])>0)) ||
        throw(ArgumentError("первый прямой отклик не воспроизвёл перенос между группами"))
    info = (;a,b,sign,fraction,groups,labels,I_before,I_base,I_start,before,base,start,
        H,t,amount,capacity,gamma_error,group_error,extra_bytes)
    return (;state,info)
end
