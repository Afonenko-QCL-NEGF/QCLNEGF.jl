export linked_modular_phase_start

# При переносе фаз партнёры сохраняют одинаковый остаток по s.
# Проверяем все оболочки, включая нулевые ковариации, которые в
# сокращённом списке активных сдвигов op.shifts не видны.
function _modular_phase_transfers(q,s)
    (;op,model) = q
    (;nz,ne,nk) = op
    options = _modular_choice(model,nk).options
    channels = options.lo ? [:LO,:acoustic] : [:acoustic]
    model.impurity && push!(channels,:impurity)
    model.ifr && push!(channels,:IFR)
    model.alloy && push!(channels,:alloy)
    s isa Int && s>0 && op.channels==Tuple(channels)==Tuple(t.channel for t in op.terms) &&
        op.covariance===:diagonal && op.la===model.la &&
        op.lo_groups==options.lo_groups && op.other_groups==options.other_groups &&
        (options.lo ? 0<op.stride<ne && op.stride%s==0 : iszero(op.stride)) ||
        throw(ArgumentError("не совпали профиль фаз, каналы, группы колец или передача LO"))
    active = Int[]
    for t in op.terms
        lo = t.channel===:LO
        la = t.channel===:acoustic
        nr = lo ? op.lo_groups : t.channel===:impurity ?
            get(options,:impurity_groups,op.other_groups) : op.other_groups
        rings = _ModularRings(op.wk,nr)
        m = length(t.shifts)
        m>0 && m==length(t.emission)==length(t.absorption) &&
            (!la || m==length(op.la_opened_pairs)) &&
            t.rings.blocks==rings.blocks && t.rings.group==rings.group &&
            t.rings.relative==rings.relative && isnothing(t.probes) &&
            size(t.covariance)==(nz,1,m,_modular_pairs(nr)) ||
            throw(ArgumentError("изменились кольца или форма ядра $(t.channel)"))
        paired = la && op.la===:inelastic_paired
        (paired || m==1) && m<=ne÷s ||
            throw(ArgumentError("изменилось число оболочек $(t.channel)"))
        for j in 1:m
            shift = lo ? op.stride : paired ? (j-1)*s : 0
            t.shifts[j]==shift && 0<=t.emission[j]<Inf && 0<=t.absorption[j]<Inf ||
                throw(ArgumentError("сдвиг или вес $(t.channel) не соответствует фазам"))
            iszero(view(t.covariance,:,:,j,:)) || push!(active,shift)
        end
    end
    sort!(unique!(active))
    shifts = isempty(active) ? [0] : active
    op.shifts==active && q.groups==_field_energy_groups(ne,q.line.shift,shifts,trues(length(shifts))) ||
        throw(ArgumentError("изменены активные передачи или группы фаз"))
    return nothing
end

# Общая проверка как для нового старта, так и для измерения произведений.
function _modular_phase_start_axes(q)
    (;op,line,storage,units) = q
    (;nz,ne,nk) = op
    hasproperty(q,:offgrid) && _modular_diagonal_profile(q.model) &&
        line.backend===:band && q.dispersion===:causal && !iszero(line.shift) ||
        throw(ArgumentError("нужны полевые подцентры M3…M8 или S с причинным продолжением и полосной БДД"))
    a = q.offgrid
    s = a.factor
    s isa Int && s in 3:2:15 && a.ne==ne÷s && ne%s==0 && -a.ne<a.shift<a.ne &&
        a.classes==abs(a.shift) && line.d==s*a.classes>0 && line.shift==s*a.shift &&
        0<op.step==a.step/s<Inf && isfinite(line.voltage) &&
        line.h>=1 && q.pad==big(line.h)*line.d==s*big(a.pad) &&
        line.counts==unique([fld(ne,line.d),cld(ne,line.d)]) &&
        length(line.counts)==length(line.spaces) &&
        all(b->hasproperty(b,:metric) && iszero(b.plan.modes),line.spaces) ||
        throw(ArgumentError("нарушены подцентры, ориентация поля или физические торцы"))
    plan = linked_modular_phase_plan(nz,ne,nk,s)
    required = big(storage.required_bytes)+plan.extra_bytes
    0<storage.matrix==16big(nz)^2*ne*nk==s*big(a.matrix) &&
        storage.required_bytes>=storage.matrix && q.workers>0 && required<=q.max_bytes ||
        throw(ArgumentError("нужен согласованный план точки и фаз на $required байт"))
    (;grids,profiles) = q.el
    length(op.x)==length(op.widths)==length(profiles.Nᴰ)==nz &&
        length(op.radii)==length(op.wk)==nk && all(w->0<w<Inf,op.wk) &&
        isfinite(sum(op.wk)) && all(t->0<=t<Inf,op.radii) &&
        all(k->op.radii[k]>op.radii[k-1],2:nk) && 0<op.kT<Inf &&
        all(t->0<t<Inf,units) &&
        isapprox(dot(op.widths,profiles.Nᴰ),units.target_dimless;rtol=128eps(Float64)*nz) &&
        length(op.en)==length(grids.wᴱ)==length(grids.trusted_energy)==ne &&
        all(==(op.step),grids.wᴱ) &&
        all(e->grids.trusted_energy[e]==grids.trusted_energy[(cld(e,s)-1)*s+1],1:ne) ||
        throw(ArgumentError("изменена физическая мера осей или граница доверенных энергий"))
    _modular_fill_start_axes(q)
    _modular_offgrid_check(view(op.en,s÷2+1:s:ne),a.step,s,op.en)
    _modular_field_strips(line)
    _modular_phase_transfers(q,s)
    return s
end

# Неусреднённые массивы копируются целиком, включая знаки нулей.
# Для среднего используется порядок фаз измерителя мощности.
function _modular_phase_copy(A,diagonal,s,average)
    nz,ne,nk = size(diagonal)
    out = Array{ComplexF64}(undef,nz,nz,ne,nk)
    average || return copyto!(out,A)
    means = _modular_phase_average(diagonal,s)
    fill!(out,0.)
    for k in 1:nk,e in 1:ne,i in 1:nz
        out[i,i,e,k] = means[i,cld(e,s),k]
    end
    return out
end

# Множитель ΔE/s одинаков и положителен. Сверяем интеграл на каждой
# пространственной диагонали каждого кольца до суммирования по осям.
# Для Γ суммируем именно попарные n+p, без построения полной матрицы.
function _modular_phase_change(before,after,wk,s)
    nz,ne,nk = size(before)
    a = b = d = 0.
    for k in 1:nk,e in 1:ne,i in 1:nz
        x,y = before[i,e,k],after[i,e,k]
        0<=x<Inf && 0<=y<Inf ||
            throw(ArgumentError("неверная инжекция или ширина при переносе фазы"))
        a += wk[k]*abs2(x)
        b += wk[k]*abs2(y)
        d += wk[k]*abs2(x-y)
    end
    all(isfinite,(a,b,d)) || throw(ArgumentError("переполнение нормы переноса фаз"))
    for k in 1:nk,e in 1:s:ne,i in 1:nz
        u = v = 0.
        for j in e:e+s-1
            u += before[i,j,k]
            v += after[i,j,k]
        end
        isfinite(u) && isfinite(v) &&
            abs(u-v)<=8s*eps(Float64)*max(u,v,floatmin(Float64)) ||
            throw(ArgumentError("изменился интеграл по подцентрам в ячейке ($(cld(e,s)),$k,$i)"))
    end
    return sqrt(d/max(a,b,floatmin(Float64)))
end

"""
    linked_modular_phase_start(q,x;mode::Symbol)

Подготовить независимое состояние для прямого полевого шага БДД M3…M8 или S
на подцентрах задачи `linked_modular_offgrid`. На входе полные свежие
инжекции предка (z,z,E,k), его обновлённый U и прежний μ. Порядок
подцентров и принадлежность исходных файлов проверяет вызывающая сторона.

`:resolved` копирует обе инжекции. Режимы `:mean_n`, `:mean_p` заменяют
соответствующую инжекцию её средним в каждой исходной ячейке, `:mean`
усредняет обе. Ширина Γ меняется вместе с парой. Запаздывающая Σ,
включая дисперсию за краями окна, строится заново в `linked_modular_step`.
U и μ сохраняются без коррекции числа.

Возвращает `(;state,changes)`. Поля `n,p,width` в `changes` измеряют
относительное изменение n, p, n+p в норме Фробениуса с весами колец.
В знаменателе берётся большая из норм до и после замены, с нижним
пределом `sqrt(floatmin(Float64))`.
"""
function linked_modular_phase_start(q,x;mode::Symbol)
    mode in (:resolved,:mean,:mean_n,:mean_p) ||
        throw(ArgumentError("неизвестный режим переноса фаз"))
    s = _modular_phase_start_axes(q)
    _modular_validate_state(q,x)
    Base.require_one_based_indexing(x.U)
    a = _modular_compact(q,x)
    n = _modular_phase_copy(x.n,a.n,s,mode in (:mean,:mean_n))
    p = _modular_phase_copy(x.p,a.p,s,mode in (:mean,:mean_p))
    U = copyto!(Vector{Float64}(undef,q.op.nz),x.U)
    state = (;n,p,U,x.mu)
    b = _modular_compact(q,state)
    change(u,v) = _modular_phase_change(u,v,q.op.wk,s)
    changes = (;n=change(a.n,b.n),p=change(a.p,b.p),width=change(a.n+a.p,b.n+b.p))
    return (;state,changes)
end
