export linked_modular_phase_overlap, linked_modular_phase_overlap_plan

# Строим ядро на реальных интервалах шириной h=Δ/a. Для переноса
# из i в i+m доля перекрытия равна max(0,1-|ω/h-m|). Это ровно
# функция, интегрируемая в _la_shell!, до множителей Бозе.
function _modular_overlap_rule(nodes,weights)
    a = length(nodes)
    _modular_phase_bounds(nodes,weights)
    a>=2 && all(i->nodes[i]==(i-.5)/a-.5 && weights[i]==1/a,1:a) ||
        throw(ArgumentError("перекрытие LA требует равномерных середин и весов"))
    return a
end

"""
    linked_modular_phase_overlap_plan(axis,nodes,weights,cutoff)

Дополнительные ресурсы для отдельного правила LA на равных интервалах.
Отсечка `cutoff` и шаг оси заданы в E₀. Включает развёртку диагоналей
на общей оси, каналы, таблицы и оба направления парного контроля.
"""
function linked_modular_phase_overlap_plan(axis,nodes,weights,cutoff)
    a = _modular_overlap_rule(nodes,weights)
    (;nz,ne,nk,step) = axis
    h = step/a
    0<h<cutoff<Inf && min(nz,nk,ne)>0 && 0<cutoff/h<ne*big(a)-1 ||
        throw(ArgumentError("ось LA или отсечка вне полосы"))
    m = ceil(Int,cutoff/h)
    n = big(a)*ne
    bytes = n*(8big(nz)*nk*24+512)+big(nz)*(nz+256)*8+big(m+1)*(4096+64nz)+2^21
    disk = big(m+1)*(4096+8nz)+big(ne)*32+2^20
    max(bytes,disk)<=typemax(Int) || throw(ArgumentError("переполнение плана перекрытия LA"))
    return (;count=a,step=h,shifts=m,extra_bytes=Int(bytes),disk_bytes=Int(disk))
end

function _modular_overlap_check(q,nodes,weights,overlap)
    (;op,plan) = overlap
    r = q.op
    a = _modular_overlap_rule(nodes,weights)
    overlap.reference===r && plan.count==a && plan.step==op.step==r.step/a &&
        op.nz==r.nz && op.nk==r.nk && op.ne==r.ne*a && op.channels==r.channels &&
        op.wk==r.wk && op.kT==r.kT && op.stride==a*r.stride &&
        length(op.en)==op.ne && length(op.terms)==length(r.terms) ||
        throw(ArgumentError("чужая ось переноса LA"))
    for j in 1:a, e in 1:r.ne
        op.en[(e-1)*a+j]==r.en[e]+nodes[j]*r.step ||
            throw(ArgumentError("изменились энергии перекрытия"))
    end
    for (t,u) in zip(op.terms,r.terms)
        _modular_phase_coarse_term(op,t,1)
        if t.channel===:acoustic
            t.shifts==0:plan.shifts && t.covariance==overlap.witness &&
                (t.emission,t.absorption)==_la_bose((;op.step,op.kT,plan.shifts)) ||
                throw(ArgumentError("изменены оболочки, веса или ковариации LA"))
        else
            t.channel===u.channel && t.shifts==a .* u.shifts && t.rings===u.rings &&
                t.emission===u.emission && t.absorption===u.absorption &&
                t.covariance===u.covariance ||
                throw(ArgumentError("изменён другой механизм при разрешении LA"))
        end
    end
    return nothing
end

"""
    linked_modular_phase_overlap(q,p,nodes,weights;la_options)

Отдельный вариант `phase_overlap_v1` для позиционной БДД с исходной
`la_sampling=:resolved`. Интервалы одинаковой ширины, узлы в серединах.
Обе стрелки пары LA используют общую меру с множителями при энергии
лаг × h. Нулевая передача учитывается однократно. Остальные механизмы
сохраняют ковариации и энергии. Исходная задача не меняется. Результат
передаётся явно как `overlap` в подготовку и свободный шаг.
"""
function linked_modular_phase_overlap(q,p,nodes,weights;la_options::NamedTuple)
    r = q.op
    get(q,:la_sampling,nothing)===:resolved && _modular_la_profile(q.model) &&
        r.other_groups==1 && q.dispersion===:causal && q.line.backend===:band &&
        get(la_options,:vertex,:cell)===:cell ||
        throw(ArgumentError("нужны подцентры с разрешённой неупругой LA и клеточной вершиной"))
    (;grids,scales) = q.el
    _check_linked_period(p,scales,grids,r.nz)
    constants = _la_parameters(p,scales,r.step,get(la_options,:cutoff,19u"meV"))
    constants.hv==q.la_audit.hv && constants.cap==q.la_audit.cap &&
        constants.kT==r.kT && get(la_options,:nangle,32)==q.la_audit.nangle ||
        throw(ArgumentError("изменились физическая мера или температура LA"))
    plan = linked_modular_phase_overlap_plan(r,nodes,weights,constants.cap)
    big(q.storage.required_bytes)+plan.extra_bytes<=q.max_bytes ||
        throw(ArgumentError("недостаточно памяти для перекрытия LA"))
    a = plan.count
    en = [E+t*r.step for E in r.en for t in nodes]
    axes = (;r.nz,ne=length(en),plan.step)
    mode = _modular_modes(r,false,:inelastic_paired,false,false,false,:diagonal,1,1)
    rule(axis) = _modular_la_rule(p,scales,grids,axis,mode;la_options...,workers=q.workers)
    # Обратная сборка гарантирует неизменность всех параметров материала.
    old,opened = _modular_la(r,mode,rule(r))
    original = only(t for t in r.terms if t.channel===:acoustic)
    old.covariance==original.covariance && opened==r.la_opened_pairs ||
        throw(ArgumentError("не воспроизводится исходная LA"))
    la,counts = _modular_la(axes,mode,rule(axes))
    terms = [t.channel===:acoustic ? la :
        _ModularTerm(t.channel,t.rings,a .* t.shifts,t.emission,t.absorption,t.covariance,t.probes)
        for t in r.terms]
    shifts = sort!(unique([t.shifts[j] for t in terms for j in eachindex(t.shifts)
        if !iszero(view(t.covariance,:,:,j,:))]))
    op = LinkedModularKernels(r.nz,length(en),r.nk,r.x,r.widths,r.radii,en,r.wk,r.kT,
        plan.step,r.stride*a,r.channels,shifts,r.la,r.covariance,r.lo_groups,
        r.other_groups,counts,terms)
    active = isempty(shifts) ? [0] : shifts
    shift = a*q.line.shift
    groups = _field_energy_groups(op.ne,shift,active,trues(length(active)))
    _modular_phase_transfers((;op,q.model,groups,line=(;shift)),1)
    overlap = (;reference=r,op,plan,groups,witness=copy(la.covariance))
    _modular_overlap_check(q,nodes,weights,overlap)
    return overlap
end

# Порядок индексов (z,E,k,ψ) → (z,ψ+а·(E−1),k).
function _modular_overlap_flat(A)
    nz,ne,nk,a = size(A)
    return reshape(permutedims(A,(1,4,2,3)),nz,ne*a,nk)
end
_modular_overlap_slice(A,a,j) = view(A,:,j:a:size(A,2),:)

function _modular_overlap_data(data)
    return (;L=_modular_overlap_flat(data.L),P=_modular_overlap_flat(data.P))
end

function _modular_overlap_admit(q,x,overlap,history,real_history)
    _modular_overlap_check(q,x.nodes,x.weights,overlap)
    (;nz,ne,nk) = q.op
    budget = linked_modular_phase_budget(nz,ne,nk,q.pad,q.workers,length(x.nodes);
        history,real_history,degree=get(x,:degree,0))
    need = big(q.storage.required_bytes)+overlap.plan.extra_bytes+budget.extra_bytes
    need<=q.max_bytes || throw(ArgumentError("не хватает памяти на общую ось LA, нужно $need байт"))
    return nothing
end

function _modular_overlap_flux(q,data,seam,o)
    a = o.plan.count
    flat = _modular_overlap_data(data)
    packed = map(t->reshape(t,size(t)...,1),flat)
    edge = reshape(permutedims(seam,(3,1,2)),o.op.ne,o.op.nk,1)
    fine = (;o.op,q.workers,line=(;shift=q.line.shift*a,q.line.h))
    flux = _modular_phase_flux(fine,packed,[1.],edge)
    cuts = _modular_phase_cuts(q)
    flux.cuts==cuts .* a || throw(ArgumentError("изменились разрезы LO"))
    return (;cuts,up=flux.up./a,down=flux.down./a)
end
