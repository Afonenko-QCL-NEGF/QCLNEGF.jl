export linked_modular_offgrid, linked_modular_offgrid_plan, linked_modular_offgrid_control

# Числа для общей сетки и двух повторов в одном и том же состоянии.
# Дополнительная память включает сохранённые результаты, временные массивы
# при сравнении, карты новых индексов, ось и вложенную задачу центров.
function _modular_offgrid_layout(ne,step,shift,pad,nz,nk,history,channels,matrix,
        required_bytes,chain_bytes,factor,max_bytes)
    factor in 3:2:15 || throw(ArgumentError("для подцентров нужно нечётное число от 3 до 15"))
    ne>=2 && -ne<shift<ne && nz>0 && nk>0 && isfinite(step) && step>0 &&
        pad>=0 && 0<=history<=24 && 1<=channels<=5 ||
        throw(ArgumentError("неверный план исходной сетки"))
    old = _modular_storage(nz,ne,nk,pad,channels,history)
    old.matrix==matrix && required_bytes>=old.bytes+chain_bytes ||
        throw(ArgumentError("расход исходной сетки не согласован с моделью"))
    count = Base.checked_mul(factor,ne)
    outer = Base.checked_mul(factor,pad)
    fine = _modular_storage(nz,count,nk,outer,channels,history)
    added = big(count-ne)*(48big(nz)^2*nk + 8big(nk)*(4nz+7) + 32)
    extra = 12*(fine.matrix+old.matrix)+128big(count+big(ne))*nk*(nz+4)+2^20
    bytes = required_bytes + (fine.bytes-old.bytes) + added + extra
    bytes<=min(big(typemax(Int)),big(max_bytes)) ||
        throw(ArgumentError("для прямых подцентров и контроля нужно $bytes байт при лимите $max_bytes"))
    h = step/factor
    bias = shift*factor
    isfinite(h*bias) && h>0 || throw(ArgumentError("шаг на подцентрах непредставим"))
    offgrid = (;factor,ne,shift,step,pad,classes=iszero(shift) ? ne : abs(shift),
        matrix,extra_bytes=Int(extra))
    return (;ne=count,step=h,shift=bias,voltage=h*bias,pad=outer,classes=factor*offgrid.classes,
        matrix=Int(fine.matrix),chain_bytes=Int(chain_bytes+added),required_bytes=Int(bytes),offgrid)
end

"""
    linked_modular_offgrid_plan(plan, model, factor; max_bytes)

План прямой задачи на нечётном числе подъячеек в каждой исходной
ячейке. Требуется причинное продолжение. При нуле поля его полоса пуста.
Повтор на центрах и перенос с них включены в бюджет.
"""
function linked_modular_offgrid_plan(plan,model,factor::Int;max_bytes::Int)
    (;ne,nz,nk,shift,step,pad,history,matrix,required_bytes,chain_bytes) = plan
    !hasproperty(plan,:offgrid) && plan.classes==(iszero(shift) ? ne : abs(shift)) &&
        pad==abs(shift)*(plan.periods÷2) && plan.voltage==shift*step ||
        throw(ArgumentError("нужен исходный план с причинным дополнением"))
    opts = _modular_choice(model,nk).options
    channels = 1+Int(opts.lo)+Int(opts.impurity)+Int(opts.alloy)+Int(opts.ifr)
    layout = _modular_offgrid_layout(ne,step,shift,pad,nz,nk,history,channels,matrix,
        required_bytes,chain_bytes,factor,max_bytes)
    return (;plan...,layout...)
end

"""
    linked_modular_offgrid(q, factor)

Заменить каждую ячейку равными подъячейками, сохранив её центр, обе
внешние грани и физические передачи. На новой оси решаются независимые
уравнения для n и p в каждом подцентре. Все фазы участвуют в единой
дисперсии и в одном уравнении Пуассона. Набор физических переходов LA
сохраняется. Для дальнейших шагов используйте `linked_modular_iterate`
с этой задачей и новым стартом либо рестартом с той же дискретизацией.
"""
function linked_modular_offgrid(q,factor::Int)
    (;storage,pad,max_bytes) = q
    a,b = q.op,q.line
    (;nz,nk,ne,step) = a
    q.dispersion===:causal && !hasproperty(q,:offgrid) && iszero(b.margin) &&
        pad==abs(b.shift)*b.h && b.N==ne && b.z==a.en==q.el.grids.ε &&
        b.step==step && b.voltage==b.shift*step ||
        throw(ArgumentError("нужны согласованные исходные центры и физические торцы"))
    layout = _modular_offgrid_layout(ne,step,b.shift,pad,nz,nk,storage.history,
        length(a.channels),storage.matrix,storage.required_bytes,b.required_bytes,factor,max_bytes)
    m = (factor+1)÷2
    en = [a.en[e]+(u-m)*layout.step for e in 1:ne for u in 1:factor]
    op = _modular_offgrid_scatter(a,factor,en)
    line = _modular_offgrid_line(b,factor,en)
    op.en==line.z && op.step==line.step==layout.step && op.ne==line.N==layout.ne &&
        op.nz==line.nz && op.nk==line.nk && line.d==layout.classes &&
        line.required_bytes==layout.chain_bytes && line.voltage==layout.voltage ||
        error("расход или ось подцентров расходятся с планом")
    shifts = isempty(op.shifts) ? [0] : op.shifts
    groups = _field_energy_groups(op.ne,line.shift,shifts,trues(length(shifts)))
    g = q.el.grids
    trusted = BitVector(repeat(g.trusted_energy;inner=factor))
    grids = N.ModelGrids(g.x,g.wˣ,en,fill(layout.step,layout.ne),trusted,
        g.κ,g.wᵏ,g.qᶻ,g.wᑫᶻ,g.φ)
    el = (;q.el...,grids)
    sized = (;storage...,layout.matrix,layout.required_bytes)
    return (;q...,op,line,el,storage=sized,groups,layout.pad,layout.offgrid)
end
