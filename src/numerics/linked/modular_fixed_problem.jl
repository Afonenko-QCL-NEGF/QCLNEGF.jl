# Малая задача наблюдения. Принимает уже построенный исходный оператор.
# Полных состояний двух контрольных итераций и истории здесь нет.
# Вход en проверяется по всем подцентрам, включая крайние.
function _fixed_problem(base,en,factor,p,la_options)
    (;model,workers,max_bytes) = base
    factor in (3,5) && base.storage.history==0 && !iszero(base.line.shift) &&
        base.line.backend===:band && base.dispersion===:causal ||
        throw(ArgumentError("ожидалась исходная полевая БДД без истории"))
    line = _modular_offgrid_line(base.line,factor,en)
    a = _modular_offgrid_scatter(base.op,factor,en)
    (;nz,ne,nk) = a
    pad = factor*base.pad
    g = base.el.grids
    trusted = BitVector(repeat(g.trusted_energy;inner=factor))
    grids = N.ModelGrids(g.x,g.wˣ,en,fill(a.step,ne),trusted,g.κ,g.wᵏ,g.qᶻ,g.wᑫᶻ,g.φ)
    el = (;base.el...,grids)
    offgrid = (;factor,base.op.ne,base.line.shift,base.op.step,base.pad,base.storage.matrix)
    # line учитывает полный G,L,P одного узла. Отдельно шесть наборов
    # сокращённых средних и запас на вход, сверку с архивом и ядра.
    # Сверх этого _modular_phase_input требует бюджет фаз при history=0.
    bytes = big(line.required_bytes)+6*(8big(ne)*nk*(7nz+1)+16big(nz)^2*nk)+128*2^20
    bytes<=max_bytes || throw(ArgumentError("недостаточно памяти для наблюдения"))
    storage = (;matrix=16nz^2*ne*nk,history=0,required_bytes=Int(bytes))
    groups_for(shifts) = _field_energy_groups(ne,line.shift,shifts,trues(length(shifts)))
    inherited = (;base...,line,op=a,el,offgrid,storage,pad,groups=groups_for(a.shifts))
    setup = _modular_la_group_setup(inherited,p,la_options,workers)
    _modular_la_group_plan(inherited,setup,workers).required_bytes<=max_bytes ||
        throw(ArgumentError("ядро LA не помещается в бюджет"))
    trial = _modular_la_group_terms(inherited,setup)
    opened = [r.opened_count for r in trial.fine_support.rows]
    terms = [t.channel===:acoustic ? trial.fine : t for t in a.terms]
    shifts = sort!(unique([t.shifts[r] for t in terms for r in eachindex(t.shifts)
        if !iszero(view(t.covariance,:,:,r,:))]))
    op = LinkedModularKernels(nz,ne,nk,a.x,a.widths,a.radii,a.en,a.wk,a.kT,a.step,
        a.stride,a.channels,shifts,a.la,a.covariance,a.lo_groups,a.other_groups,opened,terms)
    # Возвращаем ровно поля для чтения. Файл состояния, параметры
    # подготовки и новое значение потенциала эта операция не создаёт.
    return (;op,line,el,storage,pad,model,workers,max_bytes,base.dispersion,base.units,
        groups=groups_for(shifts),la_sampling=:resolved)
end
