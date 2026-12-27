# Старый контроль переноса ниже сверяет также ядра, рамы и внешние
# границы. Здесь дополнительно проверяем задачу внутри подъячеек.
function _modular_subcell_axes(base,q)
    !hasproperty(base,:offgrid) && hasproperty(q,:offgrid) &&
        !hasproperty(base,:la_sampling) && !hasproperty(q,:la_sampling) &&
        !hasproperty(q,:block) && q.model==base.model && _modular_diagonal_profile(q.model) &&
        base.storage.history==q.storage.history==0 && q.workers==base.workers ||
        throw(ArgumentError("нужны исходная БДД M3…M8 или S и её подцентры с прежней LA без истории"))
    s = q.offgrid.factor
    s isa Int && s in (3,5) || throw(ArgumentError("ожидались 3 или 5 подцентров"))
    _modular_resolved_axis(base)
    _modular_resolved_axis(q)
    a,b = base.op,q.op
    plan = _modular_offgrid_layout(a.ne,a.step,base.line.shift,base.pad,a.nz,a.nk,0,
        length(a.channels),base.storage.matrix,base.storage.required_bytes,
        base.line.required_bytes,s,q.max_bytes)
    plan.offgrid==q.offgrid && plan.required_bytes==q.storage.required_bytes &&
        plan.chain_bytes==q.line.required_bytes && plan.classes==q.line.d &&
        plan.shift==q.line.shift && plan.pad==q.pad && plan.step==b.step &&
        a.stride*s==b.stride && a.kT==b.kT && a.la_opened_pairs==b.la_opened_pairs &&
        base.el.profiles===q.el.profiles && base.el.scales===q.el.scales && base.radial===q.radial &&
        all(==(b.step),q.el.grids.wᴱ) &&
        all(i->q.el.grids.trusted_energy[i]==base.el.grids.trusted_energy[cld(i,s)],1:b.ne) ||
        throw(ArgumentError("изменились план, шаг, переносы или мера подцентров"))
    _modular_offgrid_check(a.en,a.step,s,b.en)
    _modular_phase_transfers(base,1)
    _modular_phase_transfers(q,s)
    return nothing
end

function _modular_subcell_measure(q,c;cell_candidate_limit::Int=4096)
    c isa NamedTuple && all(k->hasproperty(c,k),(:info,:direct,:low,:high)) ||
        throw(ArgumentError("нужны две дуги и прямой шаг по подцентрам"))
    w = c.info
    w isa NamedTuple && all(k->hasproperty(w,k),(:compact,:level,:history,:guard,
        :count,:nodes,:weights,:rows,:direct,:centre_mass)) &&
        w.compact===false && w.level isa Int && !isempty(w.history) &&
        last(w.history).level==w.level && last(w.history).count==w.count &&
        w.guard.points isa Int && w.guard.points in 12:6:384 && 0<w.guard.scale<Inf &&
        hasproperty(c,:moments)==hasproperty(last(w.history),:moments) &&
        hasproperty(c,:support)==hasproperty(w,:support) &&
        hasproperty(c,:pilot)==hasproperty(w,:refinement) ||
        throw(ArgumentError("неполная запись вещественной квадратуры или дуг"))
    # Для двух правил Фейера цена одинакова. При ранней остановке доступен
    # достигнутый уровень, запрошенный максимум проверен при входе в шаг.
    rule = hasproperty(w,:panels) ? :resonance : :fejer2
    support = hasproperty(w,:refinement) ? :refine : hasproperty(w,:support) ? :audit : :none
    plan = _modular_cell_admission(q,w.level,w.guard.points÷6,rule,hasproperty(c,:moments),support;
        cell_candidate_limit)
    if rule===:resonance
        candidates = hasproperty(c,:pilot) ? c.pilot.candidates : nothing
        _modular_candidate_record(w.panels.summary,plan.candidate_capacity,candidates;op=q.op)
    end
    _modular_cell_rule(w.nodes,w.weights)
    1<length(w.nodes)==length(w.rows)<=plan.max_nodes && length(w.rows)<=w.count<=plan.max_real &&
        all(i->w.nodes[i]==w.rows[i].phase && w.weights[i]==w.rows[i].weight,eachindex(w.rows)) ||
        throw(ArgumentError("узлы подъячеек не совпали с выполненной мерой"))
    (;nz,ne,nk) = q.op
    for A in (c.low,c.high)
        A isa AbstractArray{ComplexF64,4} && size(A)==(nz,nz,ne,nk) ||
            throw(DimensionMismatch("ожидались полные массы на каждой подъячейке"))
        Base.require_one_based_indexing(A)
        all(isfinite,A) || throw(ArgumentError("неконечная масса подъячеек"))
    end
    return plan
end

# Оси и цена адаптивной части не зависят от того, на каком шаге собрана
# акустика. Согласованность самих ядер проверяет выбранный контроль LA.
function _modular_subcell_admit(base,inherited,result,check_pairs;cell_candidate_limit::Int=4096)
    check_pairs && result isa NamedTuple && hasproperty(result,:cells) ||
        throw(ArgumentError("нужен адаптивный шаг с проверкой встречных пар"))
    _modular_subcell_axes(base,inherited)
    return _modular_subcell_measure(inherited,result.cells;cell_candidate_limit)
end

function _modular_subcell_pair(q,result)
    direct = result.cells.direct
    for r in (direct,result)
        r isa NamedTuple && hasproperty(r,:used) ||
            throw(ArgumentError("не сохранён вход опоры"))
        _modular_validate_state(q,r.used)
    end
    all(k->direct.used[k]==result.used[k],(:n,:p,:U,:mu)) ||
        throw(ArgumentError("центр и интеграл требуют общих инжекций, U и μ"))
    pair = _modular_compact(q,direct.used)
    _modular_diagonal_positive(pair.n)
    _modular_diagonal_positive(pair.p)
    return nothing
end

# Каждый G и L+P связываем с его собственной записью сравнения
# с верхней дугой, чтобы заметить перестановку опор.
function _modular_subcell_result(q,r,mass,reference,scale)
    _field_norm_ratio(r.used.n,r.fresh.n,q.op.wk)==r.metrics.wn &&
        _field_norm_ratio(r.used.p,r.fresh.p,q.op.wk)==r.metrics.wp &&
        _modular_cell_mass_error(q,r.data,(;mass),scale)==reference ||
        throw(ArgumentError("изменены инжекции или опора сравнения на подцентрах"))
    return nothing
end

# Свёртку в центре уже сверил вызывающий код. Восстанавливаем вторую
# свежую пару из средних L,P тем же диагональным оператором.
function _modular_subcell_within(q,result)
    c = result.cells
    direct,w = c.direct,c.info
    averaged = Base.structdiff(result,(;cells=nothing))
    _modular_resolved_control_result(q,averaged)
    _modular_subcell_result(q,direct,c.high,w.centre_mass,w.guard.scale)
    _modular_subcell_result(q,averaged,c.high,last(w.history).mass,w.guard.scale)
    within = _modular_offgrid_gap(q,direct,averaged,1)
    all(isfinite,within) && iszero(within.used_n) && iszero(within.used_p) &&
        within.L==w.direct.L && within.P==w.direct.P ||
        throw(ArgumentError("разность кинетик не совпала с контролем центра"))
    return within
end

"""
    linked_modular_subcell_control(base,q,result;check_pairs=true,cell_candidate_limit=4096)

Сопоставить на БДД M3…M8 или S перенос в 3 или 5 подцентров и интегрирование
внутри каждой подъячейки. Нужен полный шаг с `quadrature=:adaptive` и
проверкой встречных пар на `q=linked_modular_offgrid(base,s)`. Для правила
`:resonance` передайте тот же `cell_candidate_limit`, что и в шаге.

В `info` прежние `integral`, `sources` и `dispersion` относятся к прямым
центрам `result.cells.direct`. Переход `within` идёт от этих же центров
к средним `result` при строго общих n, p, U и μ. Знак изменения числа
задаётся как среднее минус центр. Единицы и нормы совпадают с `sources`.
Мощность в этом сравнении вычислена по средним кинетикам и пересобранной
паре. Обмен, усреднённый по фазам после перемножения, хранится отдельно
в `result.cells.info.energy`. При нуле поля заполнение внутри подъячейки
постоянно, проверка КМС на каждой физической энергии требуется отдельно.
"""
function linked_modular_subcell_control(base,q,result;check_pairs::Bool=true,
        cell_candidate_limit::Int=4096)
    _modular_subcell_admit(base,q,result,check_pairs;cell_candidate_limit)
    _modular_subcell_pair(q,result)
    _modular_resolved_control_result(q,result.cells.direct)
    within = _modular_subcell_within(q,result)
    old = linked_modular_offgrid_control(base,q,result.cells.direct;check_pairs)
    return (;old.centres,old.transfer,info=(;old.info...,within))
end
