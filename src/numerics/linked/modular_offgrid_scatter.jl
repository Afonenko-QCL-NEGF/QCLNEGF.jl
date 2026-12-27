"""
    _modular_offgrid_scatter(op, s::Int, en)

Перенести исходные ядра на s равных подъячеек при нечётном s ≥ 3.
Энергии в единицах E₀ идут по возрастанию. Центр каждой старой ячейки
совпадает со средним из s новых узлов. Передача на m старых шагов
соединяет узлы с одним номером фазы и сдвигом s*m на новой оси.

Физическая мера LA остаётся исходной. Индекс r в la_opened_pairs
относится к r-й оболочке в shifts акустического канала. Новых оболочек
нет. Ковариации, тепловые множители, геометрия, веса колец и переданный
вектор Float64 доступны только для чтения. Доля 1/s входит в шаг энергии
при интегрировании наблюдаемых и в свёртке рассеяния не нужна.
"""
function _modular_offgrid_scatter(op::LinkedModularKernels,s::Int,en)
    op.ne==length(op.en) && 0<=op.stride<op.ne ||
        throw(ArgumentError("неверная ось или передача LO исходного ядра"))
    axis = _modular_offgrid_check(op.en,op.step,s,en)
    ne = length(axis)
    step = op.step/s
    # При отключённой LO проверяем соответствие старому шагу. Фактический
    # шаг берём от родительской меры, без обратного округления по концам.
    reference = max(1,op.stride)
    _,stride = _thermal_spacing(axis,op.step*reference)
    stride==s*reference || throw(ArgumentError("изменена физическая энергия передачи"))
    function stretch(m)
        0<=m<op.ne || throw(ArgumentError("сдвиг вне исходного окна"))
        return m*s
    end
    terms = map(op.terms) do t
        _ModularTerm(t.channel,t.rings,stretch.(t.shifts),t.emission,t.absorption,
            t.covariance,t.probes)
    end
    return LinkedModularKernels(op.nz,ne,op.nk,op.x,op.widths,op.radii,axis,op.wk,
        op.kT,step,s*op.stride,op.channels,stretch.(op.shifts),op.la,op.covariance,
        op.lo_groups,op.other_groups,op.la_opened_pairs,terms)
end
