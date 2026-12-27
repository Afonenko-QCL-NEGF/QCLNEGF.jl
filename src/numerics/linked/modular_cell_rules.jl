export linked_modular_cell_plan

# Одна фаза для всех E, k и направлений каждой пары. Открытое правило
# Фейера II не ставит узел на логарифмическую особенность края. При
# удвоении знаменателя веса старых узлов тоже необходимо пересчитать.
function _modular_cell_fejer(level::Int,rule::Symbol=:fejer2)
    1<=level<=8 || throw(ArgumentError("неверный уровень квадратуры"))
    n = 1<<level
    nodes = [-.5cospi(j/n) for j in 1:n-1]
    nodes[n÷2] = 0.
    weights = [(2/n)*sinpi(j/n)*sum(sinpi(k*j/n)/k for k in 1:2:n-1) for j in 1:n-1]
    return _modular_cell_measure(nodes,weights,rule)
end

# В Γ есть скачок на общей грани, в дисперсии — логарифм расстояния
# до неё. После замены φ=(15u-10u³+3u⁵)/16, u=2t, расстояние до грани
# убывает кубически. Вычисляем его отдельно. Множитель 2 от u=2t
# входит в якобиан. При малых порядках сумма весов после замены
# не обязана равняться единице, сохраняем интеграл константы явно.
function _modular_cell_measure(nodes,weights,rule)
    rule===:fejer2 && return _modular_cell_rule(nodes,weights)
    rule===:edge_cubic || throw(ArgumentError("неизвестное правило фаз"))
    for j in eachindex(nodes)
        u = 2nodes[j]
        d = 1-abs(u)
        gap = (d^3/16)*(20+d*(3*d-15))
        nodes[j] = copysign(.5-gap,u)
        weights[j] *= (15/8)*(d*(1+abs(u)))^2
    end
    weights ./= sum(weights)
    return _modular_cell_rule(nodes,weights)
end

function _modular_cell_rule(nodes,weights)
    length(nodes)==length(weights)>0 && all(x->-.5<x<.5,nodes) &&
        all(>(0.),diff(nodes)) && all(>(0.),weights) && abs(sum(weights)-1.)<2.e-13 ||
        throw(ArgumentError("неверная мера внутри энергетической ячейки"))
    return (;nodes,weights)
end

# Как в _resonance_panel, стык вынесен из середины. Эта проверка
# независима от общей сетки узлов Фейера, но сама по себе может пропустить пик.
function _modular_cell_shifted(level::Int,rule::Symbol=:fejer2)
    2<=level<=8 || throw(ArgumentError("неверный сдвинутый порядок"))
    g = gauss_rule(1<<(level-1))
    u,v = 7/32,9/32
    nodes = vcat(u.*g.nodes .- v,v.*g.nodes .+ u)
    return _modular_cell_measure(nodes,vcat(u.*g.weights,v.*g.weights),rule)
end

"""
    linked_modular_cell_plan(nz,ne,nk,pad,workers; level=4,guard_order=8,
        cell_rule=:fejer2,cell_moments=false,cell_support=:none,cell_candidate_limit=4096)

Верхняя оценка дополнительной памяти и числа вещественных и комплексных
фаз за один шаг адаптации. Включает прямой контроль, все зафиксированные
сравнения, новые веса на общих узлах и обе оценки спектральной массы.
`max_real` не включает второй отклик на пробу заряда при подготовке.
Там используется уже выбранная положительная мера не более чем из
`max_nodes` узлов. Правило `:resonance` использует два вложенных порядка
на панелях и независимое разбиение Гаусса при `cell_moments=true`
и уровне 5…8. Дополнительная память включает отбор по текущим дугам.
`cell_candidate_limit` ограничивает число сохраняемых отметок на панелях.
`candidate_capacity` учитывает также число возможных отметок на данных
осях. Увеличение списка не меняет `max_nodes` и `max_real`.
Для этих панелей `cell_support=:audit` резервирует также экстремумы
спектра на фактических узлах. Число обращений остаётся прежним.
При `cell_support=:refine` сохраняются также невзвешенные
диагонали и след на младшей опоре до повторного выбора панелей.
Изменение опоры не увеличивает число вызовов функции Грина.
"""
function linked_modular_cell_plan(nz,ne,nk,pad,workers;level::Int=4,guard_order::Int=8,
        cell_rule::Symbol=:fejer2,cell_moments::Bool=false,cell_support::Symbol=:none,
        cell_candidate_limit::Int=4096)
    cell_rule in (:fejer2,:edge_cubic,:resonance) || throw(ArgumentError("неизвестное правило фаз"))
    panels = cell_rule===:resonance
    panels || cell_candidate_limit==4096 ||
        throw(ArgumentError("изменять предел числа отметок можно только при cell_rule=:resonance"))
    !panels || (cell_moments && level>=5) ||
        throw(ArgumentError("панелям по резонансам нужны моменты и уровень от 5 до 8"))
    cell_support===:none || (cell_support in (:audit,:refine) && panels) ||
        throw(ArgumentError("контроль опоры :audit и :refine доступен только на панелях :resonance"))
    2<=level<=8 && 2<=guard_order<=64 ||
        throw(ArgumentError("уровень Фейера 2…8 и порядок контура 2…64"))
    contour = _modular_cell_guard_bytes(nz,ne,nk,pad,workers,2guard_order)
    matrix = 16big(nz)^2*ne*nk
    face = 8*(big(nz)+1)*ne*nk
    # Центры, два последующих уровня, независимое разбиение, их моменты,
    # две массы и временные разности. Хранение не растёт с числом фаз.
    extra = contour+36matrix+36face+16big(ne)*nk+128big(1<<level)^2+2^20
    # Две дуги по два дополнительных момента, четыре правила по
    # четыре момента кинетик. Запас на предыдущий свободный шаг,
    # два скалярных индикатора у границ и построчные сводки.
    options = NamedTuple()
    if cell_moments
        moments = 28matrix+32big(ne)*nk+128big(nk)*(1+level)+16big(nz)^2
        moments<=typemax(Int) || throw(ArgumentError("слишком большой план моментов"))
        extra += moments
        options = (;cell_moments,moment_bytes=Int(moments))
    end
    if panels
        c = linked_modular_cell_candidates_plan(nz,ne,nk;cell_candidate_limit)
        extra += c.extra_bytes
        options = (;options...,candidate_capacity=c.capacity,candidate_bytes=c.extra_bytes)
    end
    if cell_support!==:none
        # Четыре массива на текущую опору и столько же на предыдущую,
        # пока очередной свободный шаг ещё не заменил предыдущий ответ.
        support = 8face+2^20
        support<=typemax(Int) || throw(ArgumentError("слишком большой план контроля опоры"))
        extra += support
        options = (;options...,cell_support,support_bytes=Int(support))
    end
    if cell_support===:refine
        # Храним только L+P по диагоналям и следу каждой пробной фазы.
        # Два последовательных результата и полный список меток до
        # повторного выбора. Журнал и сохраняемые файлы планирует Runner.
        pilot_nodes = (1<<(level-1))-1
        pilot = 2face*pilot_nodes+256big(options.candidate_capacity)+2^21
        pilot<=typemax(Int) || throw(ArgumentError("слишком большой план пробных фаз"))
        extra += pilot
        options = (;options...,pilot_nodes,pilot_bytes=Int(pilot))
    end
    extra<=typemax(Int) || throw(ArgumentError("слишком большой план фаз"))
    max_nodes = (1<<level)-1
    # На панелях центр бывает отдельной опорой. Считаем все вызовы
    # low, high и shifted даже для общих нетривиальных фаз.
    max_real = panels ? 1+5*(1<<(level-1)) : 1+sum((1<<(j+1))-2 for j in 2:level)
    return (;level,guard_order,max_nodes,max_real,max_complex=6guard_order,
        extra_bytes=Int(extra),rule=cell_rule,check=:split_gauss_7_16,options...)
end

function _modular_cell_admission(q,level,guard_order,cell_rule=:fejer2,cell_moments=false,
        cell_support=:none;cell_candidate_limit::Int=4096)
    q.dispersion===:causal && q.line.margin==0 && q.line.M==q.line.N==q.op.ne ||
        throw(ArgumentError("для адаптации нужна причинная дисперсия и общая сетка"))
    (;nz,ne,nk) = q.op
    plan = linked_modular_cell_plan(nz,ne,nk,q.pad,q.workers;
        level,guard_order,cell_rule,cell_moments,cell_support,cell_candidate_limit)
    bytes = big(q.storage.required_bytes)+plan.extra_bytes
    bytes<=q.max_bytes || throw(ArgumentError("адаптивные фазы требуют до $bytes байт"))
    return plan
end
