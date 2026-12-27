export linked_modular_cell_plan

# Одна фаза для всех E, k и направлений каждой пары. Открытое правило
# Фейера II не ставит узел на логарифмическую особенность края. При
# удвоении знаменателя веса старых узлов тоже необходимо пересчитать.
function _modular_cell_fejer(level::Int)
    1<=level<=8 || throw(ArgumentError("неверный уровень квадратуры"))
    n = 1<<level
    nodes = [-.5cospi(j/n) for j in 1:n-1]
    nodes[n÷2] = 0.
    weights = [(2/n)*sinpi(j/n)*sum(sinpi(k*j/n)/k for k in 1:2:n-1) for j in 1:n-1]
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
function _modular_cell_shifted(level::Int)
    2<=level<=8 || throw(ArgumentError("неверный сдвинутый порядок"))
    g = gauss_rule(1<<(level-1))
    u,v = 7/32,9/32
    nodes = vcat(u.*g.nodes .- v,v.*g.nodes .+ u)
    return _modular_cell_rule(nodes,vcat(u.*g.weights,v.*g.weights))
end

"""
    linked_modular_cell_plan(nz,ne,nk,pad,workers; level=4,guard_order=8)

Верхняя оценка дополнительной памяти и числа вещественных и комплексных
фаз за один шаг адаптации. Включает прямой контроль, все зафиксированные
сравнения, новые веса на общих узлах и обе оценки спектральной массы.
`max_real` не включает второй отклик на пробу заряда при подготовке.
Там используется уже выбранная положительная мера из `max_nodes` узлов.
"""
function linked_modular_cell_plan(nz,ne,nk,pad,workers;level::Int=4,guard_order::Int=8)
    2<=level<=8 && 2<=guard_order<=64 ||
        throw(ArgumentError("уровень Фейера 2…8 и порядок контура 2…64"))
    contour = _modular_cell_guard_bytes(nz,ne,nk,pad,workers,2guard_order)
    matrix = 16big(nz)^2*ne*nk
    face = 8big(nz+1)*ne*nk
    # Центры, два последующих уровня, независимое разбиение, их моменты,
    # две массы и временные разности. Хранение не растёт с числом фаз.
    extra = contour+36matrix+36face+16big(ne)*nk+128big(1<<level)^2+2^20
    extra<=typemax(Int) || throw(ArgumentError("слишком большой план фаз"))
    max_nodes = (1<<level)-1
    max_real = 1+sum((1<<(j+1))-2 for j in 2:level)
    return (;level,guard_order,max_nodes,max_real,max_complex=6guard_order,
        extra_bytes=Int(extra),rule=:fejer2,check=:split_gauss_7_16)
end

function _modular_cell_admission(q,level,guard_order)
    q.dispersion===:causal && q.line.margin==0 && q.line.M==q.line.N==q.op.ne ||
        throw(ArgumentError("для адаптации нужна причинная дисперсия и общая сетка"))
    (;nz,ne,nk) = q.op
    plan = linked_modular_cell_plan(nz,ne,nk,q.pad,q.workers;level,guard_order)
    bytes = big(q.storage.required_bytes)+plan.extra_bytes
    bytes<=q.max_bytes || throw(ArgumentError("адаптивные фазы требуют до $bytes байт"))
    return plan
end
