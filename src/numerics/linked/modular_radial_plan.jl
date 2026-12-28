export linked_modular_radial_plan

"""
    linked_modular_radial_plan(nz,ne,nk,modes,periods,shift;
        radial_rule=:rational,radial_order=8,radial_nodes=256,radial_rank=256,radial_inertia=false)

Дополнительная память на одну подстановку. Внутри каждого исходного
кольца одна положительная мера по t=(κL₀)² для всех энергетических классов
и обеих кинетик. Прямой контроль использует исходные узлы и обычную
формулу Гаусса удвоенного порядка. Ограничение ранга относится только
к полному поиску полюсов. При превышении останется прямой расчёт, а
приёмка по полюсам заблокирована. На направлении корректировки заряда
в подготовке возможно ещё до `radial_nodes` обращений при той же Γ.
С `radial_inertia=true` до выборки считаем инерцию на гранях, а затем
для всех колец сохраняем также составную прямую опору по двум половинам.
"""
function linked_modular_radial_plan(nz::Int,ne::Int,nk::Int,modes::Int,periods::Int,shift::Int;
        radial_rule::Symbol=:rational,radial_order::Int=8,radial_nodes::Int=256,radial_rank::Int=256,radial_inertia::Bool=false)
    nz>=2 && ne>=2 && nk>=2 && 0<=modes<=nz && periods>=3 && isodd(periods) &&
        -ne<shift<ne && radial_rule in (:gauss,:rational) && 2<=radial_order<=32 &&
        radial_order<=radial_nodes<=1024 && 1<=radial_rank<=4096 ||
        throw(ArgumentError("неверные размеры, порядок, число узлов или ранг радиальной меры"))
    d = iszero(shift) ? ne : abs(shift)
    length_max = big(periods)-1+cld(ne,d)
    width = iszero(modes) ? nz : modes
    rank = length_max*width
    candidates = (big(ne)+big(periods-1)*d)*width
    max(rank,candidates)<=typemax(Int) || throw(ArgumentError("переполнение ранга цепи"))
    use_poles = radial_rule===:rational && rank<=radial_rank
    pole = use_poles ? _modular_radial_pole_bytes(nz,width,Int(length_max),candidates) : big(0)
    # Выход, прямой контроль, удвоение порядка, временные матрицы при
    # пересборке, накопители и линейные оценки. Полюса ищем поочерёдно.
    matrix = 16big(nz)^2*ne*nk
    face = 8big(nz+1)*ne*nk
    cap = radial_rule===:gauss || !use_poles ? radial_order : radial_nodes
    scalar = 1024big(cap)*nk+16big(radial_order)^2*4096 + (use_poles ? 256candidates : 0)
    extra = 28matrix+28face+8big(nz)*nk+pole+scalar+2^20
    inspection = NamedTuple()
    if radial_inertia
        inertia = _modular_radial_inertia_bytes(nz,modes,Int(length_max),d,radial_rank)+64big(d)*nk
        extra += inertia+14matrix+14face+1024big(nk)*4radial_order
        inertia<=typemax(Int) || throw(ArgumentError("переполнение бюджета инерции"))
        inspection = (;radial_inertia,classes=d,subdivided_order=4radial_order,inertia_bytes=Int(inertia))
    end
    extra<=typemax(Int) || throw(ArgumentError("переполнение бюджета площади кольца"))
    return (;radial_rule,radial_order,radial_nodes,radial_rank,rank=Int(rank),
        candidates=Int(candidates),use_poles,pole_bytes=Int(pole),extra_bytes=Int(extra),
        max_real=1+cap+2radial_order+get(inspection,:subdivided_order,0),
        control_order=2radial_order,inspection...)
end

function _modular_radial_selection(q,rule,order,nodes,rank,cell,accelerator,radial_inertia=false)
    if rule===:original
        isnothing(order) && isnothing(nodes) && isnothing(rank) ||
            throw(ArgumentError("radial_order, radial_nodes и radial_rank требуют радиальную квадратуру"))
        radial_inertia && throw(ArgumentError("для контроля инерции нужен интеграл по площади кольца"))
        return nothing
    end
    isnothing(cell) && accelerator===:none && q.line.margin==0 ||
        throw(ArgumentError("для сравнения по площади кольца нужны центры энергии и полные матрицы"))
    (;nz,ne,nk) = q.op
    modes = first(q.line.spaces).plan.modes
    plan = linked_modular_radial_plan(nz,ne,nk,modes,2q.line.h+1,q.line.shift;
        radial_rule=rule,radial_order=something(order,8),radial_nodes=something(nodes,256),
        radial_rank=something(rank,256),radial_inertia)
    bytes = big(q.storage.required_bytes)+plan.extra_bytes
    bytes<=q.max_bytes || throw(ArgumentError("квадратура по площади кольца требует до $bytes байт"))
    return plan
end
