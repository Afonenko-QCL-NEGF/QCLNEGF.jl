export linked_source_grid, linked_source_potential, linked_source_covariance,
    linked_source_transition, linked_source_lo

struct _LinkedSourceGrid
    source_faces_nm::Vector{Float64}
    target_faces_nm::Vector{Float64}
    parent::Vector{Int}
    signatures::NTuple{3,NTuple{32,UInt8}}
end

_source_signatures(source,target,parent) =
    map(v->Tuple(sha256(reinterpret(UInt8,v))),(source,target,parent))

function _check_source_grid(grid)
    _source_signatures(grid.source_faces_nm,grid.target_faces_nm,grid.parent)==grid.signatures ||
        throw(ArgumentError("изменилась сетка источников или схема переноса"))
    return nothing
end

function _source_faces(source,target,layers,interfaces)
    length(layers)>=2 && first(layers)==0 && all(isfinite,layers) &&
        all(>(0),diff(layers)) && all(isfinite,interfaces) && all(>(0),diff(interfaces)) ||
        throw(ArgumentError("ожидались грани слоёв от нуля и упорядоченные интерфейсы в нм"))
    tol = 16eps(Float64)*last(layers)
    for faces in (source,target)
        length(faces)>=2 && all(isfinite,faces) && all(>(0),diff(faces)) &&
            abs(first(faces))<=tol && abs(last(faces)-last(layers))<=tol ||
            throw(ArgumentError("сетка должна покрывать ровно один период"))
        for axis in (layers,interfaces)
            previous = 0
            for z in axis
                index = _linked_matching_face(faces,z,tol)
                previous < index ||
                    throw(ArgumentError("разные границы одной оси совпали на сетке"))
                previous = index
            end
        end
    end
    return tol
end

"""
    linked_source_grid(source_faces_nm, target_faces_nm; layer_faces_nm, interfaces_nm)

Зафиксировать сетку кусочно-постоянного случайного потенциала на одном
периоде. Электронная сетка должна содержать все грани источников. Обе
сетки включают швы, грани слоёв и гетероинтерфейсы с точностью 16εL.
Все оси заданы в нм от нуля. Возвращаемый `parent[j]` указывает ячейку
источника для электронной ячейки j. Входные векторы копируются. Сохранённые
оси и `parent` перед применением сверяются с исходными подписями.
"""
function linked_source_grid(source_faces_nm,target_faces_nm;layer_faces_nm,interfaces_nm)
    source,target,layers,interfaces = map(x->collect(Float64,x),
        (source_faces_nm,target_faces_nm,layer_faces_nm,interfaces_nm))
    tol = _source_faces(source,target,layers,interfaces)
    indices = [_linked_matching_face(target,z,tol) for z in source]
    first(indices)==1 && last(indices)==length(target) && all(>(0),diff(indices)) ||
        throw(ArgumentError("электронная сетка должна сохранять каждую грань источников"))
    parent = Vector{Int}(undef,length(target)-1)
    for i in 1:length(source)-1
        parent[indices[i]:indices[i+1]-1] .= i
    end
    return _LinkedSourceGrid(source,target,parent,_source_signatures(source,target,parent))
end

"""
    linked_source_potential(grid, values)

Продолжить значения потенциала на электронные ячейки без изменения единиц.
Каждый дочерний интервал видит тот же потенциал, что и родительский.
Множитель √Δz относится к амплитуде состояния.
"""
function linked_source_potential(grid::_LinkedSourceGrid,values::AbstractVector{<:Real})
    _check_source_grid(grid)
    length(values)==length(grid.source_faces_nm)-1 ||
        throw(DimensionMismatch("ожидалось одно значение потенциала на ячейку источников"))
    all(isfinite,values) || throw(ArgumentError("неконечный потенциал"))
    return values[grid.parent]
end

function _source_covariance(grid,C,mode)
    mode in (:full,:diagonal) || throw(ArgumentError("нужна ковариация :full или :diagonal"))
    ns = length(grid.source_faces_nm)-1
    size(C)==(ns,ns) || throw(DimensionMismatch("ковариация вне сетки источников"))
    isreal(C) && issymmetric(C) && all(isfinite,C) ||
        throw(ArgumentError("требуется вещественная симметричная ковариация потенциала"))
    A = Matrix{Float64}(real(C))
    all(isfinite,A) && all(>=(0),diag(A)) &&
        eigmin(Symmetric(A)) >= -64eps(Float64)*ns*maximum(abs,A) ||
        throw(ArgumentError("ковариация источников не положительно полуопределена"))
    return mode===:diagonal ? Diagonal(A) : Symmetric(A)
end

"""
    linked_source_covariance(grid, C; covariance, max_bytes)

Плотная опора для одного периода. Вариант `:diagonal` берёт диагональ
на сетке источников до переноса. В обоих вариантах дочерние ячейки одного
источника полностью коррелированы. Бюджет в байтах относится к выходной
матрице Float64. Для тонкой сетки используйте [`linked_source_transition`](@ref).
"""
function linked_source_covariance(grid::_LinkedSourceGrid,C::AbstractMatrix;
        covariance::Symbol,max_bytes::Int)
    _check_source_grid(grid)
    8big(length(grid.parent))^2<=max_bytes ||
        throw(ArgumentError("бюджета для плотной ковариации недостаточно"))
    A = _source_covariance(grid,C,covariance)
    return A[grid.parent,grid.parent]
end

"""
    linked_source_transition(grid, C, left, right; covariance)

Средний квадрат матричного элемента случайного потенциала для двух
нормированных состояний открытой цепи в метрике БДД. Координаты внутри
каждого периода идут подряд. Для Ванье передавайте развёрнутые состояния
`space.W * v`. Ковариация C задаётся на одном периоде, разные периоды
независимы. В `amplitudes[i,m]` суммируются произведения conj(left)·right
для ячейки источника i в периоде m. В `variance` суммируются квадратичные
формы по периодам в единицах C. Плотная матрица на тонкой сетке не нужна.
"""
function linked_source_transition(grid::_LinkedSourceGrid,C::AbstractMatrix,
        left::AbstractVector,right::AbstractVector;covariance::Symbol)
    _check_source_grid(grid)
    nz = length(grid.parent)
    m,r = divrem(length(left),nz)
    m>0 && iszero(r) && length(right)==length(left) ||
        throw(DimensionMismatch("ожидались состояния на целом числе одинаковых периодов"))
    Base.require_one_based_indexing(left,right)
    all(v->abs(sum(abs2,v)-1)<=1e-10,(left,right)) ||
        throw(ArgumentError("состояния должны иметь единичную норму в метрике БДД"))
    A = _source_covariance(grid,C,covariance)
    amplitudes = zeros(ComplexF64,size(A,1),m)
    for period in 1:m, j in 1:nz
        z = (period-1)*nz+j
        amplitudes[grid.parent[j],period] += conj(left[z])*right[z]
    end
    variance = real(dot(amplitudes,A*amplitudes))
    return (;variance,amplitudes)
end

"""
    linked_source_lo(grid, physical, scales, q_nm_inv)

Ядро объёмных LO в центрах фиксированных ячеек источников при одной
передаче поперечного импульса в нм⁻¹. Используется тот же аналитический
интеграл по продольному импульсу, что в [`linked_reference_kernels`](@ref)
с `lo_longitudinal=:continuum`. Возвращает `screening_nm_inv` и
`covariance` в единицах E₀²L₀² до угловой и радиальной квадратур и
до множителей Бозе.
"""
function linked_source_lo(grid::_LinkedSourceGrid,p,s,q_nm_inv::Real)
    _check_source_grid(grid)
    unit = s.L₀_m*1e9
    required,_,_ = RefOps._required_spatial_faces(p,s)
    _source_faces(grid.source_faces_nm,grid.target_faces_nm,required .* unit,
        sort(ustrip.(u"nm",p.interfaces)))
    screening = N._scaled_physics(p,s).qᴸᴼ_s
    scale = _linked_lo_scale(p,s)
    q = Float64(q_nm_inv)*unit
    isfinite(q) && q>=0 && isfinite(screening) && screening>0 && isfinite(scale) && scale>=0 ||
        throw(ArgumentError("неверные передача импульса, экранирование или сила LO"))
    faces = grid.source_faces_nm
    x = (faces[1:end-1] .+ faces[2:end]) ./ (2unit)
    covariance = _continuum_lo_covariance(abs.(x .- transpose(x)),q,screening,scale)
    return (;covariance,screening_nm_inv=screening/unit)
end
