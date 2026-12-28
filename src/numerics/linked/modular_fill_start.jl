export linked_modular_fill_start

# Помимо основных массивов точки остаются две новые линии и потенциал.
# Блоки для проверки спектра входят в обычный пик до измерения.
function _modular_fill_start_bytes(nz,ne,nk)
    min(nz,ne,nk)>0 || throw(ArgumentError("неверный размер второго старта"))
    bytes = 2sizeof(ComplexF64)*big(nz)^2*ne*nk+sizeof(Float64)*big(nz)
    bytes<=typemax(Int) || throw(ArgumentError("слишком большой размер второго старта"))
    return Int(bytes)
end

function _modular_fill_start_axes(q;allow_zero=false)
    (;op,line) = q
    (;nz,ne,nk) = op
    g = q.el.grids
    -ne<line.shift<ne && (allow_zero || !iszero(line.shift)) && line.voltage==line.shift*op.step &&
        line.step==op.step && line.N==line.M==ne && iszero(line.margin) &&
        line.z==op.en==g.ε && line.nz==nz && line.nk==nk &&
        op.x==g.x && op.widths==g.wˣ && op.radii==g.κ && op.wk==g.wᵏ ||
        throw(ArgumentError("неверное поле или разные оси z,E,k и исходные меры"))
    # В x отдельного описания сетки нет. Сверяем в задаче физические
    # грани, включая шов и все гетероинтерфейсы, для каждой длины цепи.
    faces = [0.;cumsum(op.widths)]
    d = last(faces)
    isfinite(d) && d>0 && all(>(0),op.widths) &&
        all(i->abs(op.x[i]-op.widths[i]/2-faces[i])<=64eps(Float64)*d,1:nz) ||
        throw(ArgumentError("изменены грани физических ячеек"))
    for s in line.spaces
        h = s.geometry
        s.nz==nz && size(h.diagonal)==(nz,nk) && h.widths==op.widths &&
            h.faces==faces && length(h.x)==nz &&
            all(i->abs((h.x[i]-h.x[1])-(op.x[i]-op.x[1])/d)<=64eps(Float64),1:nz) ||
            throw(ArgumentError("грани, кольца или наклон поля отличаются от БДД"))
    end
    return nothing
end

function _modular_fill_start_pair(q,n,p)
    _modular_occupation(q.op,n)
    _modular_occupation(q.op,p)
    all(i->isfinite(n[i]+p[i]),eachindex(n,p)) ||
        throw(ArgumentError("непредставимая ширина второго старта"))
    minimum(_field_positivity((n,p),q.workers))>=-1e-10 ||
        throw(ArgumentError("отрицательная инжекция второго старта"))
    return nothing
end

"""
    linked_modular_fill_start(q,x; fraction::Float64=0.5)

Второй старт в ненулевом поле на тех же физических ячейках, центрах
энергий и кольцах. Умножает `n` на λ = `fraction` и добавляет
(1−λ)n к `p`, где 0 < λ ≤ 1. Обе инжекции в E₀ имеют полные оси
(z,z,E,k) и для координатной БДД, и для функций Ванье. Проверка
эрмитовости и положительности совпадает с `linked_modular_sigma`.
Ширина Γ, дисперсия и запаздывающая функция сохраняются до округления.
Прямое число при фиксированном U умножается на λ.

Возвращает независимые `(;n,p,U,mu)` с прежними U и μ. При λ = 1
производится точное копирование. Дополнительная память для массивов
составляет 32 nz² ne nk + 8 nz байт. При чтении состояния из файла
вызывающая сторона сверяет его исходные оси и меры с задачей `q`.
"""
function linked_modular_fill_start(q,x;fraction::Float64=0.5)
    0<fraction<=1 || throw(ArgumentError("доля заполнения должна быть в (0,1]"))
    _modular_validate_state(q,x)
    Base.require_one_based_indexing(x.U)
    (;nz,ne,nk) = q.op
    required = big(q.storage.required_bytes)+_modular_fill_start_bytes(nz,ne,nk)
    required<=q.max_bytes ||
        throw(ArgumentError("для точки со вторым стартом нужно $required байт"))
    _modular_fill_start_axes(q)
    _modular_fill_start_pair(q,x.n,x.p)
    n = Array{ComplexF64}(undef,nz,nz,ne,nk)
    p = similar(n)
    U = copyto!(Vector{Float64}(undef,nz),x.U)
    if isone(fraction)
        copyto!(n,x.n)
        copyto!(p,x.p)
    else
        rest = 1-fraction
        for i in eachindex(n,p,x.n,x.p)
            n[i] = fraction*x.n[i]
            p[i] = x.p[i]+rest*x.n[i]
        end
        _modular_fill_start_pair(q,n,p)
    end
    return (;n,p,U,x.mu)
end
