# Метка действует только в _modular_prepare. Формат n,p, история
# Андерсона, знак инжекций и переключение режимов остаются штатными.
struct _ModularWFastProblem{M,O,L,E,U,S}
    model::M
    op::O
    line::L
    el::E
    units::U
    storage::S
    pad::Int
    workers::Int
    max_bytes::Int
    separate::Bool
end

_ModularWFastProblem(q,separate) = _ModularWFastProblem(q.model,q.op,q.line,q.el,q.units,
    q.storage,q.pad,q.workers,q.max_bytes,separate)

"""
    _modular_wfast_problem(q)

Пробный путь подготовки E0, M1, M2 и S0…S3 в раме Ванье. Передавать результат
в `_modular_prepare` с полным состоянием. Для свободного шага и всех
измерений оставлять исходную q. Используется тот же полный бюджет
полосного пути. Выбранное обращение требуется лишь для Gᴿ, поскольку
при положительных диагональных источниках штатная кинетика уже строится
из этих блоков через амплитуды.
"""
function _modular_wfast_problem(q)
    (;model,op,line) = q
    modes = _modular_choice(model,op.nk).modes
    0<modes<=op.nz && op.covariance===:diagonal &&
        all(t->isnothing(t.probes) && size(t.covariance,2)==1,op.terms) ||
        throw(ArgumentError("нужна рама Ванье и диагональные физические ядра"))
    line.backend===:band && iszero(line.margin) && line.M==line.N==op.ne &&
        line.nz==op.nz && line.nk==op.nk && line.z==op.en && line.step==op.step &&
        line.voltage==line.shift*op.step && line.d==(iszero(line.shift) ? op.ne : abs(line.shift)) &&
        0<line.slots<=line.d*op.nk && line.h>=1 && q.pad>=0 &&
        line.counts==unique([fld(op.ne,line.d),cld(op.ne,line.d)]) &&
        length(line.counts)==length(line.spaces) ||
        throw(ArgumentError("для подготовки Ванье нужна согласованная полосная задача"))
    for (count,space) in zip(line.counts,line.spaces)
        space.periods==count+2line.h && space.nz==op.nz && space.plan.modes==modes &&
            space.offsets==(-fld(space.periods,2):cld(space.periods,2)-1) ||
            throw(ArgumentError("изменены опора Ванье или границы цепи"))
    end
    line.required_bytes<=q.storage.required_bytes<=q.max_bytes ||
        throw(ArgumentError("не хватает памяти на подготовку Ванье"))
    return _ModularWFastProblem(q,false)
end

struct _ModularWFastOutput
    L::Array{ComplexF64,4}
    P::Array{ComplexF64,4}
end

# При выключенном балансе блоки n,p треугольной обратной системы
# не участвуют ни в одном произведении для Gᴿ. В прямом пути их
# кинетический результат заменяется _modular_band_positive. Здесь
# не строим эти лишние проекции и произведения вообще. Сохраняем
# всю опору каждого источника, включая пересечения границ блоков.
@views function _modular_solve_class!(dest::_ModularWFastOutput,line,U,sigma,n,p,pad,balance,r,k)
    balance && throw(ArgumentError("локальный баланс требует полного свободного шага"))
    (;M,shift,voltage,counts,spaces,z) = line
    (;origin,centres) = _modular_class(M,shift,r)
    space = spaces[length(centres)-first(counts)+1]
    S,N,P = _modular_class_sources(line,space,origin,k,sigma,n,p,pad)
    E = z[origin]
    H = _modular_open_hamiltonian(space,k,U,voltage)
    ops = _modular_band_operators(space,E,H,S,nothing,nothing,nothing,false)
    chosen = _modular_band_selected(ops)
    chosen.residual<=1e-8 || error("невязка полосной резольвенты Ванье выше 10⁻⁸")
    positive = _modular_band_positive(space,ops,chosen,N,P,nothing)
    for m in centres
        e = origin+m*shift
        abs(E+m*voltage-z[e])<=256eps(Float64)*max(1.,abs(z[e]),abs(E)) ||
            error("сдвиг класса изменил физическую энергию")
        j = m-first(space.offsets)+1
        dest.L[:,:,e,k] .= positive.n.blocks[j]
        dest.P[:,:,e,k] .= positive.p.blocks[j]
    end
    return nothing
end

function _modular_prepare_green(q::_ModularWFastProblem,sigma,n::AbstractArray{T,4},p,U) where {T}
    (;line,pad) = q
    (;nz,nk,M,d,slots) = line
    size(n)==size(p)==(nz,nz,M,nk) && size(sigma)==(nz,nz,M+2pad,nk) &&
        T===ComplexF64 && eltype(p)===ComplexF64 && eltype(sigma)===ComplexF64 &&
        U isa AbstractVector{<:Real} && length(U)==nz ||
        throw(DimensionMismatch("ожидались полные физические матрицы и потенциал периода"))
    Base.require_one_based_indexing(sigma,n,p,U)
    all(isfinite,sigma) && all(isfinite,U) ||
        throw(ArgumentError("нечисловая самоэнергия или потенциал Ванье"))
    _modular_positive_sources(reshape(n,nz,nz,:),reshape(p,nz,nz,:),nothing) ||
        throw(ArgumentError("нужны две неотрицательные физические диагонали без подрезки"))
    for k in 1:nk, j in 1:pad, e in (j,M+pad+j)
        A = view(sigma,:,:,e,k)
        norm(A-A')<=1.e-12*max(1.,norm(A)) ||
            throw(ArgumentError("внешняя дисперсия не должна содержать ширину"))
    end
    # В пробе переноса источники суммируются в p, а Σ остаётся прежней.
    # Поэтому никакой связи между Γ и второй парой здесь не навязываем.
    L = fill(complex(NaN,NaN),nz,nz,M,nk)
    out = _ModularWFastOutput(L,copy(L))
    _modular_line_workers!(out,line,U,sigma,n,p,pad,false,d*nk,slots)
    all(isfinite,out.L) && all(isfinite,out.P) || error("неполное покрытие отклика Ванье")
    return (;out.L,out.P)
end

# У :damped прямой шаг сначала складывает каждый механизм отдельно,
# у :thermal, :charge и :transfer — все слагаемые прямо в общий выход.
# Сохраняем порядок даже при чередовании режимов на одном объекте.
_modular_damped(q::_ModularWFastProblem,x,::AbstractArray{T,4};capture=nothing) where {T} =
    _modular_damped_pair(_ModularWFastProblem(q,true),x;capture)

_modular_prepare_scatter(q::_ModularWFastProblem,L::AbstractArray{T,4},P) where {T} =
    linked_modular_scatter(q.op,L,P;workers=q.workers,channels=q.separate)
