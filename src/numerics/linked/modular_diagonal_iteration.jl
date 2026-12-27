# Компактный вариант только для подготовки. Внешнее состояние и все
# измерения свободных шагов имеют тот же полный формат, что у прямого пути.
function _modular_compact(q,x)
    (;nz,ne,nk) = q.op
    q.model.representation===:bdd_coordinates && q.line.backend===:band &&
        q.op.covariance===:diagonal &&
        all(t->isnothing(t.probes) && size(t.covariance,2)==1,q.op.terms) ||
        throw(ArgumentError("ускорение требует полосной БДД и диагональных ядер"))
    function pack(A)
        a = Array{Float64}(undef,nz,ne,nk)
        Base.require_one_based_indexing(A)
        for k in 1:nk, e in 1:ne, j in 1:nz, i in 1:nz
            z = A[i,j,e,k]
            if i==j
                isreal(z) && isfinite(z) || throw(ArgumentError("требуется вещественная диагональ"))
                a[i,e,k] = real(z)
            else
                iszero(z) || throw(ArgumentError("запрещено отбрасывать недиагональные инжекции"))
            end
        end
        return a
    end
    return (;n=pack(x.n),p=pack(x.p),x.U,x.mu)
end

function _modular_expand(x)
    nz,ne,nk = size(x.n)
    function full(a)
        A = zeros(ComplexF64,nz,nz,ne,nk)
        for k in 1:nk, e in 1:ne, j in 1:nz
            A[j,j,e,k] = a[j,e,k]
        end
        return A
    end
    return (;n=full(x.n),p=full(x.p),x.U,x.mu)
end

const _ModularDiagonalArray = AbstractArray{Float64,3}

_modular_prepare_sigma(q,x,::_ModularDiagonalArray) =
    _modular_diagonal_sigma(x.n,x.p;pad=q.pad,workers=q.workers,max_bytes=q.max_bytes)
_modular_prepare_green(q,S,n::_ModularDiagonalArray,p,U) = _modular_diagonal_green(q,S,n,p,U)
_modular_prepare_scatter(q,L::_ModularDiagonalArray,P) =
    _modular_diagonal_scatter(q.op,L,P;workers=q.workers)

# Счётчик поправок соответствует числу матриц в (E,k), не числу
# скалярных собственных значений. Отрицательная часть входит в норму целиком.
function _modular_clip_diagonal!(trial,nz)
    clipped,amount = 0,0.
    for X in (trial.n,trial.p)
        for start in 1:nz:length(X)
            changed = false
            for i in start:start+nz-1
                a = X[i]
                isfinite(a) || error("нечисловая проба смешивания")
                if a<0
                    changed = true
                    amount += abs2(a)
                    X[i] = 0.
                end
            end
            clipped += changed
        end
    end
    return (;clipped,amount=sqrt(amount))
end

function _modular_clipper(x::_ModularDiagonalArray)
    nz = size(x,1)
    return (t,w)->_modular_clip_diagonal!(t,nz)
end
_modular_unmix(a,x::_ModularDiagonalArray) = reshape(a,size(x))

function _modular_damped(q,x,::_ModularDiagonalArray)
    data = _modular_diagonal_green(q,_modular_prepare_sigma(q,x),x.n,x.p,x.U)
    profile = _modular_charge(q,data.L)
    U,g = _field_poisson(q.el,x.U,q.units.target_dimless,profile)
    src = _modular_prepare_scatter(q,data.L,data.P)
    fresh = (;src.n,src.p,U,x.mu)
    err = _modular_pair_errors(q.op,x,fresh)
    m = (;I=sum(profile),err...,rP=g.r_P,dU=g.delta_U,mean=g.mean)
    all(isfinite,m) && all(isfinite,U) || error("нечисловая диагональная подготовка")
    return fresh,m
end
