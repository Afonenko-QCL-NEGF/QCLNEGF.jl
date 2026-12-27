export linked_modular_inertia

_modular_inertia_failure(reason,zero) = (;reason,low=-1,high=-1,count=-1,zero)

# Проверяем Γ в исходном пространстве до исключения периодов. Для
# Ванье эту проверку можно выполнить на −Σ перед проекцией. Порог
# относится только к знаку, положительная ширина не обнуляется.
function _modular_inertia_causality(A)
    all(isfinite,A) || return :nonfinite
    ishermitian(A) && return :ok
    K = Matrix{ComplexF64}(A)
    Γ = -im .* (K .- K')
    scale = opnorm(Γ,Inf)
    isfinite(scale) || return :nonfinite
    try
        λ = eigmin(Hermitian(Γ))
        isfinite(λ) || return :ambiguous
        return λ < -128size(A,1)*eps(Float64)*scale ? :noncausal : :ok
    catch e
        e isa LinearAlgebra.LAPACKException && e.info>0 && return :ambiguous
        rethrow()
    end
end

function _modular_inertia_hermitian(A)
    K = Matrix{ComplexF64}(A)
    H = ishermitian(K) ? K : 0.5 .* K .+ 0.5 .* K'
    return all(isreal,H) ? real.(H) : H
end

function _modular_inertia_slope(d::AbstractVector)
    all(isreal,d) || return nothing
    slope = Float64.(real.(d))
    all(x->0<x<Inf,slope) || return nothing
    return Diagonal(slope)
end

function _modular_inertia_slope(D::AbstractMatrix)
    D isa Diagonal && return _modular_inertia_slope(D.diag)
    isdiag(D) && return _modular_inertia_slope(diag(D))
    tol = 128size(D,1)*eps(Float64)*opnorm(D,Inf)
    isfinite(tol) && opnorm(D-D',Inf)<=tol || return nothing
    H = _modular_inertia_hermitian(D)
    # У точно вырожденной D последний квадрат диагонали Холецкого
    # может стать положительным из-за округления.
    eigmin(Hermitian(H))>tol || return nothing
    return H
end

# Один шов соединяет последнюю координату предыдущего периода с
# первой координатой текущего. Для дополнения Шура достаточно одного
# элемента обратной матрицы. Вырожденный промежуточный блок также
# запрещает заключение о числе полюсов.
function _modular_inertia_endpoint(H,D,t,hop2,prior,scale)
    n = size(H,1)
    shift = hop2*prior.tail
    M = H - t*D
    M[1,1] -= shift
    all(isfinite,M) || return nothing
    if iszero(hop2)
        λ = eigvals!(Hermitian(M))
    else
        λ,V = eigen!(Hermitian(M))
    end
    bound = max(scale,abs(shift),maximum(abs,λ))
    minimum(abs,λ)>256n*eps(Float64)*bound || return nothing
    tail = iszero(hop2) ? 0. : sum(i->abs2(V[n,i])/λ[i],eachindex(λ))
    isfinite(tail) || return nothing
    return (;positive=prior.positive+count(>(0),λ),tail)
end

function _modular_inertia(blocks,D,hop,lo,hi)
    n = size(D,1)
    n>0 && (D isa AbstractVector || size(D,2)==n) && !isempty(blocks) &&
        all(A->A isa AbstractMatrix && size(A)==(n,n),blocks) ||
        throw(DimensionMismatch("размеры блоков пучка A−tD"))
    isreal(hop) || throw(ArgumentError("нужен вещественный шов"))
    all(isfinite,(lo,hi,hop)) && all(isfinite,D) && all(A->all(isfinite,A),blocks) ||
        return _modular_inertia_failure(:nonfinite,false)
    lo<hi || throw(ArgumentError("нужен возрастающий интервал пучка A−tD"))
    zero = all(ishermitian,blocks)
    fail(reason) = _modular_inertia_failure(reason,zero)
    a,b,hop2 = Float64(lo),Float64(hi),abs2(Float64(real(hop)))
    all(isfinite,(a,b,hop2)) || return fail(:nonfinite)
    a<b || return fail(:ambiguous)
    try
        slope = _modular_inertia_slope(D)
        isnothing(slope) && return fail(:slope)
        if !zero
            for A in blocks
                reason = _modular_inertia_causality(A)
                reason===:ok || return fail(reason)
            end
        end
        low = high = (;positive=0,tail=0.)
        dmax = maximum(abs,slope)
        for A in blocks
            H = _modular_inertia_hermitian(A)
            scale = max(1.,maximum(abs,H))
            low = _modular_inertia_endpoint(H,slope,a,hop2,low,max(scale,abs(a)*dmax))
            isnothing(low) && return fail(:ambiguous)
            high = _modular_inertia_endpoint(H,slope,b,hop2,high,max(scale,abs(b)*dmax))
            isnothing(high) && return fail(:ambiguous)
        end
        l,h = low.positive,high.positive
        l>=h || return fail(:ambiguous)
        return (;reason=:ok,low=l,high=h,count=l-h,zero)
    catch e
        e isa LinearAlgebra.LAPACKException && e.info>0 && return fail(:ambiguous)
        rethrow()
    end
end

"""
    linked_modular_inertia(A,D,lo,hi)
    linked_modular_inertia(blocks,d,hop,lo,hi)

Для фиксированных E, U, Σᴿ в единицах E₀ на двух гранях по t=(k∥L₀)²
считает положительные собственные значения (A+A†)/2−tD, где A=E−H₀−Σᴿ,
D положительно определена. В блоковой форме `blocks` — вектор матриц
или массив nz×nz×periods, `d` — общая диагональ D для каждого периода,
`hop` — вещественный шов между последней и первой координатами соседей.

При `reason=:ok` обе границы разрешены. Разность `count=low-high`
для точно эрмитовой A (`zero=true`) равна числу полюсов в открытом
интервале с учётом кратностей. При положительной ширине это только
кандидаты. Пустой список не гарантирует точности квадратуры dt/(4π).
При `:ambiguous`, `:slope`, `:noncausal` или `:nonfinite` все три
счётчика равны −1, необходим дополнительный контроль.
"""
function linked_modular_inertia(A::AbstractMatrix,D::Union{AbstractMatrix,AbstractVector,UniformScaling},
        lo::Real,hi::Real)
    slope = D isa UniformScaling ? fill(D.λ,size(A,1)) : D
    return _modular_inertia((A,),slope,0.,lo,hi)
end

function linked_modular_inertia(blocks::Union{AbstractVector,AbstractArray{<:Number,3}},
        d::AbstractVector,hop::Number,lo::Real,hi::Real)
    items = blocks isa AbstractVector ? blocks : eachslice(blocks;dims=3)
    return _modular_inertia(items,d,hop,lo,hi)
end
