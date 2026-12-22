# Исходная производная нужна после LU для независимой проверки решения.
# Храним только допустимые i по каждому j. В отличие от LAPACK здесь нет
# дополнительных строк заполнения при перестановках и треугольных углов.
struct _FieldBand
    values::Vector{Float64}
    offsets::Vector{Int}
    band::Int
end

function _field_band_length(n,b)
    0<b<n || throw(ArgumentError("неверная ширина полосы производной"))
    return (2b+1)*n-b*(b+1)
end

function _FieldBand(n::Int,b::Int)
    len = _field_band_length(big(n),big(b))
    len<=typemax(Int)÷sizeof(Float64) || throw(ArgumentError("слишком большая производная"))
    offsets = Vector{Int}(undef,n)
    count = 0
    for j in 1:n
        lo,hi = max(1,j-b),min(n,j+b)
        offsets[j] = count+1-lo
        count += hi-lo+1
    end
    return _FieldBand(Vector{Float64}(undef,count),offsets,b)
end

function _field_check_band(A::_FieldBand,n,b)
    length(A.offsets)==n && A.band==b && length(A.values)==_field_band_length(n,b) ||
        throw(DimensionMismatch("узкая исходная полоса производной"))
end

function _field_check_band(A::AbstractMatrix,n,b)
    size(A)==(3b+1,n) || throw(DimensionMismatch("полоса производной для LAPACK"))
end

@inline _field_coefficient(A::_FieldBand,i,j,b) = A.values[A.offsets[j]+i]
@inline _field_coefficient(A::AbstractMatrix,i,j,b) = A[2b+1+i-j,j]
@inline _field_add!(A::AbstractMatrix,i,j,b,x) = (A[2b+1+i-j,j] += x)
@inline _field_add!(a::AbstractVector,i,j,b,x) = (a[b+1+i-j] += x)

# Временная строка на работника. Сумма по Гауссу выполняется ПОСЛЕ
# распределения отклика по контактам. Сохраняем порядок каждого сложения.
function _field_save_row!(A::_FieldBand,a,i,weight,add)
    b = A.band
    for j in max(1,i-b):min(length(A.offsets),i+b)
        ix = A.offsets[j]+i
        y = weight*a[b+1+i-j]
        A.values[ix] = add ? A.values[ix]+y : y
    end
end

_field_radial_tile(n,pad) = min(n,max(256,2pad))

export linked_field_radial_workspace

"""
    linked_field_radial_workspace(n,k,pad,shift,periods,workers)

Размеры рабочих массивов подготовки БДД при интегрировании по площади.
`n` — число внутренних энергий, `k` — число колец, `pad` и `shift`
измеряются в шагах энергетической оси. Поля `original_band`, `lu_band`
и `row_work` даны в байтах. `tile_rows` учитывает оба запаса свёртки.
Это часть планирования памяти, без учёта оператора, истории и контактов.
"""
function linked_field_radial_workspace(n,k,pad,shift,periods,workers)
    all(x->x isa Integer && !(x isa Bool),(n,k,pad,shift,periods,workers)) &&
        min(n,k,pad,periods,workers)>0 && isodd(periods) && 0<abs(big(shift))<n ||
        throw(ArgumentError("неверные размеры радиальной подготовки"))
    n,k,pad,shift,periods,workers = big.((n,k,pad,shift,periods,workers))
    count = n*k
    width = pad+(periods÷2)*abs(shift)
    band = min(count-1,(width+1)*k-1)
    original_band = sizeof(Float64)*_field_band_length(count,band)+sizeof(Int)*count
    lu_band = sizeof(Float64)*(3band+1)*count
    row_work = sizeof(Float64)*(2band+1)*min(count,workers)
    tile_rows = _field_radial_tile(n,pad)+2pad
    return (;original_band,lu_band,row_work,tile_rows)
end
