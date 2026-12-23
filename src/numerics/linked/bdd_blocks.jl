export linked_bdd_pack!, linked_bdd_unpack!

# Последние оси остаются неизменными. Поэтому кольцо и любой участок
# его энергетической оси можно восстановить независимо от соседей.
function _bdd_block_axes(A,B)
    ndims(A)>=2 && size(A)==size(B) && size(A,1)==size(A,2)>0 && !isempty(A) ||
        throw(DimensionMismatch("ожидались квадратные блоки на одинаковой мере"))
    Base.require_one_based_indexing(A,B)
    Base.mightalias(A,B) && throw(ArgumentError("перекрывающиеся буферы блока"))
    r=size(A,1)
    return reshape(A,r,r,:),reshape(B,r,r,:)
end

"""
    linked_bdd_pack!(buffer, matrices)

Записать эрмитовы блоки БДД из ComplexF64 в Float64 той же формы.
Каждый срез по первым двум осям записывается линейно в порядке
[`pack_hermitian!`](@ref). Перед записью проверяется точная эрмитовость
без симметризации.
Для верхней комплексной линии h это представление неприменимо.
"""
function linked_bdd_pack!(buffer::AbstractArray{Float64},matrices::AbstractArray{ComplexF64})
    B,A=_bdd_block_axes(buffer,matrices)
    for k in axes(A,3)
        m=view(A,:,:,k)
        ishermitian(m) && all(isfinite,m) ||
            throw(ArgumentError("блок содержит неэрмитову или нечисловую матрицу"))
        pack_hermitian!(view(B,:,:,k),m)
    end
    return buffer
end

"""
    linked_bdd_unpack!(matrices, buffer)

Восстановить блоки ComplexF64, записанные [`linked_bdd_pack!`](@ref).
Оси энергии, кольца и позиции сохраняют порядок входа.
"""
function linked_bdd_unpack!(matrices::AbstractArray{ComplexF64},buffer::AbstractArray{Float64})
    A,B=_bdd_block_axes(matrices,buffer)
    all(isfinite,B) || throw(ArgumentError("нечисловая матрица в блоке"))
    for k in axes(A,3)
        unpack_hermitian!(view(A,:,:,k),view(B,:,:,k))
    end
    return matrices
end
