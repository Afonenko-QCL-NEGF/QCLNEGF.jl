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
    linked_bdd_pack_width!(dest, n, p)

Сложить две комплексные эрмитовы инжекции и записать их сумму в
формате [`linked_bdd_pack!`](@ref). Все три массива имеют одинаковые
оси, первые две задают матрицу. Временная память — одна матрица.
Инжекции остаются самостоятельными входами свободного шага.
"""
function linked_bdd_pack_width!(dest::AbstractArray{Float64},n::AbstractArray{ComplexF64},
        p::AbstractArray{ComplexF64})
    B,N=_bdd_block_axes(dest,n)
    _,P=_bdd_block_axes(dest,p)
    width=Matrix{ComplexF64}(undef,size(B,1),size(B,2))
    for k in axes(B,3)
        a,b=view(N,:,:,k),view(P,:,:,k)
        ishermitian(a) && ishermitian(b) || throw(ArgumentError("неэрмитовы инжекции Γ"))
        width .= a .+ b
        linked_bdd_pack!(view(B,:,:,k),width)
    end
    return dest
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
