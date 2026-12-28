# При ненадёжном исключении отдельных периодов факторизуем B целиком
# с перестановками строк через швы. Полуширина ленты у БДД равна nz−1,
# у плотных связей Ванье не больше 2b−1 при размере блока b.
function _modular_band_ranges(ops)
    b = ops isa _ModularBandCoordinates ? ops.nz : size(first(ops.S.diag),1)
    width(i) = ops isa _ModularBandCoordinates ? b : size(ops.S.diag[i],1)
    return [(i-1)*b+1:(i-1)*b+width(i) for i in eachindex(ops.S.diag)]
end

function _modular_band_factor(ops,rows;metric=false)
    b,n = length(first(rows)),last(last(rows))
    coordinate = ops isa _ModularBandCoordinates
    w = coordinate ? b-1 : min(2b-1,n-1)
    # В GBTRF первые w строк резервируются под заполнение при выборе
    # ведущего элемента. Главная диагональ лежит в строке 2w+1.
    band = zeros(ComplexF64,3w+1,n)
    for i in eachindex(rows), j in max(1,i-1):min(length(rows),i+1)
        if coordinate && i!=j
            t = ops.H0.ev[min(i,j)*b]
            col = i<j ? first(rows[j]) : last(rows[j])
            band[2w+1+sign(i-j),col] = -t
            continue
        end
        B = coordinate ? _modular_coordinate_retarded(ops,i) :
            metric ? _modular_band_get(ops.S,i,j) : _modular_band_retarded(ops,i,j)
        for (c,col) in enumerate(rows[j]), (r,row) in enumerate(rows[i])
            band[2w+1+row-col,col] = B[r,c]
        end
    end
    all(isfinite,band) || throw(ArgumentError("нечисловая матрица открытой цепи"))
    _,pivots = LinearAlgebra.LAPACK.gbtrf!(w,w,n,band)
    return (;w,n,band,pivots)
end

function _modular_band_solve!(F,Y,trans='N')
    (;w,n,band,pivots) = F
    LinearAlgebra.LAPACK.gbtrs!(trans,w,w,n,band,pivots,Y)
    all(isfinite,Y) || error("нечисловое решение открытой цепи")
    return Y
end

function _modular_band_product!(Y,X,V,rows;add=false)
    add || fill!(Y,0.)
    for i in eachindex(rows)
        if X isa AbstractArray{<:Number,3}
            mul!(view(Y,rows[i],:),view(X,:,:,i),view(V,rows[i],:),1.,1.)
        else
            for j in max(1,i-1):min(length(rows),i+1)
                mul!(view(Y,rows[i],:),_modular_band_get(X,i,j),view(V,rows[j],:),1.,1.)
            end
        end
    end
    return Y
end

function _modular_band_store_column!(chosen,rows,j,key,Y)
    for i in max(1,j-1):min(length(rows),j+1)
        block = _modular_band_get(chosen,i,j)
        copyto!(getproperty(block,key),view(Y,rows[i],:))
    end
end

# На один блок столбцов J нужны V=G†[:,J] и две рабочие матрицы.
# В результате оставляем только b,n,p и, при S≠I, строки баланса d,c.
# Вместо девяти полосных наборов храним не более пяти. Освобождённые
# 4packed, запас 40b² и 4rank*b из плана Ванье покрывают обе LU (≤12nb)
# и рабочие столбцы (≤3nb), n=rank. У БДД нужна лишь одна LU (≤3nb).
function _modular_band_pivoted(ops)
    rows = _modular_band_ranges(ops)
    indices = eachindex(rows)
    F = _modular_band_factor(ops,rows)
    balance = !(ops isa _ModularBandCoordinates) && ops.balance
    S = balance ? _modular_band_factor(ops,rows;metric=true) : nothing
    function storage(i,j)
        b = Matrix{ComplexF64}(undef,length(rows[i]),length(rows[j]))
        isnothing(ops.N) && return (;b)
        n,p = similar(b),similar(b)
        return balance ? (;b,n,p,d=similar(b),c=similar(b)) : (;b,n,p)
    end
    diag = [storage(i,i) for i in indices]
    upper = [storage(i,i+1) for i in 1:length(rows)-1]
    lower = [storage(i+1,i) for i in 1:length(rows)-1]
    chosen = (;diag,upper,lower)
    work = Matrix{ComplexF64}(undef,F.n,length(first(rows)))
    tmp = isnothing(ops.N) ? nothing : similar(work)
    extra = balance ? similar(work) : nothing
    for j in indices
        cols = 1:length(rows[j])
        V = view(work,:,cols)
        fill!(V,0.)
        for (r,row) in enumerate(rows[j])
            V[row,r] = 1.
        end
        _modular_band_solve!(F,V,'C')
        for i in max(1,j-1):min(length(rows),j+1)
            copyto!(_modular_band_get(chosen,j,i).b,view(V,rows[i],:)')
        end
        isnothing(ops.N) && continue
        Y = view(tmp,:,cols)
        for (key,X) in ((:n,ops.N),(:p,ops.P))
            _modular_band_product!(Y,X,V,rows)
            if balance && key===:n
                Z = view(extra,:,cols)
                copyto!(Z,Y)
            end
            _modular_band_solve!(F,Y)
            _modular_band_store_column!(chosen,rows,j,key,Y)
            if balance && key===:n
                _modular_band_product!(Z,ops.Σ,Y,rows;add=true)
                _modular_band_store_column!(chosen,rows,j,:c,_modular_band_solve!(S,Z))
                _modular_band_product!(Z,ops.H,Y,rows)
                _modular_band_store_column!(chosen,rows,j,:d,_modular_band_solve!(S,Z))
            end
        end
    end
    return chosen
end

function _modular_band_selected(ops)
    reason = :none
    index = 0
    initial = nothing
    chosen = try
        _modular_band_schur(ops)
    catch e
        e isa _ModularBandPivot || rethrow()
        reason,index = e.reason,e.index
        nothing
    end
    if !isnothing(chosen)
        residual = _modular_band_residual(ops,chosen)
        residual<=1e-8 && return (;chosen...,residual,method=:schur,fallback=nothing)
        reason,initial = :residual,residual
    end
    # Не сохраняем исходные блоки вместе с прямой факторизацией.
    chosen = nothing
    direct = _modular_band_pivoted(ops)
    residual = _modular_band_residual(ops,direct)
    return (;direct...,residual,method=:pivoted,fallback=(;reason,index,initial))
end
