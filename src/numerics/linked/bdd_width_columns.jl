import SHA

# Два чтения одного верхнего треугольника. В первом проходе нужны все
# пары на коротком отрезке. Во втором нужны все энергии выбранных пар.
const _BDD_WIDTH_TILE=32

"""
    linked_bdd_width_storage(rank, n; block=2, workers=1, refine=false)

Размеры в байтах для [`linked_bdd_width_lines`](@ref) на одном кольце.
`n` — число исходных энергий, уже с учётом всех равномерных позиций.
`buffers` — консервативная сумма численных массивов обоих проходов,
включая таблицы БПФ, коэффициенты и буфер планирования. Объектам Julia,
контекстам SHA, планам библиотек, сборке мусора, чтению и сохранению
результата нужен отдельный резерв. `input` даёт три возможных размера
самой Γ отдельно от рабочих буферов.
"""
function linked_bdd_width_storage(rank,n;block=2,workers=1,refine=false)
    all(x->x isa Int && x>0,(rank,n,block,workers)) && n>=2 && refine isa Bool ||
        throw(ArgumentError("размеры дисперсии одного кольца"))
    r=big(rank)
    a=r*(r+1)÷2
    b=min(big(block),a)
    count=1+Int(refine)
    # Ядра 3×3×2n, шаблон плана и две рабочие таблицы 3×b×2n.
    # Для каждого сдвига сохраняется отдельная ширина, R и обе
    # ориентации H выдаются из одних и тех же трёх буферов.
    shared=16*(18big(n)*count+6b*n+a)+8big(n)
    first_pass=16*(4r^2+(_BDD_WIDTH_TILE+6)*a)
    second_pass=16*(15+count)*b*n
    buffers=shared+workers*(first_pass+second_pass+32a)
    buffers<=typemax(Int) || throw(ArgumentError("слишком велики буферы дисперсии"))
    input=(;dense=16r^2*n,complex_triangle=16a*n,real_triangle=8a*n)
    return (;buffers=Int(buffers),input,block=Int(b),columns=Int(a))
end

function _width_column_axes(W)
    if W isa NamedTuple
        all(k->hasproperty(W,k),(:rank,:length,:read!)) ||
            throw(ArgumentError("нужны rank, length и read! ширины"))
        return W.rank,W.length
    end
    W isa AbstractArray && eltype(W) in (Float64,ComplexF64) ||
        throw(ArgumentError("тип матричной ширины"))
    Base.require_one_based_indexing(W)
    if ndims(W)==3
        r,c,n=size(W)
        r==c || throw(DimensionMismatch("матрицы Γ"))
        return r,n
    end
    ndims(W)==2 || throw(DimensionMismatch("треугольник Γ"))
    n,b=size(W)
    r=Int((isqrt(8big(b)+1)-1)÷2)
    big(r)*(r+1)÷2==b || throw(DimensionMismatch("число столбцов Γ"))
    return r,n
end

function _width_column_read!(dst,W,energies,columns,entries,io)
    if W isa NamedTuple
        fill!(dst,complex(NaN,NaN))
        lock(io) do
            W.read!(dst,energies,columns)
        end
    elseif ndims(W)==2
        copyto!(dst,view(W,energies,columns))
    else
        for (c,a) in enumerate(columns)
            i,j=entries[a]
            for (e,t) in enumerate(energies)
                w=W[i,j,t]
                w==conj(W[j,i,t]) || throw(ArgumentError("неэрмитова Γ"))
                dst[e,c]=w
            end
        end
    end
    all(isfinite,dst) || throw(ArgumentError("неполное чтение или нечисловая Γ"))
    return dst
end

# Веса совпадают с _area_derivatives. Никакого ограничения отдельных
# элементов матрицы: одна проверка четырёх матриц Безье на весь узел.
@inline function _width_column_pair(A,e,c,diff)
    m=size(diff,1)÷2
    d=f=zero(ComplexF64)
    @inbounds for t in max(-m,1-e):min(m,size(A,1)-e)
        v=A[e+t,c]
        d+=diff[t+m+1,1,1]*v
        f+=diff[t+m+1,2,1]*v
    end
    return d,f
end

function _width_column_factor!(scratch,X,e,entries,diff,limiter)
    A,D,F,Z=scratch
    for (a,(i,j)) in enumerate(entries)
        w=X[e,a]
        i==j && !isreal(w) && throw(ArgumentError("мнимая диагональ Γ"))
        d,f=_width_column_pair(X,e,a,diff)
        A[i,j],D[i,j],F[i,j]=w,d,f
        if i!=j
            A[j,i],D[j,i],F[j,i]=conj(w),conj(d),conj(f)
        end
    end
    λ=_bdd_hermite_factor(t->_area_controls!(Z,A,D,F,1.,1.,t),limiter)
    if iszero(λ)
        # Решающее условие при вырожденной Γ, где обычная проверка
        # Холецкого может не пройти даже на допустимой нулевой матрице.
        vals=eigvals(Hermitian(A))
        first(vals)>=-1e-10*maximum(abs,vals) || throw(ArgumentError("отрицательная Γ"))
    end
    return λ
end

function _width_column_factors(source,g,limiter,workers)
    (;W,r,n,entries,io)=source
    a=length(entries)
    m=size(g.diff,1)÷2
    factors=Vector{Float64}(undef,n)
    slots=min(n,workers)
    seals=Vector{NamedTuple}(undef,slots)
    N._production_worker_ranges!(n,slots;nested=true) do slot,lo,hi
        scratch=ntuple(_->Matrix{ComplexF64}(undef,r,r),4)
        hashes=[SHA.SHA2_256_CTX() for _ in 1:a]
        data=Matrix{ComplexF64}(undef,_BDD_WIDTH_TILE+2m,a)
        first=max(1,lo-m)
        stop=first-1
        for start in lo:_BDD_WIDTH_TILE:hi
            left=max(1,start-m)
            right=min(hi,start+_BDD_WIDTH_TILE-1)
            last=min(n,right+m)
            # Соседи уже загружены на предыдущем отрезке. Переносим
            # хвост на место и дополняем ровно один раз без перечитывания.
            keep=stop-left+1
            if keep>0
                @inbounds for c in 1:a,j in 1:keep
                    data[j,c]=data[j+left-first,c]
                end
            end
            first=left
            X=view(data,1:last-left+1,:)
            if last>stop
                fresh=view(X,keep+1:size(X,1),:)
                _width_column_read!(fresh,W,stop+1:last,1:a,entries,io)
                for c in 1:a
                    SHA.update!(hashes[c],reinterpret(UInt8,view(fresh,:,c)))
                end
            end
            stop=last
            for e in start:right
                factors[e]=_width_column_factor!(scratch,X,e-left+1,entries,g.diff,limiter)
            end
        end
        seals[slot]=(;energies=max(1,lo-m):min(n,hi+m),hashes=SHA.digest!.(hashes))
    end
    return (;factors,seals)
end
