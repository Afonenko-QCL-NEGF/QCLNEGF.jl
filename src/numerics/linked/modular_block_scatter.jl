# Для одной пары физических координат источник читается один раз
# на группу назначения. Коэффициенты уже включают меру входного кольца
# и ковариацию. Порядок слагаемых совпадает с _modular_apply!.
struct _ModularBlockEdge
    input::Int
    first::Int
    last::Int
    shift::Int
    emission::Float64
    absorption::Float64
end

function _modular_block_layout(op)
    # Общее разбиение колец. На M9 два результата из-за LO, при этом
    # слагаемые LA общие для обоих и складываются после своего LO.
    group = ones(Int,op.nk)
    halo = 0
    symmetric = true
    for t in op.terms
        C = t.covariance
        isnothing(t.probes) || throw(ArgumentError("амплитудная IFR требует прямой свёртки"))
        ng = length(t.rings.blocks)
        size(C,1)==op.nz && size(C,2) in (1,op.nz) &&
            size(C,3)==length(t.shifts)==length(t.emission)==length(t.absorption) &&
            size(C,4)==_modular_pairs(ng) && length(t.rings.group)==op.nk ||
            throw(DimensionMismatch("оси блоков рассеяния"))
        all(>=(0),t.shifts) && all(isfinite,t.emission) && all(isfinite,t.absorption) &&
            all(isfinite,C) || throw(ArgumentError("неверная передача или ковариация"))
        for m in t.shifts
            m<op.ne && (halo=max(halo,m))
        end
        for (i,b) in enumerate(t.rings.blocks)
            all(k->t.rings.group[k]==i,b) || throw(ArgumentError("неверные группы колец"))
        end
        if size(C,2)>1
            symmetric &= all(issymmetric,eachslice(C;dims=(3,4)))
        end
    end
    for k in 2:op.nk
        split = any(t->t.rings.group[k]!=t.rings.group[k-1],op.terms)
        group[k] = group[k-1]+split
    end
    return (;group,halo,symmetric)
end

function _modular_block_edges!(edges,op,group,i,j)
    empty!(edges)
    for t in op.terms
        C = t.covariance
        diag = size(C,2)==1
        diag && i!=j && continue
        col = diag ? 1 : j
        for ki in 1:op.nk
            w = op.wk[ki]
            for (g,b) in enumerate(t.rings.blocks)
                pair = _la_pair(t.rings.group[ki],g)
                lo,hi = group[first(b)],group[last(b)]
                for r in eachindex(t.shifts)
                    c = C[i,col,r,pair]
                    m = t.shifts[r]
                    (iszero(c) || m>=op.ne) && continue
                    em = iszero(m) ? w*c : (w*t.emission[r])*c
                    ab = iszero(m) ? em : (w*t.absorption[r])*c
                    iszero(em) && iszero(ab) && continue
                    push!(edges,_ModularBlockEdge(ki,lo,hi,m,em,ab))
                end
            end
        end
    end
    return nothing
end

# Соседние строки — вещественная и мнимая части пары. Два столбца
# на кольцо относятся к L и P. Запас пополняется фактическими входами
# соседнего участка, за пределами всего рабочего окна остаются нули.
function _modular_block_pack!(X,L,P,i,j,start,len,halo)
    @inbounds for k in axes(L,4), r in 1:len+2halo
        e = start+r-1-halo
        if 1<=e<=size(L,3)
            l,p = L[i,j,e,k],P[i,j,e,k]
            X[2r-1,2k-1],X[2r,2k-1] = real(l),imag(l)
            X[2r-1,2k],X[2r,2k] = real(p),imag(p)
        else
            X[2r-1,2k-1] = X[2r,2k-1] = X[2r-1,2k] = X[2r,2k] = 0.
        end
    end
    return nothing
end

# Векторизуем только независимые энергии и части комплексных чисел.
# Две прибавки в исходном порядке принципиальны при компенсации.
# Во второй кинетике веса испускания и поглощения меняются местами.
@inline function _modular_block_add!(Y,X,edge,offset,rows)
    h = 2edge.shift
    @inbounds for side in 0:1
        src = 2edge.input-1+side
        a,b = 2edge.first-1+side,2edge.last-1+side
        w = side==0 ? edge.emission : edge.absorption
        v = side==0 ? edge.absorption : edge.emission
        if iszero(h)
            if a==b
                @simd ivdep for r in 1:rows
                    Y[r,a] += w*X[offset+r,src]
                end
            else
                for r in 1:rows
                    x = w*X[offset+r,src]
                    for g in a:2:b
                        Y[r,g] += x
                    end
                end
            end
        elseif a==b
            @simd ivdep for r in 1:rows
                x = w*X[offset+h+r,src]
                y = v*X[offset-h+r,src]
                Y[r,a] = (Y[r,a]+x)+y
            end
        elseif b==a+2
            @simd ivdep for r in 1:rows
                x = w*X[offset+h+r,src]
                y = v*X[offset-h+r,src]
                Y[r,a] = (Y[r,a]+x)+y
                Y[r,b] = (Y[r,b]+x)+y
            end
        else
            for r in 1:rows
                x = w*X[offset+h+r,src]
                y = v*X[offset-h+r,src]
                for g in a:2:b
                    Y[r,g] = (Y[r,g]+x)+y
                end
            end
        end
    end
    return nothing
end

function _modular_block_store!(out,Y,group,i,j,start,len,mirror)
    @inbounds for k in eachindex(group)
        a = 2group[k]
        for r in 1:len
            e = start+r-1
            n = complex(Y[2r-1,a-1],Y[2r,a-1])
            p = complex(Y[2r-1,a],Y[2r,a])
            out.n[i,j,e,k],out.p[i,j,e,k] = n,p
            if mirror && i!=j
                out.n[j,i,e,k],out.p[j,i,e,k] = conj(n),conj(p)
            end
        end
    end
    return nothing
end

"""
    _modular_block_scatter(op,L,P;workers=1)

Суммарные инжекции n,p на физических ячейках (z,z,E,k) с теми же
мерами и порядком слагаемых, что при `linked_modular_scatter` с
`channels=false`. Для точных эрмитовых входов и симметричных ковариаций
достаточно одного треугольника. В пределах допуска на эрмитовость
сохраняются обе исходные половины без усреднения. Амплитудные зонды
не поддерживаются. Временная память на работника ограничена участком
энергий с запасами, двумя блоками кинетик и списком передач одной пары.
"""
function _modular_block_scatter(op::LinkedModularKernels,L,P;workers::Int=1)
    workers>0 || throw(ArgumentError("число работников должно быть положительным"))
    _modular_occupation(op,L)
    _modular_occupation(op,P)
    (;nz,ne,nk) = op
    (;group,halo,symmetric) = _modular_block_layout(op)
    mirror = symmetric && all(ishermitian,eachslice(L;dims=(3,4))) &&
        all(ishermitian,eachslice(P;dims=(3,4)))
    pairs = mirror ? _modular_pairs(nz) : nz*nz
    # Укладка входов и сложение на выходе имеют разные рабочие размеры.
    # На каждом участке работник целиком обрабатывает пару координат.
    slab,tile = min(ne,512),min(ne,64)
    slabs = cld(ne,slab)
    count = pairs*slabs
    slots = min(workers,Threads.nthreads(:default),count)
    out = (;n=Array{ComplexF64}(undef,size(L)),p=Array{ComplexF64}(undef,size(P)))
    N._production_worker_ranges!(count,slots;nested=true) do _,lo,hi
        X = Matrix{Float64}(undef,2*(slab+2halo),2nk)
        Y = Matrix{Float64}(undef,2tile,2last(group))
        edges = _ModularBlockEdge[]
        previous = 0
        for job in lo:hi
            pair = cld(job,slabs)
            i,j = mirror ? _la_sites(pair) : (mod1(pair,nz),cld(pair,nz))
            if previous!=pair
                _modular_block_edges!(edges,op,group,i,j)
                previous = pair
            end
            start = (mod1(job,slabs)-1)*slab+1
            len = min(slab,ne-start+1)
            _modular_block_pack!(X,L,P,i,j,start,len,halo)
            for offset in 0:tile:len-1
                n = min(tile,len-offset)
                fill!(Y,0.)
                for edge in edges
                    _modular_block_add!(Y,X,edge,2*(offset+halo),2n)
                end
                _modular_block_store!(out,Y,group,i,j,start+offset,n,mirror)
            end
        end
    end
    all(isfinite,out.n) && all(isfinite,out.p) ||
        throw(ArgumentError("неконечная блочная инжекция"))
    return out
end
