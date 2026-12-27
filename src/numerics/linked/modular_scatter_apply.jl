function _modular_occupation(op,X)
    Base.require_one_based_indexing(X)
    size(X)==(op.nz,op.nz,op.ne,op.nk) ||
        throw(DimensionMismatch("ожидались физические матрицы (z,z,E,k)"))
    for k in 1:op.nk, e in 1:op.ne
        scale = defect = 0.
        @inbounds for j in 1:op.nz, i in 1:j
            a,b = X[i,j,e,k],X[j,i,e,k]
            scale = max(scale,abs(a),abs(b))
            defect = max(defect,abs(a-conj(b)))
        end
        isfinite(scale) && defect<=1e-10*scale ||
            throw(ArgumentError("неэрмитова или неконечна матрица при индексах ($e,$k)"))
    end
    return nothing
end

# Амплитудный зонд s задаёт ранговую вершину s' s. Для локальных
# произведений вместо этого используется обычная ковариация по ячейкам.
function _modular_probes!(out,X,probes,w)
    @inbounds for f in axes(probes,1)
        charge = 0.
        for j in axes(X,2), i in axes(X,1)
            charge += probes[f,i]*real(X[i,j])*probes[f,j]
        end
        for j in axes(X,2), i in axes(X,1)
            out[i,j] += (w*charge)*probes[f,i]*probes[f,j]
        end
    end
    return nothing
end

function _modular_pair!(n,p,L,P,C,probes,wn,wp)
    if !isnothing(probes)
        _modular_probes!(n,L,probes,wn*C[1,1])
        _modular_probes!(p,P,probes,wp*C[1,1])
    elseif size(C,2)==1
        @inbounds for i in axes(C,1)
            n[i,i] += wn*C[i,1]*L[i,i]
            p[i,i] += wp*C[i,1]*P[i,i]
        end
    else
        @inbounds for j in axes(C,2), i in axes(C,1)
            n[i,j] += wn*C[i,j]*L[i,j]
            p[i,j] += wp*C[i,j]*P[i,j]
        end
    end
    return nothing
end

@views function _modular_apply!(out,op,t,L,P,workers)
    # Каждый работник полностью собирает свои выходные ячейки.
    count = op.ne*op.nk
    slots = min(workers,Threads.nthreads(:default),count)
    N._production_worker_ranges!(count,slots;nested=true) do _,lo,hi
        for index in lo:hi
            ko,e = cld(index,op.ne),mod1(index,op.ne)
            n,p = out.n[:,:,e,ko],out.p[:,:,e,ko]
            for ki in 1:op.nk
                pair = _la_pair(t.rings.group[ki],t.rings.group[ko])
                w = op.wk[ki]
                for r in eachindex(t.shifts)
                    m = t.shifts[r]
                    C = t.covariance[:,:,r,pair]
                    if iszero(m)
                        _modular_pair!(n,p,L[:,:,e,ki],P[:,:,e,ki],C,t.probes,w,w)
                        continue
                    end
                    em,ab = w*t.emission[r],w*t.absorption[r]
                    if e+m<=op.ne
                        _modular_pair!(n,p,L[:,:,e+m,ki],P[:,:,e+m,ki],C,t.probes,em,ab)
                    end
                    if e>m
                        _modular_pair!(n,p,L[:,:,e-m,ki],P[:,:,e-m,ki],C,t.probes,ab,em)
                    end
                end
            end
        end
    end
    return out
end

"""
    linked_modular_scatter(op,L,P; channels=true, workers=1)

Прямая свёртка `L=-iG^<` и `P=iG^>` в координатах исходных ячеек.
На входе две эрмитовы матрицы размера (z,z,E,k) в единицах 1/E₀.
За пределами энергетического окна обе инжекции отсутствуют. На выходе
`(;n,p,by_channel)` в E₀. Именованный кортеж `by_channel` содержит только
активные каналы. При `channels=false` выделяется лишь сумма, а
`by_channel` равен `nothing`. Веса колец уже включены, спин и
интегрирование по энергии относятся к наблюдаемым.
"""
function linked_modular_scatter(op::LinkedModularKernels,L,P;channels::Bool=true,workers::Int=1)
    workers>0 || throw(ArgumentError("число работников должно быть положительным"))
    _modular_occupation(op,L)
    _modular_occupation(op,P)
    output() = (;n=zeros(ComplexF64,size(L)),p=zeros(ComplexF64,size(L)))
    total = output()
    by_channel = if channels
        parts = map(op.terms) do t
            part = _modular_apply!(output(),op,t,L,P,workers)
            total.n .+= part.n
            total.p .+= part.p
            part
        end
        NamedTuple{op.channels}(Tuple(parts))
    else
        for t in op.terms
            _modular_apply!(total,op,t,L,P,workers)
        end
        nothing
    end
    all(isfinite,total.n) && all(isfinite,total.p) ||
        throw(ArgumentError("неконечная инжекция рассеяния"))
    return (;total.n,total.p,by_channel)
end
