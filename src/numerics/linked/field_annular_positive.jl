# Положительная формула для малых кинетик. Произведения по собственным
# векторам могут потерять относительную точность даже для полной цепи.
# В каждой точке сначала исключаем окружение и только потом применяем
# положительные источники. Сохраняем контактные строки с обеих сторон.
function _annular_port_point(cell,t)
    (;blocks,rates,frame,d,hop) = cell
    j = length(blocks)÷2+1
    m = length(d)
    A = similar(blocks[j])
    a,b = _annular_side(cell,t,1,A),_annular_side(cell,t,2,A)
    _annular_block!(A,blocks[j],t,d)
    A[1,1] -= a.tail
    A[end,end] -= b.tail
    g = inv(A)
    # V содержит столбцы полной G от источников в центральном периоде.
    # T переносит независимые флуктуации с двух свободных торцов.
    V = similar(g,m+2,m)
    @views begin
        V[2:end-1,:] .= g
        V[1,:] .= (hop*a.port).*g[1,:]
        V[end,:] .= (hop*b.port).*g[end,:]
    end
    T = hop.*V[:,[1,end]]
    T[1,1] += 1
    T[end,end] += 1
    G = hcat(a.port.*T[:,1],V,b.port.*T[:,2])
    W = V*frame
    kinetic = ntuple(length(rates[j])) do i
        D = Diagonal([a.injection[i],b.injection[i]])
        (W*rates[j][i])*W' + (T*D)*T'
    end
    return _annular_blocks(G,kinetic...)
end

function _annular_port_average(cell,rule)
    m = length(cell.d)+2
    acc = _annular_blocks(ntuple(_->zeros(ComplexF64,m,m),1+length(first(cell.rates)))...)
    for (t,w) in zip(rule.nodes,rule.weights)
        p = _annular_port_point(cell,t)
        for (A,V) in zip(acc,p)
            A .+= w.*V
        end
    end
    return acc
end

_annular_distance(x,y) = norm(x-y)/max(norm(x),norm(y),eps(Float64))

function _annular_skew(cell,a)
    function defect(A)
        B = view(A,2:size(A,1)-1,2:size(A,2)-1)
        H = cell.frame'*B*cell.frame
        return max(_annular_distance(A,A'),_annular_distance(H,H'))
    end
    return maximum(defect,Base.tail(values(a.matrices)))
end

# Прямой контроль с двумя положительными правилами. Каждый полюс
# внутри кольца включается в модифицированную меру. Малая кинетика
# сравнивается отдельно на двух порядках. Резольвента, сумма обеих
# кинетик и все наблюдаемые дополнительно сверяются с разложением.
function _annular_positive(cell,ref,limits,rtol)
    (;lo,hi) = cell
    poles = filter(z->lo<=real(z)<=hi,ref.poles)
    v = _annular_positive_orders(cell,ref,limits,rtol,poles,:rational,(8,16,32,64))
    !isnothing(v) && return v
    0<length(poles)<64 || return nothing
    return _annular_positive_orders(cell,ref,limits,rtol,poles,:panels,(12,16,32))
end

function _annular_positive_orders(cell,ref,limits,rtol,poles,method,orders)
    (;lo,hi) = cell
    prior = nothing
    for n in orders
        method===:rational && length(poles)>=n && continue
        rule = try
            method===:rational ? _annular_gauss(poles,lo,hi,n) : _annular_panel_rule(poles,lo,hi,n)
        catch ex
            ex isa Union{ArgumentError,LinearAlgebra.SingularException} || rethrow()
            prior = nothing
            continue
        end
        q = _annular_port_average(cell,rule)
        a = _annular_observe_average(cell,q.G,Base.tail(values(q)),ref)
        if !isnothing(prior)
            err(v) = _resonance_norm(_resonance_sub(a.value,v.value))
            diff,anchor = err(prior),err(ref)
            matrices = map(_annular_distance,a.matrices,prior.matrices)
            old = ref.matrices
            g = _annular_distance(q.G,old.G)
            spectral = _annular_distance(q.L+q.P,old.L+old.P)
            skew = _annular_skew(cell,a)
            scalar = max(_resonance_score(diff,limits),_resonance_score(anchor,limits))
            if scalar<=1 && max(maximum(matrices),g,spectral,skew,prior.closure,a.closure,
                    rule.check)<=rtol
                return (;a,n,error=(;diff,anchor,matrices,g,spectral,skew,rule.check,
                    method,calls=length(rule.nodes),poles))
            end
        end
        prior = a
    end
    return nothing
end
