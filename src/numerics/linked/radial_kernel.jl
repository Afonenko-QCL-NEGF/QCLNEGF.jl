export group_radial_kernels!

# Границы вложенных блоков определяются числом узлов. Нормировка внутри
# каждого блока всегда по исходной мере, в том числе у краёв окна.
function _radial_blocks(w,groups)
    n = length(w)
    groups isa Int && 1<=groups<=n && all(x->isfinite(x) && x>0,w) &&
        isfinite(sum(w)) || throw(ArgumentError("неверные группы или мера ядра"))
    return [fld((a-1)*n,groups)+1:fld(a*n,groups) for a in 1:groups]
end

"""
    group_radial_kernels!(v, groups; reduced=false)

Усреднить свежие ядра по двум радиальным индексам с весами κdκ/(2π).
У LA каждый перенос усредняется до применения двух тепловых множителей.
Изменяет массивы v на месте. Пользоваться только возвращённым объектом.
При одной группе и reduced=true в БДД сначала суммируются G, затем
применяется одно ядро. Остальные режимы сохраняют попарную свёртку.
"""
@views function group_radial_kernels!(v::LocalCollisionKernels,groups;reduced::Bool=false)
    w = v.weights_k
    groupsets = _radial_blocks(w,groups)
    !isnothing(v.la) && v.la.weights_k==w && iszero(v.radial_groups) &&
        (!reduced || groups==1) || throw(ArgumentError("нужны исходные ядра с LA, сокращение только для одной группы"))
    issymmetric(v.interface_pair) || throw(ArgumentError("нарушена взаимность IFR"))
    lo,ii,la = v.lo_covariance,v.impurity_covariance,v.la.covariance
    for j in eachindex(w), i in 1:j
        lo[:,:,i,j]==lo[:,:,j,i] && ii[:,:,i,j]==ii[:,:,j,i] ||
            throw(ArgumentError("нарушена взаимность LO или примеси"))
    end
    for b in 1:groups, a in 1:b
        A,B = groupsets[a],groupsets[b]
        length(A)==length(B)==1 && continue
        wa,wb = sum(w[A]),sum(w[B])
        x = zeros(eltype(lo),size(lo,1),size(lo,2))
        y = zeros(eltype(ii),size(ii,1),size(ii,2))
        z = zeros(eltype(la),size(la)[1:3])
        f = 0.
        for j in B, i in A
            α = (w[i]/wa)*(w[j]/wb)
            x .+= α .* lo[:,:,i,j]
            y .+= α .* ii[:,:,i,j]
            z .+= α .* la[:,:,:,_la_pair(i,j)]
            f += α*v.interface_pair[i,j]
        end
        for j in B, i in A
            lo[:,:,i,j] .= lo[:,:,j,i] .= x
            ii[:,:,i,j] .= ii[:,:,j,i] .= y
            la[:,:,:,_la_pair(i,j)] .= z
            v.interface_pair[i,j] = v.interface_pair[j,i] = f
        end
    end
    return typeof(v)(v.coordinate_frame,w,v.acoustic,v.alloy,v.interface_probes,
        v.interface_pair,v.interface,v.interface_covariance,lo,ii,v.lo_plus,v.lo_minus,
        v.bose,v.la,groups,reduced)
end

# Интегрируем только вход свёртки. Дайсон, плотность и ток видят все k.
function _radial_sum(X,w)
    isnothing(X) && return nothing
    size(X,4)==length(w) || throw(DimensionMismatch("число радиусов G"))
    Y = zeros(eltype(X),size(X,1),size(X,2),size(X,3),1)
    @views for k in eachindex(w)
        Y[:,:,:,1] .+= w[k].*X[:,:,:,k]
    end
    return Y
end

function _single_op(op)
    return (;op...,wk=[1.],interfaces=op.interfaces[1:1,1:1],reduced=false)
end

function _single_plan(plan,op)
    # C содержит вес входного кольца. В сокращённом варианте этот
    # вес уже вошёл в сумму G. Переиспользуем память полной полосы.
    function compact(x)
        isnothing(x) && return nothing
        m,_,l = size(x)
        return reshape(view(vec(x),1:m*l),m,1,l)
    end
    C = view(plan.C,1:length(plan.shifts),1:1,:) ./ first(op.wk)
    return (;plan...,C,work=compact(plan.work),odd=compact(get(plan,:odd,nothing)))
end

function _replicate_radial!(S)
    @views for k in 2:size(S,4)
        S[:,:,:,k] .= S[:,:,:,1]
    end
    return S
end
