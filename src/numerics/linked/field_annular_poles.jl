# Одноканальные стыки соседних блоков. Ровно одна комплексная точка
# нужна для всех умножений в подпространстве Арнольди.
function _annular_inverse(blocks,d,hop,z)
    m,b = length(d),length(blocks)
    m>=2 && b>0 && all(a->size(a)==(m,m),blocks) ||
        throw(DimensionMismatch("матрицы поверхностного исключения"))
    all(x->isfinite(x) && x>0,d) && isfinite(hop) && isreal(hop) &&
        isfinite(z) && imag(z)<0 || throw(ArgumentError("неверный сдвиг или масса"))
    base = Matrix{ComplexF64}[]
    tail = zero(ComplexF64)
    for K in blocks
        A = K-z*Diagonal(d)
        A[1,1] -= hop^2*tail
        R = inv(A)
        push!(base,R)
        tail = R[end,end]
    end
    root = sqrt.(d)
    tmp = Vector{ComplexF64}(undef,m)
    function action!(out,v)
        length(v)==length(out)==m*b || throw(DimensionMismatch("вектор цепи"))
        for j in 1:b
            rows = (j-1)*m+1:j*m
            tmp .= root.*view(v,rows)
            if j>1
                tmp[1] += hop*out[(j-1)*m]
            end
            mul!(view(out,rows),base[j],tmp)
        end
        for j in b:-1:1
            rows = (j-1)*m+1:j*m
            if j<b
                axpy!(hop*out[j*m+1],view(base[j],:,m),view(out,rows))
            end
        end
        for j in 1:b
            seg = view(out,(j-1)*m+1:j*m)
            seg .*= root
        end
        return out
    end
    return action!
end

_annular_radius(z) = max(abs(z+sqrt(z^2-1)),abs(z-sqrt(z^2-1)))

# Ритцевы значения выбираются до вычисления J и L. Оценка невязки
# относится к обратному оператору и не удостоверяет полноту списка.
function _annular_poles(blocks,d,hop,lo,hi;depth=24,radius=2.5,tol=1.e-8)
    n = length(blocks)*length(d)
    0<=lo<hi && isfinite(hi) && depth isa Int && depth>=2 &&
        1<radius<Inf && 0<tol<1 || throw(ArgumentError("неверный поиск полюсов"))
    h = hi-lo
    z = lo+h*(.5-.125im)
    action! = _annular_inverse(blocks,d,hop,z)
    m = min(n,depth)
    Q = zeros(ComplexF64,n,m+1)
    H = zeros(ComplexF64,m+1,m)
    start = view(Q,:,1)
    for i in eachindex(start)
        start[i] = cis(i*i*sqrt(2.))
    end
    normalize!(start)
    used = m
    w = zeros(ComplexF64,m)
    for j in 1:m
        y = view(Q,:,j+1)
        action!(y,view(Q,:,j))
        y .*= h
        basis = view(Q,:,1:j)
        c = view(w,1:j)
        for iter in 1:2
            mul!(c,basis',y)
            view(H,1:j,j) .+= c
            mul!(y,basis,c,-1.,1.)
        end
        β = norm(y)
        H[j+1,j] = β
        if β<=128eps(Float64)*max(1.,norm(view(H,1:j,j)))
            used = j
            break
        end
        y ./= β
    end
    F = eigen(H[1:used,1:used])
    good = NamedTuple[]
    rejected = NamedTuple[]
    for (j,θ) in enumerate(F.values)
        iszero(θ) && continue
        p = z+h/θ
        dist = _annular_radius(2*(p-lo)/h-1)
        dist<=radius || continue
        r = abs(H[used+1,used]*F.vectors[end,j]/θ)
        if r>tol
            push!(rejected,(;p,r,dist))
            continue
        end
        if imag(p)<=0
            (real(p)<lo || real(p)>hi) && imag(p)>=-max(tol,eps(Float64))*h && continue
            throw(ArgumentError("нет затухания у близкого полюса"))
        end
        push!(good,(;p,r,dist))
    end
    sort!(good;by=x->x.dist)
    return (;poles=ComplexF64[t.p for t in good],error=Float64[t.r for t in good],
        radius=Float64[t.dist for t in good],used,unresolved=length(rejected),rejected,z)
end
