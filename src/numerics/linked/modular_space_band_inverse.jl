# B = E S − h − Σ, S = R†R. В порядке ближайших блоков обращаем
# следующую верхнетреугольную систему, сохраняя только нужные элементы.
#
#      S  0  −h   0   0
#      0  S  −Σ  −n   0
#      0  0   B  −n  −p
#      0  0   0   B†  0
#      0  0   0   0   B†
#
# В обратной системе блоки (3,3:5) равны G,L,P, блоки (1:2,4)
# дают S⁻¹hL и S⁻¹(ΣL+nG†). Последние нужны для баланса, поэтому
# первые две строки и столбца без него не собираются. Одинаковые
# диагонали хранятся один раз, нулевые блоки нигде не умножаются.
function _modular_band_retarded(ops,i,j)
    (;energy,S,H,Σ) = ops
    at(X) = _modular_band_get(X,i,j)
    return energy*at(S)-at(H)-at(Σ)
end

function _modular_band_block(ops,i,j)
    (;S,H,Σ,N,P,balance) = ops
    at(X) = _modular_band_get(X,i,j)
    b = _modular_band_retarded(ops,i,j)
    isnothing(N) && return (;b)
    a = i==j ? b' : _modular_band_retarded(ops,j,i)'
    n,p = -at(N),-at(P)
    balance || return (;b,a,n,p)
    return (;b,a,n,p,s=at(S),h=-at(H),v=-at(Σ),d=zero(n),c=n)
end

function _modular_band_mul(x,y)
    b = x.b*y.b
    hasproperty(x,:a) || return (;b)
    a = x.a*y.a
    n = x.b*y.n+x.n*y.a
    p = x.b*y.p+x.p*y.a
    hasproperty(x,:s) || return (;b,a,n,p)
    s = x.s*y.s
    h = x.s*y.h+x.h*y.b
    v = x.s*y.v+x.v*y.b
    d = x.s*y.d+x.h*y.n+x.d*y.a
    c = x.s*y.c+x.v*y.n+x.c*y.a
    return (;b,a,n,p,s,h,v,d,c)
end

function _modular_band_sub(x,y)
    return NamedTuple{keys(x)}(map(-,values(x),values(y)))
end

function _modular_band_neg(x)
    return NamedTuple{keys(x)}(map(-,values(x)))
end

function _modular_band_inv(x,i)
    all(isfinite,x.b) || throw(ArgumentError("нечисловая матрица в блоке $i"))
    F = lu(x.b;check=false)
    issuccess(F) || throw(ArgumentError("нулевой блочный ведущий элемент $i, нужно прямое обращение"))
    b = LinearAlgebra.inv!(F)
    all(isfinite,b) || error("нечисловая резольвента в блоке $i")
    hasproperty(x,:a) || return (;b)
    a = b'
    n = -(b*x.n*a)
    p = -(b*x.p*a)
    hasproperty(x,:s) || return (;b,a,n,p)
    s = inv(Hermitian(x.s))
    h = -(s*x.h*b)
    v = -(s*x.v*b)
    d = -(s*(x.h*n+x.d*a))
    c = -(s*(x.v*n+x.c*a))
    return (;b,a,n,p,s=Matrix(s),h,v,d,c)
end

# Обратный проход меняет только диагональные блоки. Пара за пределами
# диагонали даёт все наблюдаемые и совпадающие потоки соседних периодов.
# Храним обычные матрицы в выходе, в том числе для сопряжённой диагонали.
function _modular_band_dense(x)
    return NamedTuple{keys(x)}(map(a->a isa Matrix ? a : Matrix(a),values(x)))
end

function _modular_band_selected(ops)
    count = length(ops.S.diag)
    first = _modular_band_dense(_modular_band_inv(_modular_band_block(ops,1,1),1))
    diag = Vector{typeof(first)}(undef,count)
    diag[1] = first
    upper,lower = similar(diag,count-1),similar(diag,count-1)
    for i in 2:count
        u = _modular_band_block(ops,i-1,i)
        l = _modular_band_block(ops,i,i-1)
        schur = _modular_band_mul(_modular_band_mul(l,diag[i-1]),u)
        pivot = _modular_band_sub(_modular_band_block(ops,i,i),schur)
        diag[i] = _modular_band_dense(_modular_band_inv(pivot,i))
    end
    for i in count-1:-1:1
        u = _modular_band_mul(diag[i],_modular_band_block(ops,i,i+1))
        l = _modular_band_mul(_modular_band_block(ops,i+1,i),diag[i])
        upper[i] = _modular_band_neg(_modular_band_mul(u,diag[i+1]))
        lower[i] = _modular_band_neg(_modular_band_mul(diag[i+1],l))
        diag[i] = _modular_band_sub(diag[i],_modular_band_mul(upper[i],l))
    end
    return (;diag,upper,lower)
end

# Невязка на диагонали произведения B G. Это доступные без развёртки
# полосы блоки тождества. Спектральный скачок сверяется независимо.
function _modular_band_residual(ops,chosen)
    residual = 0.
    count = length(chosen.diag)
    for i in 1:count
        r = size(chosen.diag[i].b,1)
        check = zeros(ComplexF64,r,r)
        scale = 0.
        for j in max(1,i-1):min(count,i+1)
            B = _modular_band_retarded(ops,i,j)
            G = _modular_band_get(chosen,j,i).b
            mul!(check,B,G,1.,1.)
            scale += norm(B)*norm(G)
        end
        residual = max(residual,norm(check-I)/max(scale,1.))
    end
    isfinite(residual) || error("нечисловая невязка полосной резольвенты")
    return residual
end

function _modular_band_slice(space,chosen,field,rows,cols)
    block = space.plan.block
    value = Matrix{ComplexF64}(undef,length(rows),length(cols))
    @views for i in cld(first(rows),block):cld(last(rows),block)
        ri,rs = _modular_band_piece(block,rows,i)
        for j in cld(first(cols),block):cld(last(cols),block)
            ci,cs = _modular_band_piece(block,cols,j)
            source = getproperty(_modular_band_get(chosen,i,j),field)
            value[rs,cs] .= source[ri,ci]
        end
    end
    return value
end
