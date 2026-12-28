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

# Слишком большой рост при исключении — повод сменить факторизацию,
# а не отвергать весь класс. Последний блок не передаёт ошибку на шов.
struct _ModularBandPivot <: Exception
    index::Int
    reason::Symbol
end

_modular_band_stable(scale,B) = scale*opnorm(B,Inf)*sqrt(eps(Float64))<1
_modular_band_restored(scale,Y) = scale*sqrt(eps(Float64))<=maximum(abs,Y)

function _modular_band_inv(x,i;coupling=nothing)
    all(isfinite,x.b) || throw(ArgumentError("нечисловая матрица в блоке $i"))
    F = lu(x.b;check=false)
    issuccess(F) || throw(_ModularBandPivot(i,:singular))
    b = LinearAlgebra.inv!(F)
    if !isnothing(coupling)
        # Обе оценки безразмерны. При потере половины разрядов переходим
        # к LU с выбором ведущего элемента через границу блока.
        scale = max(opnorm(x.b,Inf),coupling)
        _modular_band_stable(scale,b) || throw(_ModularBandPivot(i,:growth))
    end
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

function _modular_band_pivot(ops,i,previous)
    u = _modular_band_block(ops,i-1,i)
    l = _modular_band_block(ops,i,i-1)
    schur = _modular_band_mul(_modular_band_mul(l,previous),u)
    return _modular_band_sub(_modular_band_block(ops,i,i),schur)
end

function _modular_band_adjacent(ops,i,x,y)
    u = _modular_band_mul(x,_modular_band_block(ops,i,i+1))
    l = _modular_band_mul(_modular_band_block(ops,i+1,i),x)
    upper = _modular_band_neg(_modular_band_mul(u,y))
    lower = _modular_band_neg(_modular_band_mul(y,l))
    return _modular_band_sub(x,_modular_band_mul(upper,l)),upper,lower
end

_modular_band_coupling(ops,i) = opnorm(_modular_band_retarded(ops,i+1,i),Inf)

function _modular_band_schur(ops;guard=true)
    count = length(ops.S.diag)
    coupling(i) = guard && i<count ? _modular_band_coupling(ops,i) : nothing
    first = _modular_band_dense(_modular_band_inv(_modular_band_block(ops,1,1),1;coupling=coupling(1)))
    diag = Vector{typeof(first)}(undef,count)
    diag[1] = first
    upper,lower = similar(diag,count-1),similar(diag,count-1)
    for i in 2:count
        pivot = _modular_band_pivot(ops,i,diag[i-1])
        diag[i] = _modular_band_dense(_modular_band_inv(pivot,i;coupling=coupling(i)))
    end
    for i in count-1:-1:1
        # У кинетик два множителя G. Их потери при вычитании могут
        # быть заметны уже при хорошо разрешённом тождестве BG=I.
        kinetic = guard && hasproperty(diag[i],:n)
        if kinetic
            sn,sp = maximum(abs,diag[i].n),maximum(abs,diag[i].p)
        end
        diag[i],upper[i],lower[i] = _modular_band_adjacent(ops,i,diag[i],diag[i+1])
        if kinetic
            _modular_band_restored(sn,diag[i].n) && _modular_band_restored(sp,diag[i].p) ||
                throw(_ModularBandPivot(i,:kinetic))
        end
    end
    return (;diag,upper,lower)
end

function _modular_band_residual_term!(check,ops,i,j,G)
    B = _modular_band_retarded(ops,i,j)
    mul!(check,B,G,1.,1.)
    return norm(B)*norm(G)
end

# У плотных швов Ванье обе строки на концах цепи доступны целиком.
# Внутренние строки BG на соседнем столбце требуют второй полосы G.
function _modular_band_seams(ops,chosen)
    count = length(chosen.diag)
    count==1 && return 0.
    residual = 0.
    for (i,j) in ((1,2),(count,count-1))
        G = _modular_band_get(chosen,i,j).b
        check = zeros(ComplexF64,size(G))
        scale = _modular_band_residual_term!(check,ops,i,i,G)
        scale += _modular_band_residual_term!(check,ops,i,j,chosen.diag[j].b)
        residual = max(residual,norm(check)/max(1.,scale))
    end
    return residual
end

# Проверяем диагональные блоки BG и доступные строки на швах.
function _modular_band_residual(ops,chosen)
    residual = _modular_band_seams(ops,chosen)
    count = length(chosen.diag)
    for i in 1:count
        r = size(chosen.diag[i].b,1)
        check = zeros(ComplexF64,r,r)
        scale = 0.
        for j in max(1,i-1):min(count,i+1)
            G = _modular_band_get(chosen,j,i).b
            scale += _modular_band_residual_term!(check,ops,i,j,G)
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
