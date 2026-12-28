# В полной координатной раме каждый блок содержит ровно один период.
# H остаётся трёхдиагональным, Σ,n,p читаются из исходных локальных
# срезов. Для прямоугольной рамы источников сначала выполняем Q B Q†.
struct _ModularBandCoordinates{T,M,H,A,B,C}
    energy::T
    S::M
    H0::H
    Σ::A
    N::B
    P::C
    nz::Int
    balance::Bool
end

function _modular_coordinate_sources(X,frame,nz)
    isnothing(X) && return nothing
    if isnothing(frame)
        return eltype(X)===ComplexF64 ? X : ComplexF64.(X)
    end
    tmp = Matrix{ComplexF64}(undef,size(frame,2),nz)
    matrices = Array{ComplexF64}(undef,nz,nz,size(X,3))
    for j in axes(X,3)
        mul!(tmp,view(X,:,:,j),frame')
        mul!(view(matrices,:,:,j),frame,tmp)
    end
    return matrices
end

function _modular_coordinate_operators(space,energy,H0,sigma,n,p,frame,balance)
    nz = space.nz
    size(space.kernel)==(nz,nz) && isone(space.kernel) &&
        all(isone,space.metric.diag) && all(iszero,space.metric.upper) &&
        all(iszero,space.metric.lower) ||
        throw(ArgumentError("координатная рама или её метрика изменилась после сборки"))
    Q = !isnothing(frame) && size(frame,2)==nz && isone(frame) ? nothing : frame
    lift(X) = _modular_coordinate_sources(X,Q,nz)
    return _ModularBandCoordinates(energy,space.metric,H0,lift(sigma),lift(n),lift(p),nz,balance)
end

function _modular_coordinate_retarded(ops,j)
    (;nz,H0,Σ,energy) = ops
    offset = (j-1)*nz
    B = -view(Σ,:,:,j)
    for i in 1:nz
        B[i,i] = (energy-H0.dv[offset+i])-Σ[i,i,j]
        i==nz && break
        t = H0.ev[offset+i]
        B[i,i+1] -= t
        B[i+1,i] -= t
    end
    return B
end

function _modular_band_block(ops::_ModularBandCoordinates,i,j)
    i==j || throw(ArgumentError("межпериодный шов БДД задаётся одним элементом"))
    b = _modular_coordinate_retarded(ops,i)
    isnothing(ops.N) && return (;b)
    return (;b,a=b',n=-view(ops.N,:,:,i),p=-view(ops.P,:,:,i))
end

# Обе связи через шов одинаковы в секторах B и B†. У инжекций
# межпериодных элементов нет. Дополнение Шура меняет только (1,1).
function _modular_band_pivot(ops::_ModularBandCoordinates,i,previous)
    x = _modular_band_block(ops,i,i)
    t = ops.H0.ev[(i-1)*ops.nz]
    x.b[1,1] -= (t*previous.b[end,end])*t
    # a = b' использует ту же память.
    if hasproperty(x,:n)
        x.n[1,1] -= (t*previous.n[end,end])*t
        x.p[1,1] -= (t*previous.p[end,end])*t
    end
    return x
end

# В обратном проходе X U и L X имеют один ненулевой столбец и строку.
# Умножаем их по тем же правилам для G и двух кинетик. Получены обе
# стороны каждого шва. Их различие остаётся доступным до эрмитизации.
function _modular_band_adjacent(ops::_ModularBandCoordinates,i,x,y)
    t = ops.H0.ev[i*ops.nz]
    right = NamedTuple{keys(x)}(map(A->t .* view(A,:,ops.nz:ops.nz),values(x)))
    left = NamedTuple{keys(x)}(map(A->t .* view(A,ops.nz:ops.nz,:),values(x)))
    row = NamedTuple{keys(y)}(map(A->view(A,1:1,:),values(y)))
    col = NamedTuple{keys(y)}(map(A->view(A,:,1:1),values(y)))
    upper = _modular_band_mul(right,row)
    lower = _modular_band_mul(col,left)
    contact = NamedTuple{keys(x)}(map(A->view(A,:,1:1),values(upper)))
    correction = _modular_band_mul(contact,left)
    for (D,Z) in zip(values(x),values(correction))
        D .+= Z
    end
    return x,upper,lower
end

function _modular_band_residual_term!(check,ops::_ModularBandCoordinates,i,j,G)
    if i==j
        B = _modular_coordinate_retarded(ops,i)
        mul!(check,B,G,1.,1.)
        return norm(B)*norm(G)
    end
    t = ops.H0.ev[min(i,j)*ops.nz]
    row,col = i<j ? (ops.nz,1) : (1,ops.nz)
    @views check[row,:] .-= t .* G[col,:]
    return abs(t)*norm(G)
end

_modular_band_coupling(ops::_ModularBandCoordinates,i) = abs(ops.H0.ev[i*ops.nz])

# Через границу периодов проходит одна связь. При nz≥2 граничная
# строка B не затрагивает третий блок. Обе стороны каждого шва дают
# независимую проверку BG=0 на всех столбцах соседнего периода.
function _modular_band_seams(ops::_ModularBandCoordinates,chosen)
    (;nz) = ops
    count = length(chosen.diag)
    check = Vector{ComplexF64}(undef,nz)
    residual = 0.
    for i in 1:count
        B = _modular_coordinate_retarded(ops,i)
        for j in (i-1,i+1)
            j in 1:count || continue
            row,col = i<j ? (nz,1) : (1,nz)
            t = ops.H0.ev[min(i,j)*nz]
            G = _modular_band_get(chosen,i,j).b
            a,b = view(B,row,:),view(chosen.diag[j].b,col,:)
            mul!(check,transpose(G),a)
            check .-= t .* b
            scale = norm(a)*norm(G)+abs(t)*norm(b)
            residual = max(residual,norm(check)/max(1.,scale))
        end
    end
    return residual
end

# Сопряжённое направление шва извлекаем до усреднения, как для
# обычной полосы. Матрицы диагоналей не делят память с источниками.
function _modular_coordinate_population(space,chosen,key,j)
    (;nz,geometry) = space
    M = getproperty(chosen.diag[j],key)
    local_block = (M .+ M') ./ 2
    density = real.(diag(local_block))
    flow = zeros(nz+1)
    for i in 1:nz-1
        flow[i+1] = imag(local_block[i,i+1])
    end
    for side in (-1,1)
        next = j+side
        next in 1:space.periods || continue
        i,r = side<0 ? (1,nz) : (nz,1)
        forward = getproperty(_modular_band_get(chosen,j,next),key)[i,r]
        reverse = getproperty(_modular_band_get(chosen,next,j),key)[r,i]
        flow[side<0 ? 1 : nz+1] = geometry.hop*imag((forward+conj(reverse))/2)
    end
    return (;local_block,density,flow)
end

# При S=I обе строки баланса доступны из уже найденных блоков.
# Считаем collision из ΣL+nG†. Для excluded сравниваем H L после
# эрмитизации и до неё, сохраняя независимые вклады на обоих швах.
function _modular_coordinate_balance(ops,chosen,j,current,L,flow)
    (;nz,H0,Σ,N) = ops
    G,raw = chosen.diag[j].b,chosen.diag[j].n
    collision,excluded = zeros(nz),zeros(nz)
    offset = (j-1)*nz
    for i in 1:nz
        a,b = 0.0im,0.0im
        for r in 1:nz
            a += Σ[i,r,j]*raw[r,i]
            b += N[i,r,j]*conj(G[i,r])
        end
        collision[i] = 2imag(a+b)
        projected = H0.dv[offset+i]*raw[i,i]
        physical = H0.dv[offset+i]*L[i,i]
        if i>1
            t = H0.ev[offset+i-1]
            projected += t*raw[i-1,i]
            physical += t*L[i-1,i]
        elseif j>1
            projected += H0.ev[offset]*chosen.upper[j-1].n[end,1]
        end
        if i<nz
            t = H0.ev[offset+i]
            projected += t*raw[i+1,i]
            physical += t*L[i+1,i]
        elseif j<length(chosen.diag)
            projected += H0.ev[offset+nz]*chosen.lower[j].n[1,end]
        end
        excluded[i] = 2imag(physical-projected)
    end
    excluded[1] -= 2flow[1]
    excluded[end] -= 2flow[end]
    return _modular_continuity(current,collision,excluded)
end
