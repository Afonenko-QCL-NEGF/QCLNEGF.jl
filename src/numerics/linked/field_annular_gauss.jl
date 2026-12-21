# Положительная формула Гаусса для площади кольца с заданными полюсами.
# W. Gautschi, Gauss-type Quadrature Rules for Rational Functions, §1.
# https://arxiv.org/pdf/math/9307223
# На u ∈ [0,1] строим правило для du / |D(u)|² и возвращаем множитель
# |D|² на узлах. Сложная квадратура ниже применяется только к скалярам.
function _annular_cuts(poles,lo,hi)
    cuts = Float64[lo,hi]
    h = hi-lo
    for z in poles
        a = clamp(real(z),lo,hi)
        width = abs(z-a)
        width>=128eps(Float64)*h || throw(ArgumentError("неразрешимый полюс"))
        push!(cuts,a)
        while width<h
            a-lo>width && push!(cuts,a-width)
            hi-a>width && push!(cuts,a+width)
            width *= 3
        end
    end
    return sort!(unique!(cuts))
end

function _annular_support(poles,probe)
    cuts = _annular_cuts(poles,0.,1.)
    u,w = Float64[],Float64[]
    for i in 2:length(cuts)
        l = cuts[i-1]
        h = (cuts[i]-l)/2
        for (x,v) in zip(probe.nodes,probe.weights)
            push!(u,l+h*(1+x))
            push!(w,h*v)
        end
    end
    return u,w
end

# Запасная составная формула. Для узкой линии далеко от t=0 даже
# округление lo+h*x заметно сдвигает узел в единицах ширины. Интегрируем
# полиномы Лежандра на тех узлах, на которых действительно обратим БДД.
function _annular_panel_rule(p,lo,hi,n)
    0<=lo<hi && isfinite(hi) && 0<length(p)<64 && n in (12,16,32) &&
        all(z->isfinite(z) && lo<=real(z)<=hi && imag(z)>0,p) ||
        throw(ArgumentError("неверная область составной квадратуры"))
    cuts = _annular_cuts(p,lo,hi)
    x = gauss_rule(n).nodes
    P = ones(n,n)
    rhs = zeros(n)
    rhs[1] = 1
    nodes,weights = Float64[],Float64[]
    for i in 2:length(cuts)
        a,b = cuts[i-1],cuts[i]
        h = (b-a)/2
        t = @. a+h*(x+1)
        a<first(t) && last(t)<b && all(>(0),diff(t)) ||
            throw(ArgumentError("недостаточно представимых узлов"))
        for j in eachindex(t)
            y = (t[j]-a)/h-1
            P[2,j] = y
            for k in 2:n-1
                P[k+1,j] = ((2k-1)*y*P[k,j]-(k-1)*P[k-1,j])/k
            end
        end
        w = P\rhs
        all(isfinite,w) && all(>(0),w) && norm(P*w-rhs,Inf)<=128eps(Float64) ||
            throw(ArgumentError("не подтверждены положительные веса участка"))
        append!(nodes,t)
        append!(weights,((b-a)/(hi-lo)).*w)
    end
    g,K = _annular_factors(p,lo,hi)
    V = inv.(p .- transpose(nodes))
    kernels = (V.*transpose(weights))*V'
    # Каждая пара имеет собственный масштаб. Широкая линия не должна
    # теряться в норме ядра с одной очень узкой линией.
    h = hi-lo
    check = max(abs(sum(weights)-1),
        maximum(abs.(V*weights-g)./max.(1/h,abs.(g))),
        maximum(abs.(kernels-K)./max.(1/h^2,abs.(K))))
    check<=1.e-9 || throw(ArgumentError("не подтверждены моменты участков, ошибка $check"))
    return (;nodes,weights,check)
end

function _annular_gauss(p,lo,hi,n;probe=gauss_rule(32))
    n isa Int && 2<=n<=64 && length(p)<n && 0<=lo<hi && isfinite(hi) &&
        all(z->isfinite(z) && imag(z)>0,p) ||
        throw(ArgumentError("неверный интервал, число узлов или полюсы"))
    h = hi-lo
    if isempty(p)
        rule = gauss_rule(n)
        nodes = @. lo + .5h*(1+rule.nodes)
        return (;nodes,weights=rule.weights/2,check=abs(sum(rule.weights)/2-1),degree=2n-1)
    end
    λ = ComplexF64.((p .- lo)./h)
    u,w = _annular_support(λ,probe)
    denom(y) = prod(z->abs2(y-z),λ)
    w ./= denom.(u)
    mass = sum(w)
    isfinite(mass) && mass>0 || throw(ArgumentError("потеря массы модифицированной меры"))
    w ./= mass
    a,b = zeros(n),zeros(n-1)
    prev = zeros(length(w))
    cur = ones(length(w))
    tmp = similar(cur)
    for i in 1:n
        a[i] = sum(w[j]*u[j]*abs2(cur[j]) for j in eachindex(cur))
        i==n && break
        c = i==1 ? 0. : b[i-1]
        @. tmp = (u-a[i])*cur-c*prev
        b[i] = sqrt(sum(w[j]*abs2(tmp[j]) for j in eachindex(cur)))
        isfinite(b[i]) && b[i]>0 || throw(ArgumentError("срыв рекурсии Стилтьеса"))
        tmp ./= b[i]
        prev,cur,tmp = cur,tmp,prev
    end
    x = eigvals(SymTridiagonal(a,b))
    # Числа Кристоффеля по всем полиномам, без малой компоненты
    # нормированного собственного вектора.
    function weight(y)
        previous,val,norm2 = 0.,1.,1.
        for j in eachindex(b)
            c = j==1 ? 0. : b[j-1]
            previous,val = val,((y-a[j])*val-c*previous)/b[j]
            norm2 += abs2(val)
        end
        return mass*denom(y)/norm2
    end
    weights = weight.(x)
    nodes = @. lo+h*x
    all(isfinite,weights) && all(>(0),weights) &&
        lo<first(nodes) && last(nodes)<hi && all(>(0),diff(nodes)) ||
        throw(ArgumentError("недопустимые узлы и веса"))
    degree = 2(n-length(λ))-1
    moments = maximum(abs(sum(weights[i]*x[i]^j for i in eachindex(x))-1/(j+1))
        for j in 0:degree)
    g,K = _annular_factors(λ,0.,1.)
    V = inv.(λ .- transpose(x))
    kernels = maximum(abs,(V.*transpose(weights))*V'-K)/max(1.,maximum(abs,K))
    check = max(moments,kernels,maximum(abs,V*weights-g)/max(1.,maximum(abs,g)))
    check<=1.e-9 || throw(ArgumentError("не подтверждены моменты кольца, ошибка $check"))
    return (;nodes,weights,check,degree)
end
