# Положительная формула Гаусса для площади кольца с заданными полюсами.
# W. Gautschi, Gauss-type Quadrature Rules for Rational Functions, §1.
# https://arxiv.org/pdf/math/9307223
# На u ∈ [0,1] строим правило для du / |D(u)|² и возвращаем множитель
# |D|² на узлах. Сложная квадратура ниже применяется только к скалярам.
function _annular_support(poles,probe)
    cuts = Float64[0,1]
    for z in poles
        a = clamp(real(z),0.,1.)
        width = abs(z-a)
        width>=128eps(Float64) || throw(ArgumentError("неразрешимый полюс"))
        push!(cuts,a)
        while width<1
            a>width && push!(cuts,a-width)
            1-a>width && push!(cuts,a+width)
            width *= 3
        end
    end
    sort!(unique!(cuts))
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
