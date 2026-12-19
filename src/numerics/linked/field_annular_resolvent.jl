# Независимый эталон на одном кольце с постоянными матрицами источников.
# Среднее берётся по площади, t = κ², G(t) = (M - t Diagonal(d))⁻¹.
# Нельзя использовать неподтверждённое разложение почти дефектной матрицы.
function _annular_factors(λ,lo,hi)
    isfinite(lo) && isfinite(hi) && 0<=lo<hi && !isempty(λ) && all(isfinite,λ) ||
        throw(ArgumentError("неверный интервал или полюсы кольца"))
    h = hi-lo
    outside(z) = real(z)<lo || real(z)>hi
    all(z->imag(z)>0 || (outside(z) && imag(z)>=-128eps(Float64)*max(1.,abs(z))),λ) ||
        throw(ArgumentError("внутренний полюс без затухания или нарушение причинности"))
    # Для верхней полуплоскости сохраняем непрерывную разность аргументов.
    mean(z) = h<abs(z-lo)/2 ? -log1p(-h/(z-lo))/h :
        (log(z-lo)-log(z-hi))/h
    g = mean.(λ)
    function pair(i,j)
        a,b = λ[i],conj(λ[j])
        δ = b-a
        if outside(a) && abs(δ)<min(abs(a-lo),abs(a-hi))/4
            # Совпадающие или близкие внешние полюсы. Прямая разность теряет цифры.
            den = (a-hi)*(b-lo)
            iszero(δ) && return inv(den)
            return log1p((h*δ)/den)/(h*δ)
        end
        return (g[i]-conj(g[j]))/δ
    end
    K = [pair(i,j) for i in eachindex(λ), j in eachindex(λ)]
    all(isfinite,g) && all(isfinite,K) && all(>(0),real.(diag(K))) ||
        throw(ArgumentError("неопределённая парная резольвента"))
    return g,K
end

function _annular_resolvent(M,d,E,rates,rows,lo,hi)
    n,m = size(E)
    n==length(d) && size(M)==(n,n) && !isempty(rows) &&
        all(i->1<=i<=n,rows) && allunique(rows) && m>0 &&
        !isempty(rates) && all(A->size(A)==(m,m),rates) ||
        throw(DimensionMismatch("несогласованные матрицы кольца"))
    all(isfinite,M) && all(isfinite,E) && all(x->isfinite(x) && x>0,d) &&
        all(A->all(isfinite,A),rates) || throw(ArgumentError("неверные коэффициенты кольца"))
    # G = D^(-1/2) V (Λ-tI)^(-1) W D^(-1/2).
    s = inv.(sqrt.(d))
    C = ComplexF64.(s .* M .* transpose(s))
    λ,V = eigen(C)
    back = opnorm(C*V-V.*transpose(λ),Inf)/max(1.,opnorm(C,Inf)*opnorm(V,Inf))
    W = inv(V)
    conditioning = opnorm(V,Inf)*opnorm(W,Inf)
    back<=1.e-11 && conditioning*eps(Float64)<1.e-7 ||
        throw(ArgumentError("неустойчивое разложение матрицы кольца"))
    g,K = _annular_factors(λ,lo,hi)
    Y = s[rows] .* V[rows,:]
    G = (Y .* transpose(g)) * (W[:,rows] .* transpose(s[rows]))
    # Одно и то же усреднение на обеих кинетиках, без восстановления
    # второй матрицы из первой и без масштабирования следа.
    Z = W * (s .* E)
    kinetics = map(rates) do A
        Y * (K .* ((Z*A)*Z')) * Y'
    end
    return (;G,kinetics,back,conditioning,poles=λ)
end
