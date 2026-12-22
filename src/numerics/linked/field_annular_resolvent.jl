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

# Удалённая мода может иметь малую проекцию на все ненулевые источники.
# В таком случае даже хорошая обратная матрица V не гарантирует точность
# потерь. Уточняем обе стороны изолированной пары обратной итерацией.
# Пробные сдвиги влияют только на решение систем для векторов.
function _annular_inverse_pair(C,H,Γ,λ,i,v,w,floor)
    scale = max(1.,opnorm(C,Inf))
    δ = 8eps(Float64)*scale
    all(j->j==i || abs(λ[i]-λ[j])>1.e4δ,eachindex(λ)) ||
        throw(ArgumentError("не отделён соседний полюс кольца"))
    function solve(shift)
        F = lu(C-(λ[i]+shift)*I)
        x = F\v
        y = F'\conj.(w)
        x ./= dot(v,x)/sum(abs2,v)
        y ./= conj(dot(y,x))
        max(norm(x-v)/norm(v),norm(conj(y)-w)/norm(w))<=1.e-8 &&
            max(norm(C*x-λ[i]*x)/norm(x),norm(C'*y-conj(λ[i])*y)/norm(y))<=1.e-11*scale ||
            throw(ArgumentError("не подтверждены собственные векторы кольца"))
        a,b = H'*y,H'*x
        left = real(dot(a,Γ,a))/(2sum(abs2,y))
        right = real(dot(b,Γ,b))/(2sum(abs2,x))
        min(left,right)>floor ||
            throw(ArgumentError("не подтверждено затухание уточнённой пары"))
        return (;x,y,a,left,right)
    end
    u,b = solve(δ),solve(-δ)
    lo,hi = extrema((u.left,u.right,b.left,b.right))
    (hi-lo)/hi<=sqrt(eps(Float64)) ||
        throw(ArgumentError("не согласованы ширины по левому и правому векторам"))
    return u,(hi-lo)/hi
end

# В диагонали K стоит деление на Im λ. При узкой линии относительная
# ошибка ширины может быть большой даже с малой невязкой CV−VΛ.
# Для C = D^(-1/2) M D^(-1/2) вычисляем потери в исходных источниках
# независимо на левом и правом собственных векторах.
function _annular_rate_poles!(C,H,rates,λ,V,W,Z,lo,hi,conditioning)
    Γ = sum(rates)
    loss = (H*Γ)*H'
    scale = max(1.,norm(C))
    defect = norm(-im*(C-C')-loss)
    defect<=1.e-11*scale ||
        throw(ArgumentError("ширина оператора не совпадает с суммой источников"))
    poles = copy(λ)
    gap = change = 0.
    count = refined = 0
    floor = norm(loss)*(conditioning*eps(Float64))^2
    for i in eachindex(λ)
        lo<=real(λ[i])<=hi || continue
        v = view(V,:,i)
        w = view(W,i,:)
        # Z = WH. Для левой строки нужен столбец Z[i,:]†.
        a = conj.(view(Z,i,:))
        b = H'*v
        left = real(dot(a,Γ,a))/(2sum(abs2,w))
        right = real(dot(b,Γ,b))/(2sum(abs2,v))
        min(left,right)>floor ||
            throw(ArgumentError("не подтверждено затухание внутреннего полюса"))
        relative = abs(left-right)/max(left,right)
        if relative>sqrt(eps(Float64))
            u,relative = _annular_inverse_pair(C,H,Γ,λ,i,v,w,floor)
            # Те же векторы должны войти и в вычеты G, и в обе кинетики.
            v .= u.x
            w .= conj.(u.y)
            Z[i,:] .= conj.(u.a)
            left,right = u.left,u.right
            refined += 1
        end
        residual = norm(C*v-λ[i]*v)/norm(v)
        abs(right-imag(λ[i]))<=residual+.5defect+128eps(Float64)*scale ||
            throw(ArgumentError("ширина противоречит невязке собственной пары"))
        gap = max(gap,relative)
        change = max(change,abs(left-imag(λ[i])))
        poles[i] = complex(real(λ[i]),left)
        count += 1
    end
    if refined>0
        opnorm(W*V-I,Inf)<=1.e-8 ||
            throw(ArgumentError("нарушена биортогональность после уточнения ширины"))
    end
    return poles,(;method=:rates,count,refined,gap,change,identity=defect/scale)
end

function _annular_decomposition(M,d,E,rates,rows,lo,hi; width=:rates,loss_rates=rates)
    width in (:rates,:eigen) || throw(ArgumentError("неизвестный способ расчёта ширины"))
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
    H = s .* E
    Z = W * H
    poles,loss = width===:rates ?
        _annular_rate_poles!(C,H,loss_rates,λ,V,W,Z,lo,hi,conditioning) :
        (λ,(;method=:eigen))
    if width===:rates && loss.refined>0
        back = opnorm(C*V-V.*transpose(λ),Inf)/max(1.,opnorm(C,Inf)*opnorm(V,Inf))
        conditioning = opnorm(V,Inf)*opnorm(W,Inf)
        back<=1.e-11 && conditioning*eps(Float64)<1.e-7 ||
            throw(ArgumentError("неустойчивое уточнение матрицы кольца"))
    end
    Y = s[rows] .* V[rows,:]
    T = W[:,rows] .* transpose(s[rows])
    return (;poles,loss,back,conditioning,Y,T,Z)
end

function _annular_resolvent(M,d,E,rates,rows,lo,hi; width=:rates,loss_rates=rates)
    (;poles,loss,back,conditioning,Y,T,Z) =
        _annular_decomposition(M,d,E,rates,rows,lo,hi;width,loss_rates)
    g,K = _annular_factors(poles,lo,hi)
    G = (Y .* transpose(g)) * T
    # Одно и то же усреднение на обеих кинетиках, без восстановления
    # второй матрицы из первой и без масштабирования следа.
    kinetics = map(rates) do A
        Y * (K .* ((Z*A)*Z')) * Y'
    end
    return (;G,kinetics,back,conditioning,poles,loss)
end
