# Отдельный оператор наблюдения. Мера хранения, коэффициенты Γ7,
# дополнение по полю и внешние полушаги те же, что в фазовом шаге.
# На ближних интервалах считаем разделённую разность без деления
# на r−t, включая точное совпадение с узлом внутреннего Гаусса.
function _fixed_cauchy(b,r,t)
    p,v = 1.,0.
    for j in 1:7
        if j<=b
            v,p = v*t-p,p*r
        else
            v,p = v*(1-t)+p,p*(1-r)
        end
    end
    return binomial(7,b)*v
end

_fixed_basis(b,t) = binomial(7,b)*t^b*(1-t)^(7-b)

function _fixed_fft(q,x,δ)
    abs(δ)<.5 || throw(ArgumentError("узел вне фазы"))
    iszero(δ) && return _modular_phase_fft(q,x)
    (;nz,ne,nk) = q.op
    na = length(x.nodes)
    n = ne*na
    ids = reshape(Base.OneTo(n*nz*nk),1,1,n,nz*nk)
    plan = _modular_sigma_plan(ids,ids,na*q.pad,q.workers,q.max_bytes)
    (;forward,backward) = _modular_sigma_kernel(plan)
    (;count,radius) = plan
    g = gauss_rule(24)
    u = (g.nodes .+ 1)./2
    K = zeros(ComplexF64,count,8)
    work = zeros(ComplexF64,count)
    for b in 0:7
        fill!(work,0.)
        poly = _fixed_basis.(b,u)
        for lag in -radius:radius
            r = lag+δ
            value = 0.
            if lag==0 || lag==1
                for j in eachindex(u)
                    value += g.weights[j]*_fixed_cauchy(b,r,u[j])
                end
                # PV логарифм соседнего сегмента тоже нужен при малом δ.
                factor = lag==0 ? log(abs(δ))-log1p(-δ) : log1p(δ)-log(abs(δ))
                value += 2*_fixed_basis(b,r)*factor
            else
                @inbounds @simd for j in eachindex(u)
                    value += g.weights[j]*poly[j]/(r-u[j])
                end
            end
            work[mod1(lag+1,count)] = value/(4π)
        end
        forward*work
        @views K[:,b+1] .= work./count
    end
    rows = (1-plan.pad):(n+plan.pad)
    ends = [(log(abs((i-1+δ+.5)/(i-1+δ)))/(2π),
        log(abs((i-n+δ)/(i-n+δ-.5)))/(2π)) for i in rows]
    return (;K,forward,backward,plan,ends,bernstein=_modular_bernstein_matrix(7))
end

# Те же коэффициенты Γ при любой доле. Если независимые ограничители
# n и p расходятся с Γ, интерполируем только доли. Два крайних режима
# дают отдельный контроль представления, не меняя ни один исходный узел.
function _fixed_pair(q,x,δ,fft,sigma;filling=nothing)
    iszero(δ) && return (;x,sigma,limited=0,gap=0.)
    isnothing(filling) || 0<=filling<=1 || throw(ArgumentError("доля вне [0,1]"))
    (;nz,ne,nk) = q.op
    na = length(x.nodes)
    m = ne*na
    y = (;x...,nodes=x.nodes .+ δ/na,n=similar(x.n),p=similar(x.p))
    left = δ<0
    t = left ? 1+δ : δ
    coeff = [_fixed_basis(b,t) for b in 0:7]
    n,p,g = ntuple(_->zeros(m),3)
    A,B,C = ntuple(_->zeros(m-1,8),3)
    limited = 0
    gap = 0.
    share(v,w) = iszero(w) ? .5 : v/w
    for k in 1:nk, i in 1:nz
        for a in 1:na, e in 1:ne
            j = (e-1)*na+a
            n[j],p[j] = x.n[i,e,k,a],x.p[i,e,k,a]
        end
        g .= n .+ p
        for (mat,vals) in ((A,n),(B,p),(C,g))
            _modular_bernstein_coeff!(mat,vals,fft.bernstein)
        end
        for j in 1:m
            u = j-left
            if 1<=u<m
                mismatch = false
                for b in 1:8
                    v = A[u,b]+B[u,b]
                    mismatch |= abs(v-C[u,b])>256eps()*max(v,C[u,b])
                end
                limited += mismatch
                l = h = width = 0.
                for b in 1:8
                    if mismatch
                        s = (b-1)/7
                        if !isnothing(filling) && 1<b<8
                            f,r = filling,1-filling
                        else
                            f = (1-s)*share(n[u],g[u])+s*share(n[u+1],g[u+1])
                            r = (1-s)*share(p[u],g[u])+s*share(p[u+1],g[u+1])
                        end
                    else
                        v = A[u,b]+B[u,b]
                        f,r = share(A[u,b],v),share(B[u,b],v)
                    end
                    w = coeff[b]*C[u,b]
                    width += w
                    l += w*f
                    h += w*r
                end
            else
                l,h,width = n[j],p[j],g[j]
            end
            min(l,h)>=0 && isfinite(l+h) && isfinite(width) ||
                throw(ArgumentError("неверная межузловая пара"))
            gap = max(gap,abs((l+h)-width)/max(width,floatmin(Float64)))
            a,e = mod1(j,na),cld(j,na)
            y.n[i,e,k,a],y.p[i,e,k,a] = l,h
            z = sigma[i,e+q.pad,k,a]
            sigma[i,e+q.pad,k,a] = complex(real(z),-.5width)
        end
    end
    gap<=32eps() || error("не воспроизведена ширина Γ")
    return (;x=y,sigma,limited,gap)
end

function _fixed_sources(q,x,δ;filling=nothing)
    get(x,:degree,0)==7 && !iszero(q.line.shift) ||
        throw(ArgumentError("нужны поле и Γ7"))
    fft = _fixed_fft(q,x,δ)
    sigma = _modular_continuous_sigma(q,x,fft)
    return _fixed_pair(q,x,δ,fft,sigma;filling)
end
