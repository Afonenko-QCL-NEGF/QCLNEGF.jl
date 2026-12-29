# Узлы равномерны на всей физической оси. Индекс фазы меняется быстрее
# энергетического индекса. Внешние полушаги сохраняют исходную ширину.
function _modular_continuous_axes(ne,nodes,weights,degree)
    degree isa Int && degree in (0,1,3,7,11) ||
        throw(ArgumentError("неизвестная степень интерполяции Γ"))
    iszero(degree) && return
    a = length(nodes)
    ne*big(a)>degree && all(i->abs(nodes[i]-((i-.5)/a-.5))<=4eps() &&
        abs(weights[i]-1/a)<=4eps()/a,eachindex(nodes)) ||
        throw(ArgumentError("для непрерывной Γ нужны равномерные середины и полный шаблон"))
end

# j-й полином Лагранжа на узлах -h:h+1 в базисе Бернштейна отрезка
# [0,1]. При умножении на (x-k) работаем с целыми коэффициентами
# однородного полинома по x и (1-x). Деление только в самом конце.
function _modular_bernstein_matrix(d)
    d in (1,3,7,11) || throw(ArgumentError("неверная степень положительной Γ"))
    h = d÷2
    W = zeros(d+1,d+1)
    for j in -h:h+1
        a = zeros(Int64,d+1)
        a[1] = den = 1
        for k in -h:h+1
            j==k && continue
            den *= j-k
            for b in d+1:-1:2
                a[b] = (1-k)*a[b-1]-k*a[b]
            end
            a[1] *= -k
        end
        for b in 0:d
            W[b+1,j+h+1] = a[b+1]/(den*binomial(d,b))
        end
    end
    return W
end

function _modular_bernstein_coeff!(C,y,W,mask=nothing)
    d = size(W,1)-1
    n,h = length(y),d÷2
    @inbounds for e in 1:n-1
        C[e,1],C[e,end] = y[e],y[e+1]
        linear = e<=h || e>=n-h
        if !linear
            for b in 2:d
                v = 0.
                for j in 1:d+1
                    v += W[b,j]*y[e-h+j-1]
                end
                C[e,b] = v
                linear |= v<0.
            end
        end
        isnothing(mask) || (mask[e] = linear)
        if linear
            for b in 2:d
                C[e,b] = ((d-b+1)/d)*y[e]+((b-1)/d)*y[e+1]
            end
        end
    end
    return C
end

# Производная на ветви, выбранной шириной y. Знаки dy не определяют
# ветвь. На полном шаблоне проверяем лишь внутренние коэффициенты, как
# в _modular_bernstein_coeff!. Крайние неполные шаблоны всегда линейны.
function _modular_bernstein_tangent!(C,y,dy,W)
    d = size(W,1)-1
    n,h = length(y),d÷2
    length(dy)==n && size(C)==(n-1,d+1) && size(W,2)==d+1 ||
        throw(DimensionMismatch("оси касательной Бернштейна"))
    active,radius = 0,Inf
    @inbounds for e in 1:n-1
        C[e,1],C[e,end] = dy[e],dy[e+1]
        linear = e<=h || e>=n-h
        if !linear
            positive,negative = Inf,0.
            for b in 2:d
                v,dv,scale,dscale = 0.,0.,0.,0.
                for j in 1:d+1
                    p = W[b,j]*y[e-h+j-1]
                    dp = W[b,j]*dy[e-h+j-1]
                    v += p
                    dv += dp
                    scale += abs(p)
                    dscale += abs(dp)
                end
                C[e,b] = dv
                # Запас на округление скалярных произведений. Вблизи
                # смены знака граница для данного коэффициента равна нулю.
                margin = abs(v)-(4d+8)*eps(scale)
                slope = iszero(dscale) ? 0. : abs(dv)+(4d+8)*eps(dscale)
                bound = margin>0 ? margin/slope : 0.
                positive = min(positive,v>0 ? bound : 0.)
                negative = max(negative,v<0 ? bound : 0.)
            end
            # Для перехода к линейной ветви достаточно одного уверенно
            # отрицательного коэффициента, для полной нужны все положительные.
            linear = negative>0
            active += linear
            radius = min(radius,linear ? negative : positive)
            radius>0 || return (;active,radius,ambiguous=e)
        end
        if linear
            for b in 2:d
                C[e,b] = ((d-b+1)/d)*dy[e]+((b-1)/d)*dy[e+1]
            end
        end
    end
    return (;active,radius,ambiguous=0)
end

# Ядро ∫B_b(t)/(r-t) dt. При r=0,1 вычитаем граничное
# значение до деления. Логарифмы смежных сторон сокращаются.
function _modular_bernstein_fft(q,x,degree)
    (;nz,ne,nk) = q.op
    na = length(x.nodes)
    n = ne*na
    ids = reshape(Base.OneTo(n*nz*nk),1,1,n,nz*nk)
    plan = _modular_sigma_plan(ids,ids,na*q.pad,q.workers,q.max_bytes)
    (;forward,backward) = _modular_sigma_kernel(plan)
    (;count,radius) = plan
    g = gauss_rule(24)
    u = (g.nodes .+ 1)./2
    K = zeros(ComplexF64,count,degree+1)
    work = zeros(ComplexF64,count)
    for b in 0:degree
        fill!(work,0.)
        poly = binomial(degree,b) .* u.^b .* (1 .- u).^(degree-b)
        for r in -radius:radius
            v = 0.
            endval = (r==0 && b==0) || (r==1 && b==degree)
            @inbounds @simd for j in eachindex(u)
                v += g.weights[j]*(poly[j]-endval)/(r-u[j])
            end
            work[mod1(r+1,count)] = v/(4π)
        end
        forward*work
        @views K[:,b+1] .= work./count
    end
    left(r) = iszero(r) ? -log(2.) : log1p(.5/r)
    right(r) = iszero(r) ? log(2.) : -log1p(-.5/r)
    rows = (1-plan.pad):(n+plan.pad)
    ends = [(left(i-1)/(2π),right(i-n)/(2π)) for i in rows]
    return (;K,forward,backward,plan,ends,bernstein=_modular_bernstein_matrix(degree))
end

# Две инжекции сравниваем по всей энергофазовой сетке, пока они
# неизменны. У разных колец даже при общей Σ своя цепь и своя мера.
function _modular_phase_sources(x)
    n,p = x.n,x.p
    representatives = Int[]
    origin = collect(axes(n,3))
    function same(k,j)
        @inbounds for a in axes(n,4), e in axes(n,2), i in axes(n,1)
            isequal(n[i,e,k,a],n[i,e,j,a]) && isequal(p[i,e,k,a],p[i,e,j,a]) || return false
        end
        return true
    end
    for k in axes(n,3)
        for j in representatives
            if same(k,j)
                origin[k] = j
                break
            end
        end
        origin[k]==k && push!(representatives,k)
    end
    return representatives,origin
end

function _modular_continuous_sigma(q,x,fft;reuse_pairs=false,tangent=nothing,usage=nothing)
    (;nz,ne,nk) = q.op
    (;K,forward,backward,ends,bernstein) = fft
    (;slots,count,pad,span) = fft.plan
    na = length(x.nodes)
    n = ne*na
    sigma = Array{ComplexF64}(undef,nz,span÷na,nk,na)
    reuse_pairs && !isnothing(tangent) &&
        throw(ArgumentError("равенство инжекций не гарантирует равенства их вариаций"))
    rings,origin = reuse_pairs ? _modular_phase_sources(x) : (1:nk,1:nk)
    jobs = nz*length(rings)
    N._production_worker_ranges!(jobs,min(slots,jobs);nested=true) do _,lo,hi
        y = Vector{Float64}(undef,n)
        base = isnothing(tangent) ? nothing : similar(y)
        C = Matrix{Float64}(undef,n-1,size(bernstein,1))
        v = Vector{ComplexF64}(undef,count)
        out = similar(v)
        for job in lo:hi
            # Индекс кольца принадлежит только этой задаче. Не допускать
            # захвата общей переменной из обработки ошибок после обхода.
            local i,k = mod1(job,nz),rings[cld(job,nz)]
            @inbounds for a in 1:na, e in 1:ne
                y[(e-1)*na+a] = x.n[i,e,k,a]+x.p[i,e,k,a]
            end
            if isnothing(tangent)
                _modular_bernstein_coeff!(C,y,bernstein)
            else
                @inbounds for a in 1:na, e in 1:ne
                    base[(e-1)*na+a] = tangent.base.n[i,e,k,a]+tangent.base.p[i,e,k,a]
                end
                info = _modular_bernstein_tangent!(C,base,y,bernstein)
                tangent.stats[job] = info
                iszero(info.ambiguous) || continue
            end
            fill!(out,0.)
            for b in axes(C,2)
                @inbounds for j in 1:n-1
                    v[j] = C[j,b]
                end
                fill!(view(v,n:count),0.)
                forward*v
                @inbounds @simd for j in eachindex(v)
                    out[j] += K[j,b]*v[j]
                end
            end
            backward*out
            @inbounds for a in 1:na, e in 1:span÷na
                row = (e-1)*na+a
                j = row-pad
                l,r = ends[row]
                w = 1<=j<=n ? y[j] : 0.
                rho = real(out[j>0 ? j : count+j])+l*y[1]+r*y[end]
                sigma[i,e,k,a] = complex(rho,-.5w)
            end
        end
    end
    # Сообщаем первое неоднозначное решение в порядке осей, независимо
    # от числа потоков. Соответствующая полоса sigma не заполнялась.
    if !isnothing(tangent)
        idx = findfirst(r->!iszero(r.ambiguous),tangent.stats)
        if !isnothing(idx)
            bad_z,bad_ring,bad_edge = mod1(idx,nz),cld(idx,nz),tangent.stats[idx].ambiguous
            throw(ArgumentError("неоднозначная ветвь Бернштейна при z=$bad_z, k=$bad_ring, интервале $bad_edge"))
        end
    end
    if length(rings)<nk
        for a in 1:na, k in 1:nk
            j = origin[k]
            j==k || copyto!(view(sigma,:,:,k,a),view(sigma,:,:,j,a))
        end
        isnothing(usage) || (usage.reused_pairs[] += nk-length(rings))
    end
    all(isfinite,sigma) || throw(ArgumentError("неконечная непрерывная дисперсия фаз"))
    return sigma
end

# Радиус задаёт открытый симметричный интервал параметра t для Γ(x+t v).
# Это запас до переключения ветви, без проверки положительности n и p.
# На кусочно-постоянной мере вся операция линейна, включая внешнюю полосу.
function _modular_phase_sigma_tangent(q,x,v,fft)
    degree = get(x,:degree,0)
    sigma = _modular_phase_sigma(q,x,fft)
    direction = (;v.n,v.p,x.nodes)
    if iszero(degree)
        delta = _modular_phase_sigma(q,direction,fft)
        limiter = (;degree,intervals=0,edges=0,active=0,radius=Inf)
    else
        (;nz,ne,nk) = q.op
        stats = fill((;active=0,radius=Inf,ambiguous=0),nz*nk)
        delta = _modular_continuous_sigma(q,direction,fft;tangent=(;base=x,stats))
        intervals = nz*nk*(ne*length(x.nodes)-1)
        edges = nz*nk*(degree-1)
        limiter = (;degree,intervals,edges,active=sum(r->r.active,stats),radius=minimum(r->r.radius,stats))
    end
    return (;sigma,delta,limiter)
end
