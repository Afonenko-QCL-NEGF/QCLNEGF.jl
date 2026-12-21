# Пара дополнительных инжекций для переноса или проверки свежих
# скоростей. В обоих случаях ретардированная матрица остаётся прежней.
_annular_extra(a,w,k,j,::Nothing) = a

function _annular_extra(a,w,k,j,extra)
    n = length(w.centre)
    half = length(a.blocks)÷2
    rates = map(eachindex(a.rates)) do l
        x,y = a.rates[l]
        q = j+(l-half-1)*w.stride
        if !(1<=q<=n)
            # В этой строке даже исходные источники равны нулю.
            return (x,y,x,y)
        end
        if extra===:transfer
            e = w.centre[q]
            return (x,y,w.fb[e].*x,w.f[e].*y)
        end
        return (x,y,extra.n[:,:,q,k],extra.p[:,:,q,k])
    end
    return (;a...,rates)
end

# Как в узловой цепи, две внешние строки входят в шов, а диагонали
# и внутренние потоки считаются до проекции в раму Q.
function _annular_store!(out,chain,e,k,matrices,symmetric)
    (;frame,hop) = chain
    G = matrices.G
    mid = 2:size(G,1)-1
    B = view(G,mid,mid)
    out.green[:,:,e,k] = frame'*B*frame
    out.diagonal[:,e,k] = diag(B)
    # Торцы после исключения дают только диагональные поправки.
    # При точной симметрии центрального блока разность соседних
    # элементов равна нулю для каждого t, в том числе в запасе.
    if symmetric
        fill!(view(out.anti,:,e,k),0.)
    else
        out.anti[:,e,k] = diag(B,1)-diag(B,-1)
    end
    parts = Base.tail(values(matrices))
    length(parts)==length(out.kinetics) || throw(DimensionMismatch("кинетики кольца"))
    for (m,D) in zip(out.kinetics,parts)
        inside = view(D,mid,mid)
        Q = frame'*inside*frame
        m.green[:,:,e,k] = .5 .* (Q+Q')
        m.density[:,e,k] = real.(diag(inside))
        m.flow[1,e,k] = -hop*imag(D[1,2])
        m.flow[2:end-1,e,k] = imag.(diag(inside,1))
        m.flow[end,e,k] = hop*imag(D[end-1,end])
    end
    return nothing
end

# Все рабочие энергии и оба запаса. Отказавшие участки идут на
# расширение проекции, затем на прямую опору в пределах max_dimension.
# Не выдаём частично заполненную линию за вход для рассеяния.
function _annular_lower(ctx,X,κ;extra=nothing,max_dimension=256,
        orders=(8,12,16,24),extended=(24,32,48,64),observe=nothing)
    (;p,w,chain,workers) = ctx
    all(isreal,w.lower) && !isempty(w.centre) &&
        w.centre==(first(w.centre):last(w.centre)) &&
        1<=first(w.centre)<=last(w.centre)<=length(w.lower) ||
        throw(ArgumentError("неверное окно вещественной линии"))
    n,nk = length(w.lower),length(p.wk)
    nz,r = size(chain.frame)
    if !isnothing(extra) && extra!==:transfer
        extra isa NamedTuple && hasproperty(extra,:n) && hasproperty(extra,:p) &&
            size(extra.n)==size(extra.p)==size(X.n) ||
            throw(ArgumentError("нужна пара дополнительных инжекций"))
    end
    rule = _field_annular_rule(chain,κ,p.wk,0)
    nkin = isnothing(extra) ? 2 : 4
    out = _field_chain_output(nz,r,n,nk,nkin,false,false)
    pending = (;method=:pending,order=0,reason=:pending,fallback=:none,closure=Inf)
    report = fill(pending,n,nk)
    # k и e передаются по значению. Индексы отдельного участка
    # не должны захватывать переменные диагностики отказа между потоками.
    function evaluate(row,k,e,steps,limit)
        j = e-first(w.centre)+1
        cell = _annular_cell(ctx,X,k,j,κ,:k2;padded=true,rule)
        a = _annular_contacts(_annular_extra(cell,w,k,j,extra);
            orders=steps,max_dimension=limit)
        if a.accepted
            symmetric = !(1<=j<=length(w.centre)) ||
                all(A->issymmetric(view(A,:,:,j,k)),(X.r,X.n,X.p))
            _annular_store!(out,chain,e,k,a.matrices,symmetric)
        end
        report[row] = (;method=a.accepted ? a.method : :pending,a.order,a.reason,
            fallback=something(a.fallback,:none),closure=something(a.closure,Inf))
        return nothing
    end
    ids = collect(1:n*nk)
    for (steps,limit) in ((orders,min(max_dimension,256)),(extended,max_dimension))
        count = length(ids)
        slots = _matsubara_resolvent_workers(workers,count)
        N._production_worker_ranges!(slots,slots;nested=true) do slot,_,_
            for idx in slot:slots:count
                row = ids[idx]
                evaluate(row,cld(row,n),mod1(row,n),steps,limit)
            end
        end
        filter!(i->report[i].method===:pending,ids)
        isnothing(observe) || observe((;axis=:lower,orders=steps,count,remaining=length(ids)))
        isempty(ids) && return (;line=_field_chain_valid(out),report)
    end
    i = first(ids)
    failed_k,failed_j = cld(i,n),mod1(i,n)-first(w.centre)+1
    throw(ArgumentError("не проверены $(length(ids)) участков, первый k=$failed_k, j=$failed_j, $(report[i].reason)"))
end

function _annular_upper_mean(ctx,X,κ,order)
    (;chain,basis,w,p,workers) = ctx
    rule = _field_annular_rule(chain,κ,p.wk,order)
    sample(i) = _field_chain(rule.blocks[i],basis,w.upper,X.h,X.U,w.step,w.stride,workers)
    out = sample(1)
    _field_add_ring!(out,out,first(rule.weights))
    for i in 2:order
        _field_add_ring!(out,sample(i),rule.weights[i])
    end
    return _field_chain_valid(out)
end

# Сначала нормы на каждой энергии, затем сложение без компенсации.
# Поток энергии на верхней линии содержит ещё мнимую часть аргумента.
@views function _annular_upper_error(ctx,a,b)
    (;w,p,chain) = ctx
    green = profile = current = power = 0.
    for k in eachindex(p.wk), e in eachindex(w.upper)
        A = a.green[:,:,e,k]
        green = max(green,norm(A-b.green[:,:,e,k])/(1.e-10+1.e-8*norm(A)))
        e in w.centre || continue
        scale = p.spin_degeneracy*p.wk[k]*w.step/(2π)
        z = (w.upper[e]-w.voltage/2)*p.energy_scale_eV
        D = w.Fy[e].*(a.diagonal[:,e,k]-b.diagonal[:,e,k])
        Y = (2scale*p.current_scale*w.Fy[e]).*chain.links.*
            (a.anti[:,e,k]-b.anti[:,e,k])
        profile += 2scale*norm(imag.(D),1)/p.target_dimless
        current += norm(real.(Y),Inf)
        power += norm(real.(z.*Y),Inf)
    end
    passed = green<=1 && profile<=1.e-8 && current<=1.e-5 && power<=1.e-6
    return (;green,profile,current,power,passed)
end

function _annular_upper(ctx,X,κ;orders=(32,64,128),observe=nothing)
    (orders isa Tuple || orders isa AbstractVector) && length(orders)>=2 &&
        all(x->x isa Int && 1<=x<=128,orders) && issorted(orders) && allunique(orders) ||
        throw(ArgumentError("нужны возрастающие порядки верхней линии"))
    δ = imag(first(ctx.w.upper))
    δ>0 && all(z->imag(z)==δ,ctx.w.upper) ||
        throw(ArgumentError("сдвиг верхней линии должен быть положительным и постоянным"))
    Q = ctx.chain.frame
    q2 = 1+norm(Q'*Q-I)
    for k in axes(X.h,4),j in axes(X.h,3)
        A = view(X.h,:,:,j,k)
        q2*eigmax(Hermitian((A-A')/(2im)))<δ ||
            throw(ArgumentError("не подтверждена верхняя линия k=$k, j=$j"))
    end
    last_order = first(orders)
    prior = _annular_upper_mean(ctx,X,κ,last_order)
    report = NamedTuple[]
    for order in orders[2:end]
        line = _annular_upper_mean(ctx,X,κ,order)
        delta = _annular_upper_error(ctx,line,prior)
        row = (;previous=last_order,order,delta...)
        push!(report,row)
        isnothing(observe) || observe((;axis=:upper,row...))
        delta.passed && return (;line,report)
        prior,last_order = line,order
    end
    throw(ArgumentError("не сошлась верхняя линия, последняя проверка $(last(report))"))
end

function _annular_checks(ctx,used,fresh,data,κ;kwargs...)
    (;line) = _annular_lower(ctx,used,κ;extra=fresh,kwargs...)
    for (old,new) in ((data.G,line.green),(data.L,line.kinetics[1].green),
            (data.P,line.kinetics[2].green))
        test = view(new,:,:,ctx.w.centre,:)
        _matsubara_relative(old,test)<=1.e-8 ||
            error("при проверке свежих источников изменились измеренные матрицы")
    end
    test = (;line.green,kinetics=(line.kinetics[3],line.kinetics[4]))
    return _field_free_checks(ctx,used,fresh,data,test)
end

function _annular_step(ctx,X,electrostatics;fit=false,audit=!fit,max_dimension=256,
        upper_orders=(32,64,128),previous=nothing,observe=nothing,measure=nothing)
    fit && audit && throw(ArgumentError("проверка свободной инжекции требует шага без переноса"))
    g = electrostatics.grids
    g.wᵏ==ctx.p.wk==ctx.op.wk || throw(ArgumentError("разные площади на входе поля"))
    _field_check_input(ctx,X)
    κ = g.κ
    lo = _annular_lower(ctx,X,κ;extra=fit ? :transfer : nothing,max_dimension,observe)
    hi = _annular_upper(ctx,X,κ;orders=upper_orders,observe)
    check(c,x,y,u) = _annular_checks(c,x,y,u,κ;max_dimension,observe)
    step = _field_map_result(ctx,X,electrostatics,lo.line,hi.line;
        fit,audit,previous,measure,checks=check)
    return (;step...,annular=(;lower=lo.report,upper=hi.report,max_dimension),
        physical_validation=:pending)
end
