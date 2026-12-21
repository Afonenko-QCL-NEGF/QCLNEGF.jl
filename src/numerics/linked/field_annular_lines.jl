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
function _annular_store!(out,chain,e,k,matrices)
    (;frame,hop) = chain
    G = matrices.G
    mid = 2:size(G,1)-1
    B = view(G,mid,mid)
    out.green[:,:,e,k] = frame'*B*frame
    out.diagonal[:,e,k] = diag(B)
    out.anti[:,e,k] = diag(B,1)-diag(B,-1)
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
    function evaluate(row,steps,limit)
        k,e = cld(row,n),mod1(row,n)
        j = e-first(w.centre)+1
        cell = _annular_cell(ctx,X,k,j,κ,:k2;padded=true,rule)
        a = _annular_contacts(_annular_extra(cell,w,k,j,extra);
            orders=steps,max_dimension=limit)
        a.accepted && _annular_store!(out,chain,e,k,a.matrices)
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
                evaluate(ids[idx],steps,limit)
            end
        end
        filter!(i->report[i].method===:pending,ids)
        isnothing(observe) || observe((;axis=:lower,orders=steps,count,remaining=length(ids)))
        isempty(ids) && return (;line=_field_chain_valid(out),report)
    end
    i = first(ids)
    k,j = cld(i,n),mod1(i,n)-first(w.centre)+1
    throw(ArgumentError("не проверены $(length(ids)) участков, первый k=$k, j=$j, $(report[i].reason)"))
end
