export linked_modular_line, linked_modular_green

# Только целые индексы. При отрицательном падении энергии перебор
# начинается справа, так что рост номера периода всегда добавляет V.
function _modular_class(M,shift,r)
    d = iszero(shift) ? M : abs(shift)
    count = 1+fld(M-r,d)
    centres = -fld(count,2):cld(count,2)-1
    first_row = shift<0 ? r+(count-1)*d : r
    return (;centres,origin=first_row-first(centres)*shift)
end

"""
    linked_modular_line(chain,en,step,shift; modes=0,periods=chain.periods,phases=17,
        tails=nothing,nested=5,backend=:band,margin=0,workers=1,max_bytes=1<<30)

Собрать общие физические торцы для связанных энергий. На внешней кайме
по `margin` центров с каждой стороны тоже измеряются функции Грина.
Нечётное `periods` задаёт длину цепи при нуле. На ненулевом поле
цепь каждого класса длиннее на число остальных центров в нём.
`backend=:direct` и `:band` используют одинаковые хвосты, число фаз
и знаки связей. Лимит относится к сборке и одному вызову
[`linked_modular_green`](@ref), без переданных входов и состояния среды.
"""
function linked_modular_line(chain,en,step,shift;kwargs...)
    layout,options = _modular_line_layout(chain,en,step,shift;kwargs...)
    build = layout.backend===:band ? linked_modular_band_space : linked_modular_space
    spaces = [build(chain;option...) for option in options]
    return (;layout...,spaces)
end

function _modular_line_layout(chain,en,step,shift; modes::Int=0,periods::Int=chain.periods,
        phases::Int=17,tails=nothing,nested::Int=5,backend::Symbol=:band,
        margin::Int=0,workers::Int=1,max_bytes::Int=1<<30)
    N = length(en)
    N>=2 && en isa AbstractVector{<:Real} && step isa Real && step>0 &&
        isfinite(step) && all(isfinite,en) && all(>(0),diff(en)) &&
        shift isa Int && -N<shift<N && periods>=3 && isodd(periods) &&
        margin>=0 && backend in (:direct,:band) && max_bytes>0 && workers>0 ||
        throw(ArgumentError("неверная энергетическая сетка или длина цепи"))
    maximum(abs,diff(en).-step)<=128eps(Float64)*max(maximum(abs,en),step) ||
        throw(ArgumentError("поле требует постоянного шага"))
    nt = isnothing(tails) ? (iszero(modes) ? 0 : 1) : tails
    nt isa Int && 0<=nt<=periods÷2 ||
        throw(ArgumentError("внешних периодов недостаточно для хвостов Ванье"))
    M = Base.checked_add(N,Base.checked_mul(2,margin))
    d = iszero(shift) ? M : abs(shift)
    h = periods÷2
    counts = unique([fld(M,d),cld(M,d)])
    nz,nk = size(chain.diagonal)
    slots = _matsubara_resolvent_workers(workers,Base.checked_mul(d,nk))
    options(c) = (;modes,periods=Base.checked_add(c,2h),phases,tails=nt,nested,max_bytes)
    planner = backend===:band ? linked_modular_band_plan : linked_modular_space_plan
    plans = [planner(chain;options(c)...) for c in counts]
    buffers = 3big(nz)^2*(2h+last(counts))*sizeof(ComplexF64)
    outputs = 16big(nz)^2*M*nk*3 + 8big(M)*nk*(4nz+7) + 32big(M)
    required_bytes = outputs + sum(b.required_bytes for b in plans) +
        slots*(buffers + maximum(b.required_bytes for b in plans))
    required_bytes<=max_bytes ||
        throw(ArgumentError("срезы цепи требуют $required_bytes байт при бюджете $max_bytes"))
    z = [1<=i<=N ? Float64(en[i]) : Float64(first(en)+(i-1)*step) for i in 1-margin:N+margin]
    all(isfinite,z) && isfinite(step*shift) ||
        throw(ArgumentError("переполнение энергии в цепи"))
    return (;N,M,nz,nk,d,h,slots,z,step=Float64(step),shift,voltage=Float64(step*shift),
        margin,counts,backend,required_bytes=Int(required_bytes),max_bytes),options.(counts)
end

@views function _modular_class_sources(line,space,origin,k,sigma,n,p,pad)
    (;nz,N,shift,margin) = line
    shape = (nz,nz,space.periods)
    S = zeros(ComplexF64,shape)
    B,C = zeros(ComplexF64,shape),zeros(ComplexF64,shape)
    for (j,m) in enumerate(space.offsets)
        a = origin + m*shift - margin
        if 1<=a+pad<=N+2pad
            S[:,:,j] .= sigma[:,:,a+pad,k]
        end
        if 1<=a<=N
            B[:,:,j] .= n[:,:,a,k]
            C[:,:,j] .= p[:,:,a,k]
        end
    end
    return S,B,C
end

@views function _modular_solve_class!(dest,line,U,sigma,n,p,pad,balance,r,k)
    (;M,shift,voltage,counts,spaces,z) = line
    (;origin,centres) = _modular_class(M,shift,r)
    space = spaces[length(centres)-first(counts)+1]
    S,B,C = _modular_class_sources(line,space,origin,k,sigma,n,p,pad)
    solve = line.backend===:band ? linked_modular_band_resolvent : linked_modular_resolvent
    results = solve(space,k,z[origin],U,voltage,S,B,C;centres,balance)
    for (m,v) in zip(centres,results)
        e = origin + m*shift
        v.offset==m && abs(v.energy-z[e])<=256eps(Float64)*max(1.,abs(z[e]),abs(z[origin])) ||
            error("сдвиг класса изменил физическую энергию")
        dest.G[:,:,e,k] .= v.G
        dest.L[:,:,e,k] .= v.L
        dest.P[:,:,e,k] .= v.P
        dest.face_current[:,e,k] .= v.current
        dest.residual[e,k] = v.residual
        if balance
            dest.collision[:,e,k] .= v.balance.collision
            dest.excluded[:,e,k] .= v.balance.excluded
            dest.continuity[:,e,k] .= v.balance.residual
        end
    end
end

"""
    linked_modular_green(line,U,sigma,n,p; balance=false)

Вычислить обе независимые кинетики и запаздывающую функцию в физических
координатах. Инжекции имеют оси (z,z,N,k). При длине `sigma` равной N
внешняя самоэнергия строго нулевая. Разрешено дополнить её с обеих сторон
на одинаковое число ячеек дисперсией без инжекции. Дополнение должно быть
эрмитово. Поле в H и смещение источников берутся из одного целого сдвига.
Выход имеет M=N+2margin энергий. В `face_current` нет внешних множителей.
"""
function linked_modular_green(line,U,sigma,n,p;balance::Bool=false)
    (;nz,nk,N,M,slots,d) = line
    expected = (nz,nz,N,nk)
    size(n)==size(p)==expected && ndims(sigma)==4 &&
        eltype(n)==eltype(p)==eltype(sigma)==ComplexF64 ||
        throw(DimensionMismatch("нужны согласованные комплексные матрицы инжекций"))
    pad = (size(sigma,3)-N)÷2
    pad>=0 && size(sigma)==(nz,nz,N+2pad,nk) ||
        throw(DimensionMismatch("неравные полосы дисперсии"))
    all(isfinite,sigma) && all(isfinite,n) && all(isfinite,p) ||
        throw(ArgumentError("неконечная самоэнергия"))
    for k in 1:nk, e in 1:N+2pad
        pad<e<=pad+N && continue
        a = view(sigma,:,:,e,k)
        norm(a-a')<=1.e-12*max(1.,norm(a)) ||
            throw(ArgumentError("внешняя самоэнергия имеет ширину без источника"))
    end
    matrix() = Array{ComplexF64}(undef,nz,nz,M,nk)
    profile() = balance ? Array{Float64}(undef,nz,M,nk) : nothing
    out = (;G=matrix(),L=matrix(),P=matrix(),face_current=Array{Float64}(undef,nz+1,M,nk),
        residual=Matrix{Float64}(undef,M,nk),collision=profile(),excluded=profile(),continuity=profile())
    Nops = d*nk
    _modular_line_workers!(out,line,U,sigma,n,p,pad,balance,Nops,slots)
    all(a->isnothing(a) || all(isfinite,a),out) || error("неполное покрытие или неконечные срезы")
    return out
end

# Пространство имён N занято библиотекой численных операторов.
function _modular_line_workers!(out,line,U,sigma,n,p,pad,balance,count,slots)
    N._production_worker_ranges!(count,slots;nested=true) do _,lo,hi
        for a in lo:hi
            _modular_solve_class!(out,line,U,sigma,n,p,pad,balance,mod1(a,line.d),cld(a,line.d))
        end
    end
end
