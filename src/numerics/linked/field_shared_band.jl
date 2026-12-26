# По вертикали участвуют все энергии данного класса по модулю |s|.
# Фонон сдвигает класс ровно на свою энергию. Обход в ширину держит
# два соседних класса близко, в том числе при замыкании цикла.
struct _FieldSharedRow
    buffer::Vector{Float64}
    position::Vector{Int}
end

@inline function _field_add!(row::_FieldSharedRow,i,j,b,x)
    iszero(x) && return
    offset = row.position[i]-row.position[j]
    abs(offset)<=b || throw(DimensionMismatch("связь за границей полосы классов"))
    row.buffer[b+1+offset] += x
    return nothing
end

function _field_shared_layout(n,nk,stride,shifts)
    d = abs(stride)
    0<d<n && nk>0 && all(h->h isa Int && h>=0,shifts) ||
        throw(ArgumentError("размеры классов сдвига"))
    jumps = sort!(unique!(vcat(0,shifts,-shifts)))
    neighbor(i) = (mod1(i+h,d) for h in jumps)
    seen = falses(d)
    lanes = Int[]
    stops = Int[]
    for root in 1:d
        seen[root] && continue
        push!(lanes,root)
        seen[root] = true
        pos = length(lanes)
        while pos<=length(lanes)
            for x in neighbor(lanes[pos])
                seen[x] && continue
                push!(lanes,x)
                seen[x] = true
            end
            pos += 1
        end
        push!(stops,length(lanes))
    end
    order = Int[]
    first = zeros(Int,d)
    last = similar(first)
    for x in lanes
        first[x] = length(order)+1
        for j in x:d:n, k in 1:nk
            push!(order,k+(j-1)*nk)
        end
        last[x] = length(order)
    end
    band = maximum(last[i]-first[j] for i in 1:d for j in neighbor(i))
    count = n*nk
    original = sizeof(Float64)*_field_band_length(big(count),big(band))+sizeof(Int)*count
    lu = sizeof(Float64)*(3big(band)+1)*count
    start = vcat(1,stops[1:end-1].+1)
    components = [first[lanes[a]]:last[lanes[b]] for (a,b) in zip(start,stops)]
    return (;order,position=invperm(order),band,groups=length(stops),components,lanes,original,lu)
end

function _field_shared_layout(ctx)
    (;scatter,w,p) = ctx
    ng = length(scatter.shifts)
    active = Int[scatter.shifts[i] for i in 1:ng if
        any(!iszero,view(scatter.C,i:ng:size(scatter.C,1),:,:))]
    return _field_shared_layout(length(w.centre),p.nk,w.stride,active)
end

function _field_shared_columns(ctx,used,injection=used)
    (;p,basis,chain,w,workers) = ctx
    r,nk,m = p.r,p.nk,length(w.lower)
    depth = fld(length(w.centre)-1,abs(w.stride))
    t = (;V=zeros(ComplexF64,r,r,3,m,nk),dose=zeros(3,m,nk),
        fraction=zeros(depth,2,m,nk))
    S = _field_full_sigma(used)
    _field_chain_ranges!(nothing,chain,basis,w.lower,S,used.U,w.step,w.stride,
        first(w.centre)-1,workers,_field_sources(injection,w),t;shared_contacts=true)
    return t
end

# A записан сразу в порядке классов. Слагаемые от радиусов
# складываются после переноса к полному индексу источника.
function _field_shared_matrix(ctx,state;radial=get(ctx,:radial,nothing),band_budget,equilibrate=false)
    get(ctx,:drive_boundary,:window)===:shared_paired ||
        throw(ArgumentError("производная требует парных переходов на общей цепи"))
    layout = _field_shared_layout(ctx)
    (;order,band) = layout
    layout.original+layout.lu<=band_budget ||
        throw(ArgumentError("превышен бюджет исходной полосы и LU"))
    units = equilibrate ? _field_shared_scaling(ctx,state) : nothing
    kinetic,injection = _field_shared_transform(state,units)
    count = length(order)
    packed = _FieldBand(count,band)
    weights = isnothing(radial) ? (1.,) : radial.weights
    blocks = isnothing(radial) ? (ctx.chain,) : radial.blocks
    length(blocks)==length(weights)>0 && all(>(0),weights) &&
        abs(sum(weights)-1)<=64eps(Float64) ||
        throw(ArgumentError("неверная мера радиального отклика"))
    mass = zeros(count)
    den = zeros(count)
    for i in eachindex(weights)
        part = (;ctx...,chain=blocks[i])
        t = _field_shared_columns(part,state.used,injection)
        y = _field_kinetic_matrix(part,kinetic,t;packed,weight=weights[i],add=(i!=1),layout,units)
        mass .+= weights[i].*y.mass
        den .= y.den
    end
    border = _field_shared_border(ctx,kinetic)
    return (;A=packed,band,layout,units,den=den[order],mass=mass[order],
        border_column=border.c[order],rhs=border.rhs[order])
end

# Умножение в исходном порядке энергий служит независимой сверке
# с касательной, которая обходится без распределения по столбцам.
function _field_shared_product(model,x)
    (;A,layout,band,mass) = model
    n = length(layout.order)
    length(x)==n || throw(DimensionMismatch("оси кинетической производной"))
    scaled = _field_shared_scaled(model)
    z = (scaled ? x./model.units.right : x)[layout.order]
    rows = _field_shared_rows(model)
    y = zeros(n)
    sums = zeros(n)
    for j in 1:n, i in max(1,j-band):min(n,j+band)
        v = _field_coefficient(A,i,j,band)
        y[i] += v*z[j]
        sums[j] += scaled ? v/rows[i] : v
    end
    if scaled
        y ./= rows
        sums ./= model.units.right[layout.order]
    end
    return (;A=y[layout.position],direct=dot(mass,z),sums=sums[layout.position])
end

# Одна зависимая строка — гипотеза. Отдельно проверяем отклик
# однородной задачи с единичным прямым числом. Возвращаем именно
# исходные невязки, не вычитая столбец с множителем.
function _field_shared_solve(ctx,model,target)
    model.layout.groups==1 ||
        throw(ArgumentError("одного ограничения недостаточно для несвязанных классов"))
    isfinite(target) || throw(ArgumentError("нечисловая поправка прямого числа"))
    B = _field_factor(ctx,model)
    isempty(B.empty_rows) || throw(ArgumentError("нулевые строки требуют проверки ранга"))
    (;position) = model.layout
    (;mass,rhs,border_column) = model
    function trial(b,t)
        z,stats = _field_solve(B,b,t)
        x = _field_shared_scaled(model) ? model.units.right.*z[position] : z[position]
        y = _field_shared_product(model,x)
        scale = _field_shared_scaled(model) ? model.units.left : 1.
        delta = y.A-b[position]./scale
        return (;x,lambda=stats.scale,direct=y.direct,charge_error=dot(mass,z)-t,
            original=norm(delta),bordered=norm(delta+stats.scale.*border_column[position]./scale),
            response=norm(x),gain=iszero(norm(x)) ? 0. : abs(y.direct)/norm(x),sum_defect=maximum(abs,y.sums))
    end
    unit = trial(zero(rhs),1.)
    step = trial(rhs,target)
    rows = _field_shared_rows(model)
    u = isnothing(rows) ? rhs : rhs./rows
    c = isnothing(rows) ? border_column : border_column./rows
    return (;step,unit,border=sum(c),rhs=sum(u),rhs_norm=norm(u))
end
