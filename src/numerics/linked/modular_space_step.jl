# Позиция и энергия относятся к центру периода в соглашении _field_reduce.
# Наклон поля и смещение периода входят в H один раз.
function _modular_open_hamiltonian(space,k,U,voltage)
    (;nz,geometry,periods,offsets) = space
    (;diagonal,links,hop,left,right,x) = geometry
    k isa Int && k in axes(diagonal,2) ||
        throw(ArgumentError("неверный радиальный индекс цепи"))
    U isa AbstractVector{<:Real} && length(U)==nz ||
        throw(DimensionMismatch("нужен один вещественный потенциал на период"))
    voltage isa Real && isfinite(voltage) && all(isfinite,U) ||
        throw(ArgumentError("неконечное поле или потенциал"))
    d = repeat(diagonal[:,k] .+ U .+ voltage .* (.5 .- x),periods)
    for (j,m) in enumerate(offsets)
        view(d,(j-1)*nz+1:j*nz) .-= m*voltage
    end
    d[1] += left
    d[end] += right
    all(isfinite,d) || throw(ArgumentError("переполнение энергии периода"))
    h = repeat([links;hop],periods)
    pop!(h)
    return SymTridiagonal(d,h)
end

"""
    linked_modular_hamiltonian(space, k, U, voltage)

Проецировать на `space.W` полную цепь с двумя торцами Дирихле.
`k` — номер кольца, `U` — потенциальная энергия по ячейкам одного
периода. `voltage` — подписанный спад энергии электрона за период.
Все энергии в единицах E₀.
"""
function linked_modular_hamiltonian(space,k,U,voltage)
    H = _modular_open_hamiltonian(space,k,U,voltage)
    return space.W'*(H*space.W)
end

"""
    linked_modular_velocity(space, k, U, voltage)

Сравнить проекцию физической скорости и коммутатор после проекции.
Позиция в периодах, скорость в единицах Lₚ E₀/ℏ. Поле `difference`
измеряет потерю при усечении электронного подпространства.
"""
function linked_modular_velocity(space,k,U,voltage)
    (;W,geometry,offsets) = space
    H = _modular_open_hamiltonian(space,k,U,voltage)
    z = [m+x for m in offsets for x in geometry.x]
    HW = H*W
    ZW = z .* W
    position = W'*ZW
    h = W'*HW
    projected = im .* (W'*(H*ZW .- z .* HW))
    commutator = im .* (h*position .- position*h)
    return (;position,projected,commutator,difference=projected-commutator)
end

function _modular_source_rank(space,frame)
    isnothing(frame) && return space.nz
    frame isa AbstractMatrix && size(frame,1)==space.nz && 1<=size(frame,2)<=space.nz ||
        throw(DimensionMismatch("неверная форма локальной рамы источников"))
    all(isfinite,frame) && norm(frame'*frame-I,Inf)<=1e-12 ||
        throw(ArgumentError("локальная рама источников не ортонормирована"))
    return size(frame,2)
end

function _modular_check_blocks(space,blocks,r;injection=false)
    blocks isa AbstractArray{<:Number,3} && size(blocks)==(r,r,space.periods) ||
        throw(DimensionMismatch("ожидалась локальная матрица на каждый период цепи"))
    Base.require_one_based_indexing(blocks)
    all(isfinite,blocks) || throw(ArgumentError("неконечные элементы источника"))
    if injection
        for b in eachslice(blocks;dims=3)
            norm(b-b',Inf) <= 64eps(Float64)*r*norm(b,Inf) ||
                throw(ArgumentError("неэрмитова кинетическая инжекция"))
        end
    end
    return nothing
end

# Каждый локальный источник действует на ВСЕ моды через ограничения W.
# Межпериодные элементы после проекции не отбрасываются.
function _modular_project(space,blocks,frame,r)
    (;nz,periods,W) = space
    rank = size(W,2)
    projected = zeros(ComplexF64,rank,rank)
    temp = Matrix{ComplexF64}(undef,r,rank)
    qbuf = isnothing(frame) ? nothing : similar(temp)
    for j in 1:periods
        block = view(blocks,:,:,j)
        iszero(block) && continue
        rows = view(W,(j-1)*nz+1:j*nz,:)
        basis = isnothing(frame) ? rows : mul!(qbuf,frame',rows)
        mul!(temp,block,basis)
        mul!(projected,basis',temp,1.,1.)
    end
    return projected
end

"""
    linked_modular_project(space, blocks; frame=nothing)

Вернуть W† diag(B₁, …, Bₚ) W для локальной вершины, инжекции или
самоэнергии. `blocks` имеет оси (координата, координата, период).
Если задана ортонормированная локальная рама Q = `frame`, первые две
оси имеют её ранг и в каждом периоде используется Q B Q†.
"""
function linked_modular_project(space,blocks;frame=nothing)
    r = _modular_source_rank(space,frame)
    _modular_check_blocks(space,blocks,r)
    return _modular_project(space,blocks,frame,r)
end

function _modular_population(space,X,rows)
    (;geometry,nz,W) = space
    # В расширении присутствуют обе стороны каждого физического среза.
    # Внешние стенки имеют нулевой поток, а не связь с другим торцом.
    left = first(rows)>1
    right = last(rows)<size(W,1)
    extended = view(W,first(rows)-left:last(rows)+right,:)
    block = extended*X*extended'
    inner = 1+left:nz+left
    local_block = block[inner,inner]
    density = real.(diag(local_block))
    flow = zeros(nz+1)
    left && (flow[1] = geometry.hop*imag(block[first(inner),first(inner)-1]))
    right && (flow[end] = geometry.hop*imag(block[last(inner),last(inner)+1]))
    for j in 1:nz-1
        flow[j+1] = imag(local_block[j,j+1])
    end
    return (;local_block,density,flow)
end

function _modular_balance(space,H,h,Σ,N,G,L)
    W = space.W
    diag_im(X) = [2imag(dot(view(W,i,:),view(X,i,:))) for i in axes(W,1)]
    collision = diag_im(W*(Σ*L+N*G'))
    excluded = diag_im((H*W-W*h)*L)
    return (;collision,excluded)
end

function _modular_continuity(current,collision,excluded)
    divergence = -diff(current)
    residual = divergence + collision - excluded
    all(isfinite,residual) || error("нечисловая невязка локальной непрерывности")
    return (;divergence,collision,excluded,residual)
end

function _modular_output(space,m,energy,voltage,g,l,p,residual,terms)
    (;nz,offsets,W,geometry) = space
    j = m-first(offsets)
    rows = j*nz+1:(j+1)*nz
    B = view(W,rows,:)
    G = B*g*B'
    anti = diag(G,1)-diag(G,-1)
    data = (;offset=m,energy=energy+m*voltage,G,anti,residual)
    if isnothing(l)
        return (;data...,L=nothing,P=nothing,A=nothing,density=nothing,density_p=nothing,
            flow=nothing,flow_p=nothing,current=nothing,jump=nothing,balance=nothing)
    end
    occupied = _modular_population(space,l,rows)
    empty = _modular_population(space,p,rows)
    L,P = occupied.local_block,empty.local_block
    A = im .* (G-G')
    jump = norm(A-L-P)/max(norm(A),floatmin(Float64))
    (;density,flow) = occupied
    current = 2 .* [-flow[1];geometry.links .* flow[2:end-1];flow[end]]
    all(isfinite,current) && isfinite(jump) || error("нечисловые ток или скачок")
    balance = isnothing(terms) ? nothing :
        _modular_continuity(current,terms.collision[rows],terms.excluded[rows])
    return (;data...,L,P,A,density,density_p=empty.density,flow,flow_p=empty.flow,current,jump,balance)
end

"""
    linked_modular_resolvent(space, k, energy, U, voltage, sigma, n=nothing, p=nothing;
                             frame=nothing, centres=nothing, balance=false)

Одно прямое обращение на открытой цепи. Все энергии, потенциалы и
самоэнергии даны в единицах E₀. В срезе `j` каждой входной матрицы
лежат данные при `energy + space.offsets[j]*voltage`. Их первые две
оси задаются как в [`linked_modular_project`](@ref). Передайте `sigma`
целиком, включая антиэрмитову часть. Инжекции n и p задаются вместе
только на действительной оси. Без них возвращается запаздывающая часть.

По умолчанию результат относится к нулевому периоду. Для `centres`
из нескольких смещений выводится вектор результатов в заданном порядке
из одного обращения. G, L, P, A и оба профиля — в физических координатах
периода. `current` содержит прямой ток на всех срезах до множителя
спина, меры k, dE/(2π) и перевода единиц. `flow`, `flow_p` и `anti`
имеют соглашения прямой цепи БДД. `jump` — относительная невязка A−L−P.
При `balance=true` на действительной оси отдельно вычисляются разность
токов, локальный источник столкновений и вклад исключённых направлений.
"""
function linked_modular_resolvent(space,k,energy,U,voltage,sigma,n=nothing,p=nothing;
        frame=nothing,centres=nothing,balance::Bool=false)
    energy isa Number && isfinite(energy) && imag(energy)>=0 ||
        throw(ArgumentError("энергия должна лежать на оси или в верхней полуплоскости"))
    isnothing(n)==isnothing(p) && (isnothing(n) || isreal(energy)) ||
        throw(ArgumentError("на действительной оси нужны обе инжекции или ни одной"))
    balance && isnothing(n) && throw(ArgumentError("для баланса нужны обе инжекции"))
    if !isnothing(centres)
        centres isa AbstractVector{Int} && !isempty(centres) &&
            length(centres)<=space.periods && all(in(space.offsets),centres) &&
            allunique(centres) || throw(ArgumentError("неверные центры открытой цепи"))
    end
    r = _modular_source_rank(space,frame)
    _modular_check_blocks(space,sigma,r)
    if !isnothing(n)
        _modular_check_blocks(space,n,r;injection=true)
        _modular_check_blocks(space,p,r;injection=true)
    end
    H = _modular_open_hamiltonian(space,k,U,voltage)
    h = space.W'*(H*space.W)
    Σ = _modular_project(space,sigma,frame,r)
    B = energy*I-h-Σ
    all(isfinite,B) || throw(ArgumentError("переполнение оператора открытой цепи"))
    G = inv(B)
    residual = norm(B*G-I)/max(1.,norm(B)*norm(G))
    all(isfinite,G) && isfinite(residual) || error("нечисловая резольвента цепи")
    function population(source)
        X = G*source*G'
        all(isfinite,X) || error("нечисловая кинетика цепи")
        return (X+X')/2
    end
    # Обе кинетики вычисляются независимо. Скачок служит проверкой.
    N = isnothing(n) ? nothing : _modular_project(space,n,frame,r)
    L = isnothing(n) ? nothing : population(N)
    P = isnothing(p) ? nothing : population(_modular_project(space,p,frame,r))
    terms = balance ? _modular_balance(space,H,h,Σ,N,G,L) : nothing
    output(m) = _modular_output(space,m,energy,voltage,G,L,P,residual,terms)
    return isnothing(centres) ? output(0) : map(output,centres)
end
