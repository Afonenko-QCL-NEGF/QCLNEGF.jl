export linked_modular_cell_guard

# Линейная свёртка на 1-pad:ne+pad. План рассчитан по полной
# эрмитовой Γ. У диагональной Γ меньше столбцов БПФ и строк Σ.
function _modular_cell_guard_layout(nz,ne,nk,pad,workers,order)
    all(x->x isa Int,(nz,ne,nk,pad,workers,order)) &&
        nz>=2 && ne>=2 && nk>=1 && pad>=0 && workers>=1 && 2<=order<=128 ||
        throw(ArgumentError("неверные оси, число потоков или порядок контура ячеек"))
    span = big(ne)+2big(pad)
    z = big(nz)
    outputs = z^2*(ne+span)*nk
    16outputs<=typemax(Int) || throw(ArgumentError("масса ячеек превышает адресное пространство"))
    radius = ne+pad-1
    count = nextprod((2,3,5),2radius+1)
    pairs = nz*(nz+1)÷2
    slots = min(workers,max(ne,pairs)*nk)
    # Выход, текущая Σ, образы Γ и по одному вектору на поток,
    # общее ядро, малые блоки и построение квадратуры. Обращения
    # каждой цепи с буфером Σ уже учтены в line.required_bytes.
    spectra = big(count)*(big(pairs)*nk+slots+1)
    scratch = big(slots)*(4z^2+32z+16)+8big(order)^2+32big(order)
    extra = 16*(outputs+spectra+scratch)+1024big(slots+1)
    extra<=typemax(Int) || throw(ArgumentError("переполнение бюджета контроля ячеек"))
    return (;nz,ne,nk,pad,span=Int(span),radius,count,pairs,workers,extra=Int(extra))
end

function _modular_cell_guard_bytes(nz,ne,nk,pad,workers,order)::Int
    return _modular_cell_guard_layout(nz,ne,nk,pad,workers,order).extra
end

function _modular_cell_guard_input(q,x,order,moments::Bool=false)
    (;op,line,pad,workers) = q
    (;nz,ne,nk,en,step) = op
    layout = _modular_cell_guard_layout(nz,ne,nk,pad,workers,order)
    required = big(q.storage.required_bytes)+layout.extra
    moments && (required+=(32big(nz)^2+8)*ne*nk)
    0<q.storage.required_bytes && required<=min(q.max_bytes,typemax(Int)) ||
        throw(ArgumentError("для контроля ячеек нужно $required байт при бюджете $(q.max_bytes)"))
    (;shift,d,h,counts,spaces) = line
    line.backend in (:band,:direct) && q.dispersion===:causal && iszero(line.margin) &&
        line.N==line.M==length(en)==ne && line.nz==nz && line.nk==nk && line.z==en &&
        0<step==line.step<Inf && h>=1 && -ne<shift<ne &&
        d==(iszero(shift) ? ne : abs(shift)) && pad==big(h)*abs(shift) &&
        line.voltage==shift*step && isfinite(line.voltage) &&
        counts==unique([fld(ne,d),cld(ne,d)]) && length(spaces)==length(counts) &&
        0<line.slots<=min(workers,d*nk) ||
        throw(ArgumentError("нужны общие торцы, исходная ось и причинная дисперсия до всех периодов"))
    lo = first(en)-step/2
    hi = lo+ne*step
    isfinite(lo) && isfinite(hi) && lo<first(en)<last(en)<hi &&
        all(>(0),diff(en)) && maximum(abs,diff(en).-step)<=128eps(Float64)*max(maximum(abs,en),step) ||
        throw(ArgumentError("вырожденная или неравномерная ось ячеек"))
    for (s,c) in zip(spaces,counts)
        s.periods==c+2h && s.offsets==(-fld(c,2)-h:cld(c,2)-1+h) &&
            s.nz==nz && size(s.geometry.diagonal)==(nz,nk) &&
            (line.backend===:band ? hasproperty(s,:metric) : hasproperty(s,:W)) ||
            throw(ArgumentError("изменились длина класса, рама или кольца"))
    end
    _modular_validate_state(q,x)
    Base.require_one_based_indexing(x.U,en)
    _modular_occupation(op,x.n)
    _modular_occupation(op,x.p)
    minimum(_field_positivity((x.n,x.p),workers))>=-1.e-10 ||
        throw(ArgumentError("отрицательная инжекция контроля ячеек"))
    return (;layout...,required_bytes=Int(required))
end

# Значение u отсчитывается от левого края. Фаза относительно центра
# равна u−1/2. Контур по полукругу из 0 в 1 разбит у вершины. У обоих
# краёв угол растёт как t³. Правая часть получается отражением левой
# и обращением её ориентации, поэтому вес справа сопряжён левому.
function _modular_cell_guard_arc(node,weight,step)
    t = (1+node)/2
    theta = (π/2)*t^3
    a,b = sincos(theta)
    u = complex(sin(theta/2)^2,a/2)
    w = (3/16)*weight*step*t^2*complex(a,b)
    0<imag(u)*step<Inf && isfinite(w) && !iszero(w) ||
        throw(ArgumentError("непредставимый узел верхней дуги ячейки"))
    return u,w
end

# K_d(u)=∫₀¹ dt/(d+u−t)/(2π). Логарифмы берутся из верхней
# полуплоскости. Около концов храним оба расстояния без вычитания
# близких чисел. Вдали log1p сохраняет малые коэффициенты.
function _modular_cell_guard_kernel!(fft,u)
    (;kernel,radius,count) = fft
    fill!(kernel,0.)
    @inbounds for d in -radius:radius
        a,b = d+u,(d-1)+u
        value = abs(d)<=1 ? log(a)-log(b) : log1p(inv(b))
        kernel[d<0 ? count+d+1 : d+1] = value/(2π)
    end
    fft.forward*kernel
    kernel ./= count
    return nothing
end

# Фактическая Γ определяет выбор пути. Даже у диагональной модели
# при проверке может быть передана полная матричная начальная пара.
function _modular_cell_guard_diagonal(x,layout)
    (;nz,ne,nk) = layout
    for k in 1:nk,e in 1:ne,j in 2:nz,i in 1:j-1
        iszero(_modular_width(x.n,x.p,i,j,e,k)) || return false
    end
    return true
end

function _modular_cell_guard_fft(x,layout)
    (;nz,ne,nk,pairs,count,span,workers) = layout
    diagonal = _modular_cell_guard_diagonal(x,layout)
    width = diagonal ? nz : pairs
    slots = _matsubara_resolvent_workers(workers,width*nk)
    kernel = zeros(ComplexF64,count)
    plans = _modular_field_fft(layout)
    work = [similar(kernel) for _ in 1:slots]
    spectrum = Matrix{ComplexF64}(undef,count,width*nk)
    sigma = Array{ComplexF64}(undef,diagonal ? nz : nz*nz,span,nk)
    N._production_worker_ranges!(width*nk,slots;nested=true) do slot,lo,hi
        y = work[slot]
        for job in lo:hi
            k,pair = cld(job,width),mod1(job,width)
            i,j = diagonal ? (pair,pair) : _la_sites(pair)
            @inbounds for e in 1:ne
                y[e] = _modular_width(x.n,x.p,i,j,e,k)
            end
            fill!(view(y,ne+1:count),0.)
            plans.forward*y
            copyto!(view(spectrum,:,job),y)
        end
    end
    return (;layout...,plans...,diagonal,width,slots,kernel,work,spectrum,sigma)
end

# В нижнем треугольнике Γ_{ji}=conj(Γ_{ij}). Её образ Фурье
# сопрягается с обращением индекса. Сама Σ(z) не эрмитова. Поэтому
# в обеих ориентациях умножаем на ОДНО комплексное ядро.
function _modular_cell_guard_sigma!(fft)
    (;width,nz,nk,count,slots,spectrum,kernel,work,sigma,pad,span,diagonal) = fft
    N._production_worker_ranges!(width*nk,slots;nested=true) do slot,lo,hi
        y = work[slot]
        for job in lo:hi
            k,pair = cld(job,width),mod1(job,width)
            i,j = diagonal ? (pair,pair) : _la_sites(pair)
            for direction in 1:(i==j ? 1 : 2)
                if direction==1
                    index = diagonal ? i : i+(j-1)*nz
                    @inbounds for l in 1:count
                        y[l] = kernel[l]*spectrum[l,job]
                    end
                else
                    index = j+(i-1)*nz
                    y[1] = kernel[1]*conj(spectrum[1,job])
                    @inbounds for l in 2:count
                        y[l] = kernel[l]*conj(spectrum[count+2-l,job])
                    end
                end
                fft.backward*y
                @inbounds for row in 1:span
                    e = row-pad
                    sigma[index,row,k] = y[e>0 ? e : count+e]
                end
            end
        end
    end
    all(isfinite,sigma) || error("нечисловая Σ на комплексном контуре ячеек")
    return sigma
end

# Моменты измеряются в той же ячейке. На дуге t комплексное,
# поэтому степени входят в вес до выделения спектральной части.
@inline function _modular_cell_guard_weights(data,u,w,height)
    isnothing(data) && return nothing
    t = 2u-1
    return (;data...,w1=w*t,w2=w*t^2,height)
end

# Каждый из двух ближайших к граням узлов даёт положительное ядро
# Пуассона η²/((E−Re z)²+η²). Здесь нет веса квадратуры или 1/(2π).
@inline function _modular_cell_guard_edge!(mom,G,e,k)
    (isnothing(mom) || iszero(mom.height)) && return nothing
    value = 0.
    @inbounds for i in axes(G,1)
        value -= mom.height*imag(G[i,i])
    end
    isfinite(value) && value>=0 || error("нарушена положительность краевого отклика")
    mom.edge[e,k] += value
    return nothing
end

# Для Ванье и полной Γ передаём все блоки, включая оба запаса.
# Прямой путь всегда вызывает полное обращение на той же цепи.
function _modular_cell_guard_resolvent!(mass,buffer,space,solve,q,x,fft,k,origin,centres,E,w,mom)
    (;nz,pad,sigma,diagonal) = fft
    (;shift,voltage) = q.line
    S = view(buffer,:,:,1:space.periods)
    for (j,m) in enumerate(space.offsets)
        row = origin+m*shift+pad
        if diagonal
            for i in 1:nz
                S[i,i,j] = sigma[i,row,k]
            end
        else
            copyto!(view(S,:,:,j),1,view(sigma,:,row,k),1,nz*nz)
        end
    end
    values = solve(space,k,E,x.U,voltage,S;centres)
    dyson = 0.
    for (m,v) in zip(centres,values)
        v.offset==m || error("изменился порядок физических блоков")
        e = origin+m*shift
        _modular_field_add!(view(mass,:,:,e,k),v.G,w)
        if !isnothing(mom)
            _modular_field_add!(view(mom.m1,:,:,e,k),v.G,mom.w1)
            _modular_field_add!(view(mom.m2,:,:,e,k),v.G,mom.w2)
            _modular_cell_guard_edge!(mom,v.G,e,k)
        end
        dyson = max(dyson,v.residual)
    end
    return dyson
end

# Невязка на всём выбранном блоке после исключения левой и правой
# полуцепей. Открытые швы входят в два диагональных элемента.
function _modular_cell_guard_residual!(mass,G,D,H,base,e,k,w,left,right,mom)
    nz = size(G,1)
    defect = normB = normG = 0.
    @inbounds for i in 1:nz
        b = D[base+i]
        i==1 && (b-=left)
        i==nz && (b-=right)
        normB += abs2(b)
        i<nz && (normB+=2abs2(H.ev[base+i]))
        for j in 1:nz
            g = G[i,j]
            v = b*g-(i==j)
            i>1 && (v-=H.ev[base+i-1]*G[i-1,j])
            i<nz && (v-=H.ev[base+i]*G[i+1,j])
            defect += abs2(v)
            normG += abs2(g)
            # При диагональной Σ и вещественной БДД G комплексно
            # симметрична. Возвращаем каждый элемент матрицы массы.
            mass[i,j,e,k] -= 2imag(w*g)
            if !isnothing(mom)
                mom.m1[i,j,e,k] -= 2imag(mom.w1*g)
                mom.m2[i,j,e,k] -= 2imag(mom.w2*g)
            end
        end
    end
    scale = sqrt(normB)*sqrt(normG)
    isfinite(scale) && isfinite(defect) || error("нечисловая невязка диагональной БДД")
    _modular_cell_guard_edge!(mom,G,e,k)
    return sqrt(defect)/max(1.,scale)
end

# При строго диагональной ширине на БДД достаточно скалярных
# поверхностных G. После соединения на узле i получаем столбец выше
# диагонали переносом от i к 1. Вне рабочего окна нужны только
# граничные отклики. Расстояния до стенок одинаковы для всего класса.
function _modular_cell_guard_scalar!(mass,ws,space,H,line,fft,k,origin,E,w,mom)
    (;D,L,G) = ws
    (;nz,pad,sigma,span) = fft
    (;shift,h) = line
    n = space.periods*nz
    left = zero(ComplexF64)
    for (j,m) in enumerate(space.offsets)
        row = origin+m*shift+pad
        1<=row<=span || error("не хватает дисперсии до стенки")
        base = (j-1)*nz
        @inbounds for i in 1:nz
            a = base+i
            D[a] = (E-H.dv[a])-sigma[i,row,k]
            left = inv(D[a]-(a==1 ? 0. : abs2(H.ev[a-1])*left))
            isfinite(left) || error("вырожденная левая полуцепь контроля ячеек")
            L[a] = left
        end
    end
    right = zero(ComplexF64)
    dyson = 0.
    for j in space.periods:-1:1
        base = (j-1)*nz
        e = origin+space.offsets[j]*shift
        observe = h<j<=space.periods-h
        if observe
            1<=e<=line.N || error("неверный индекс физического центра")
            wallR = abs2(H.ev[base+nz])*right
        end
        @inbounds for i in nz:-1:1
            a = base+i
            b = D[a]-(a==n ? 0. : abs2(H.ev[a])*right)
            if observe
                g = inv(b-abs2(H.ev[a-1])*L[a-1])
                G[i,i] = g
                for l in i-1:-1:1
                    g *= H.ev[base+l]*L[base+l]
                    G[l,i] = G[i,l] = g
                end
            end
            right = inv(b)
            isfinite(right) || error("вырожденная правая полуцепь контроля ячеек")
        end
        if observe
            wallL = abs2(H.ev[base])*L[base]
            residual = _modular_cell_guard_residual!(mass,G,D,H,base,e,k,w,wallL,wallR,mom)
            dyson = max(dyson,residual)
        end
    end
    return dyson
end

function _modular_cell_guard_range!(mass,q,x,fft,u,w,mom,lo,hi,::Val{scalar}) where scalar
    (;line) = q
    (;nz,d,N,shift,voltage,spaces,counts) = line
    longest = maximum(s->s.periods,spaces)
    if scalar
        ws = (;G=Matrix{ComplexF64}(undef,nz,nz),D=Vector{ComplexF64}(undef,nz*longest),
            L=Vector{ComplexF64}(undef,nz*longest))
    else
        S = zeros(ComplexF64,nz,nz,longest)
        solve = line.backend===:band ? linked_modular_band_resolvent : linked_modular_resolvent
    end
    dyson = 0.
    previous = (0,0)
    H = nothing
    for job in lo:hi
        lane,k = mod1(job,d),cld(job,d)
        (;origin,centres) = _modular_class(N,shift,lane)
        block = length(centres)-first(counts)+1
        space = spaces[block]
        E = line.z[origin]+(u-.5)*line.step
        isfinite(E) && imag(E)>0 || throw(ArgumentError("неверная энергия дуги ячейки"))
        if scalar
            if previous!=(block,k)
                H = _modular_open_hamiltonian(space,k,x.U,voltage)
                previous = (block,k)
            end
            r = _modular_cell_guard_scalar!(mass,ws,space,H,line,fft,k,origin,E,w,mom)
        else
            r = _modular_cell_guard_resolvent!(mass,S,space,solve,q,x,fft,k,origin,centres,E,w,mom)
        end
        dyson = max(dyson,r)
    end
    return dyson
end

"""
    linked_modular_cell_guard(q,x; order::Int=8,moments::Bool=false,split_arc::Bool=false)

Независимый интеграл i(Gᴿ−Gᴿ†) dE/(2π) на каждой исходной
энергетической ячейке и каждом кольце. Оси `mass` — (z,z,E,k) в
физических координатах, без спина и суммирования по кольцам.
`x` — полный вход свободной подстановки. Γ=n+p постоянно внутри
ячейки и равно нулю за окном. Причинная дисперсия сохранена во всех
периодах вплоть до общих торцов при обоих знаках поля и при нуле.

Две половины верхней дуги имеют по `order` узлов Гаусса (2…128).
`points` — число общих комплексных фаз на ячейку, `dyson` — наибольшая
нормированная невязка обращения. `required_bytes` включает основной
план задачи, массивы результата и рабочие буферы. Удержание
результатов других порядков учитывает вызывающая сторона.

Для отдельной перепроверки `split_arc=true` делит каждую половину
по параметру t на [0,½] и [½,1], оставляя по `order` узлов на часть.
Всего 4·order общих фаз, без разрыва дисперсии на границе частей.
Для повышения порядка явно задайте новое значение на том же входе.
Перепроверка не снимает исходный отказ и не меняет правило итерации.

При `moments=true` на тех же узлах возвращаются полные матрицы `m1`
и `m2` в мере `mass` с множителями t и t², где t=2(E−Eᵢ)/ΔE.
В `edge[e,k]` суммируются −η Im tr G по двум зеркальным узлам,
ближайшим к левой и правой граням. Высота этих точек η в E₀ записана
в `edge_height`. Это индикатор концентрации массы у границ. Верхней
границы ошибки всего интеграла он сам по себе не даёт. Дополнительная
память равна двум матрицам размера `mass` и 8 ne nk байтам для `edge`.

Квадратура не проверяет полноту по всей оси или точность шага
самосогласования. Нужна независимая проверка разрешения пиков, в
частности при полюсе на границе ячейки.
"""
function linked_modular_cell_guard(q,x;order::Int=8,moments::Bool=false,split_arc::Bool=false)
    layout = _modular_cell_guard_input(q,x,order,moments)
    (;nz,ne,nk,required_bytes) = layout
    (;line) = q
    fft = _modular_cell_guard_fft(x,layout)
    scalar = fft.diagonal && line.backend===:band && all(s->iszero(s.plan.modes),line.spaces)
    if scalar
        for space in line.spaces
            isone(space.kernel) && all(isone,space.metric.diag) &&
                all(iszero,space.metric.lower) && all(iszero,space.metric.upper) ||
                throw(ArgumentError("для скалярного прохода нужна координатная метрика"))
        end
    end
    rule = gauss_rule(order)
    mass = zeros(ComplexF64,nz,nz,ne,nk)
    data = moments ? (;m1=zero(mass),m2=zero(mass),edge=zeros(ne,nk)) : nothing
    edge_height = 0.
    residual = zeros(line.slots)
    parts = split_arc ? 2 : 1
    for part in 1:parts, i in eachindex(rule.nodes)
        node,weight = rule.nodes[i],rule.weights[i]
        if split_arc
            node = (node+(part==1 ? -1 : 1))/2
            weight /= 2
        end
        u,w = _modular_cell_guard_arc(node,weight,line.step)
        height = part==1 && i==1 ? imag(u)*line.step : 0.
        part==1 && i==1 && (edge_height=height)
        _modular_cell_guard_kernel!(fft,u)
        for side in 1:2
            if side==2
                # K_d(1−conj u) = −conj K_{−d}(u). В частотной области
                # разворот и сопряжение дают сопряжение без перестановки.
                u,w = 1-conj(u),conj(w)
                @inbounds for j in eachindex(fft.kernel)
                    fft.kernel[j] = -conj(fft.kernel[j])
                end
            end
            _modular_cell_guard_sigma!(fft)
            mom = _modular_cell_guard_weights(data,u,w,height)
            N._production_worker_ranges!(line.d*nk,line.slots;nested=true) do slot,lo,hi
                v = _modular_cell_guard_range!(mass,q,x,fft,u,w,mom,lo,hi,Val(scalar))
                residual[slot] = max(residual[slot],v)
            end
        end
    end
    dyson = maximum(residual)
    isfinite(dyson) && all(isfinite,mass) || error("нечисловая спектральная масса ячеек")
    out = (;mass,order,points=2order*parts,dyson,required_bytes)
    isnothing(data) && return out
    all(A->all(isfinite,A),data) && 0<edge_height<Inf ||
        error("нечисловые моменты или высота краевого отклика")
    return (;out...,data...,edge_height)
end
