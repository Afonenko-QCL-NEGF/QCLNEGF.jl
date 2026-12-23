export linked_bdd_chain, linked_bdd_resample

# Радиальная сетка бывает исходной или составной в t = (κ/κmax)².
# У каждого интервала Гаусса сумма его весов задаёт длину в t.
function _bdd_radial_measure(g, original)
    κ, w = g.κ, g.wᵏ
    length(κ) == length(w) == length(original.κ) ||
        throw(DimensionMismatch("Число колец и весов не соответствует сетке"))
    all(isfinite,κ) && all(>(0),diff(κ)) && all(v -> isfinite(v) && v > 0,w) ||
        throw(ArgumentError("Нужны возрастающие радиусы и положительные веса колец"))
    κ == original.κ && w == original.wᵏ && return
    cutoff = last(original.κ)
    0 < first(κ) < last(κ) < cutoff ||
        throw(ArgumentError("Изменены узлы или веса радиальной сетки"))
    t = (κ ./ cutoff).^2
    mass = w ./ (cutoff^2/(4π))
    edges = [0.; cumsum(mass)]
    tol = 128eps(Float64)
    abs(last(edges)-1) <= tol || throw(ArgumentError("Нарушена мера κ dκ/(2π)"))
    i = 1
    while i <= length(κ)
        a = edges[i]
        found = false
        width = moment = 0.
        for j in i:length(κ)
            width += mass[j]
            moment += mass[j]*t[j]
            abs(moment/width - (a+width/2)) <= tol || continue
            rule = _bdd_panel_rule(j-i+1)
            maximum(abs, t[i:j] .- (a .+ width .* ((rule.nodes .+ 1) ./ 2))) <= tol &&
                maximum(abs, mass[i:j] ./ width .- rule.weights ./ 2) <= tol || continue
            i = j+1
            found = true
            break
        end
        found || throw(ArgumentError("Кольца не совпадают с составной квадратурой Гаусса"))
    end
end

function _check_bdd_inputs(p, n, s, g, profiles, geo, phys, refinement)
    nz, nk, window = n.N_z, n.N_k, 2n.P_basis+1
    nm = n.N_b*window
    iszero(phys.F) && iszero(geo.voltage) ||
        throw(ArgumentError("Для равновесной цепи БДД нужно нулевое поле"))
    _check_linked_period(p,s,g,nz)
    original = _bdd_rebuild_grid(p,n,s,profiles,refinement)
    tol = 16eps(Float64)*phys.Lp
    maximum(abs, g.x-original.x) <= tol && maximum(abs, g.wˣ-original.wˣ) <= tol ||
        throw(ArgumentError("Центры или ширины ячеек расходятся с разбиением слоёв"))
    _bdd_radial_measure(g, original)
    declared = RefOps.build_profiles(p,n,s,g)
    all(k -> getproperty(profiles,k) == getproperty(declared,k),
        (:Eᶜ, :mᶻᵣ, :m_parallelᵣ, :εᵣ, :x_Al, :layer_index)) ||
        throw(ArgumentError("Материальные профили не соответствуют слоям"))
    # Допускаются и объёмный профиль, и заданный внутри слоя донорный лист.
    length(profiles.Nᴰ) == nz && all(>=(0), profiles.Nᴰ) &&
        all(i -> iszero(profiles.Nᴰ[i]) || p.layers[declared.layer_index[i]].doped, 1:nz) &&
        isapprox(dot(g.wˣ,profiles.Nᴰ), phys.Nᴰ²ᴰ; rtol=64eps(Float64)) ||
        throw(ArgumentError("Доза или слой доноров не соответствует входу"))
    size(geo.modes) == (nz*window,nm) && size(geo.hamiltonian) == (nm,nm,nk) &&
        size(geo.hops) == (nz+1,nk) && size(geo.local_frame,1) == nz &&
        n.N_b <= size(geo.local_frame,2) <= nz ||
        throw(DimensionMismatch("Размеры исходного модального окна не согласованы"))
    geo.block_width == n.N_b && geo.offsets == -n.P_basis:n.P_basis && geo.reach == window-1 ||
        throw(ArgumentError("Нарушен порядок периодов модального окна"))
    all(A -> isreal(A) && all(isfinite,A), (geo.modes,geo.local_frame,geo.hamiltonian,geo.hops)) &&
        norm(geo.modes' * geo.modes - I) <= 1e-10 &&
        maximum(abs,geo.local_frame' * geo.local_frame - I) <= 1e-12 ||
        throw(ArgumentError("Нужны вещественные матрицы и ортонормированные моды и Q"))
    return window
end

function _bdd_mode_losses(modes,frame,window)
    restrictions = reshape(modes,size(frame,1),:)
    residual = restrictions - frame*(frame' * restrictions)
    projection_loss = norm(residual)/norm(restrictions)
    maximum_mode_loss = maximum(axes(modes,2)) do m
        norm(view(residual,:,(m-1)*window+1:m*window))/norm(view(modes,:,m))
    end
    return (;projection_loss,maximum_mode_loss)
end

function _bdd_frame(p, s, g, geo, window, interface_count)
    nz, rank = size(geo.local_frame)
    restrictions = reshape(geo.modes,nz,:)
    frame = real.(geo.local_frame)
    if rank==nz && frame==I
        iszero(interface_count) ||
            throw(ArgumentError("дополнять полную координатную раму зондами IFR нельзя"))
        return (;frame,_bdd_mode_losses(geo.modes,frame,window)...)
    end
    modes = svd(restrictions)
    # Оптимальная ошибка исходной SVD инвариантна к знакам векторов
    # и ориентации вырожденных подпространств.
    defect = norm(restrictions - frame*(frame' * restrictions))
    best = norm(modes.S[min(rank,end)+1:end])
    defect <= best + 128eps(Float64)*max(size(restrictions)...)*norm(restrictions) ||
        throw(ArgumentError("Исходная Q не сохраняет старшее подпространство мод"))
    if interface_count > 0
        retained = rank-interface_count
        interface_count == length(p.interfaces) && count(iszero,p.interfaces) == 1 &&
            1 <= retained <= min(size(restrictions)...) ||
            throw(ArgumentError("Для расширения Q нужны старшие моды и все интерфейсы с швом в нуле"))
        base = real.(modes.U[:,1:retained])
        sites = Matrix(transpose(first(_linked_interface_probes(p,s,g))))
        lengths = sqrt.(sum(abs2,sites;dims=1))
        all(v -> isfinite(v) && v > 0, lengths) ||
            throw(ArgumentError("Нулевой или неконечный зонд шероховатости"))
        sites ./= lengths
        minimum(svdvals(sites - base*(base' * sites))) > 1e-9 ||
            throw(ArgumentError("Зонды шероховатости не дают независимого дополнения Q"))
        # QR одновременно вычитает старшие моды и ортогонализует зонды.
        extension = Matrix(qr(hcat(base,sites)).Q)
        frame = hcat(base,extension[:,retained+1:rank])
        maximum(abs,frame' * frame - I) <= 1e-12 && norm(sites-frame*(frame' * sites)) <= 1e-10 ||
            throw(ArgumentError("Потеря ортогональности или направлений IFR в дополненной Q"))
    end
    losses = _bdd_mode_losses(geo.modes,frame,window)
    return (;frame,losses...)
end

"""
    linked_bdd_chain(p, n, s, g, profiles, geo; periods, interface_count=0, refinement=nothing)

Собрать открытую цепь БенДэниела — Дьюка при нулевом поле. `geo` — первый
результат [`linked_reference_geometry`](@ref). Нечётное число периодов цепи
выбирается независимо от размера модального окна. В `radial` сохранены диагональ
`base` при κ=0, `slope` при κ², грани `faces` в κ², радиусы `nodes` и
веса `weights`. Грани ячеек меры получены накоплением весов. У составной
квадратуры они отличаются от границ панелей. К диагоналям каждого
периода уже добавлена поперечная энергия. Знаковые связи `links` и `hop`
входят в H, добавки `left` и `right` относятся только к двум внешним
торцам всей цепи. Все энергии безразмерны, `x = (z−z₀)/Lₚ`. Радиальные
узлы и веса берутся из `build_grids` или [`linked_gauss_radial`](@ref).
Для вложенной сетки передайте `refinement` из [`linked_bdd_refinement`](@ref).
При каждой сборке проверяются фактические центры и ширины всех ячеек.

В координатах с множителем √w используется евклидова метрика. При нулевом
`interface_count` сохраняется локальная Q. Иначе при том же полном ранге
заменяются последние направления на ортогональное дополнение по всем
физическим зондам IFR, включая шов в нуле. Используйте `frame` во всех
ядрах рассеяния. `projection_loss` — относительная норма Фробениуса потери
всех мод. Заново сравните `maximum_mode_loss` с допуском для отдельной моды.
"""
function linked_bdd_chain(p, n, s, g, profiles, geo; periods::Int, interface_count::Int=0,
        refinement=nothing)
    periods > 0 && isodd(periods) && interface_count >= 0 ||
        throw(ArgumentError("Нужны положительное нечётное число периодов и неотрицательное число зондов"))
    phys = N._scaled_physics(p,s)
    window = _check_bdd_inputs(p,n,s,g,profiles,geo,phys,refinement)
    nz, C = n.N_z, _C̄(s)
    H = RefOps._open_bdd_operator(repeat(profiles.Eᶜ,window),repeat(profiles.mᶻᵣ,window),
        repeat(g.wˣ,window),C)
    masses = 1 ./ profiles.m_parallelᵣ
    h0 = geo.modes' * H * geo.modes
    parallel = geo.modes' * (repeat(masses,window) .* geo.modes)
    # Берём внутренний блок и два соседних шва. На крайних ячейках
    # фактические условия Дирихле заменяют диагональный вклад одного шва.
    rows = nz+1:2nz
    links = H.ev[nz+1:2nz-1]
    hop = H.ev[nz]
    left = first(H.dv)-H.dv[first(rows)]
    right = last(H.dv)-H.dv[last(rows)]
    # Коэффициенты до выбора узлов. Оставляем порядок умножений
    # в прежней узловой диагонали для точного повтора исходного расчёта.
    radial = (;base=H.dv[rows],slope=C .* masses,faces=4π .* [0.;cumsum(g.wᵏ)],
        nodes=copy(g.κ),weights=copy(g.wᵏ))
    spatial = (;centres=copy(g.x),widths=copy(g.wˣ))
    diagonal = Matrix{Float64}(undef,nz,length(g.κ))
    for k in eachindex(g.κ)
        gk = C*g.κ[k]^2
        diagonal[:,k] .= view(H.dv,rows) .+ gk .* masses
        view(geo.hops,:,k) == view(H.ev,nz:2nz) &&
            isapprox(view(geo.hamiltonian,:,:,k), h0+gk*parallel; rtol=64eps(Float64)*nz*window) ||
            throw(ArgumentError("Связи или гамильтониан расходятся с открытым окном БДД"))
    end
    basis = _bdd_frame(p,s,g,geo,window,interface_count)
    x = (g.x .- phys.z₀) ./ phys.Lp
    return (;diagonal,links,hop,left,right,periods,x,basis...,radial,spatial)
end

# Для прежних опор без коэффициентов нужны оба физических конца.
# Проверяем все столбцы, включая внутренние. Ненулевой первый радиус
# без независимой диагонали при нуле не определяет проверяемую опору.
function _bdd_radial_geometry(chain,κ,wk)
    radii = _annular_faces((;κ,wᵏ=wk))
    values = chain.diagonal
    size(values,2)==length(κ)>1 || throw(DimensionMismatch("число радиусов БДД"))
    tol = 128eps(Float64)
    radial = if hasproperty(chain,:radial)
        q = chain.radial
        q.nodes==κ && q.weights==wk && length(q.faces)==length(κ)+1 &&
            iszero(first(q.faces)) && all(>(0),diff(q.faces)) &&
            maximum(abs,q.faces-radii.^2)<=tol*max(1.,last(q.faces)) ||
            throw(ArgumentError("изменены грани, узлы или веса БДД"))
        q
    else
        iszero(first(κ)) && isapprox(last(κ),last(radii);rtol=tol) ||
            throw(ArgumentError("нужны H(0), D или оба конца исходной оси БДД"))
        base = values[:,1]
        slope = (values[:,end]-base)./last(κ)^2
        (;base,slope,faces=radii.^2,nodes=κ,weights=wk)
    end
    (;base,slope) = radial
    length(base)==length(slope)==size(values,1) && all(isfinite,base) &&
        all(x->isfinite(x) && x>0,slope) && all(isfinite,values) ||
        throw(ArgumentError("неверная диагональ или поперечная масса БДД"))
    err = maximum(abs,values .- (base .+ slope .* transpose(κ.^2)))
    err<=tol*max(1.,maximum(abs,values)) ||
        throw(ArgumentError("диагонали БДД расходятся с H(0)+Dκ²"))
    return (;radial,err)
end

function _bdd_check_geometry(chain,g)
    if hasproperty(chain,:spatial)
        s = chain.spatial
        s.widths==g.wˣ && s.centres==g.x ||
            throw(ArgumentError("изменились грани пространственной сетки БДД"))
    end
    hasproperty(chain,:radial) && _bdd_radial_geometry(chain,g.κ,g.wᵏ)
    return nothing
end

"""
    linked_bdd_resample(chain, κ, wk; nodes, faces)

Пересчитать диагонали одной цепи БДД для новых радиусов `nodes` на том
же носителе. `κ,wk` относятся к входу, `faces` задаёт новые грани в κ²,
по одной ячейке на радиус. Веса равны Δ(κ²)/(4π) на один спин.
Старая цепь без `radial` должна содержать оба конца. Рама, связи и торцы
сохраняются. Для нового расчёта отдельно пересоберите ядра и опоры.
"""
function linked_bdd_resample(chain,κ,wk;nodes,faces)
    (;radial) = _bdd_radial_geometry(chain,κ,wk)
    length(faces)==length(nodes)+1 && length(nodes)>1 && iszero(first(faces)) &&
        isapprox(last(faces),last(radial.faces);rtol=128eps(Float64)) ||
        throw(ArgumentError("изменена область радиальной меры БДД"))
    q = (;radial.base,radial.slope,faces=collect(Float64,faces),
        nodes=collect(Float64,nodes),weights=diff(collect(Float64,faces))./(4π))
    diagonal = q.base .+ q.slope .* transpose(q.nodes.^2)
    result = (;chain...,diagonal,radial=q)
    _bdd_radial_geometry(result,q.nodes,q.weights)
    return result
end
