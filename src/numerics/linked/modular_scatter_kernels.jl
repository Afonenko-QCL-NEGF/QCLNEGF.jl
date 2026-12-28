function _modular_la_rule(p,s,g,axes,mode;cutoff=19u"meV",vertex::Symbol=:cell,
        order::Int=16,nangle::Int=32,phase_limit::Real=8.,workers::Int=1)
    vertex in (:cell,:point) && 2<=order<=128 && nangle>0 && workers>0 &&
        isfinite(phase_limit) && phase_limit>0 ||
        throw(ArgumentError("неверная вершина LA, квадратура или число работников"))
    a = _la_parameters(p,s,axes.step,cutoff)
    mode.la===:elastic_cutoff || a.shifts<axes.ne ||
        throw(ArgumentError("отсечка LA выходит за полосу энергий"))
    rule = gauss_rule(order)
    widths = vertex===:point ? nothing : g.wˣ
    function shell!(block,Y,i,j,m)
        _la_shell!(block,Y,g.x,widths,g.κ[i],g.κ[j],m,a,rule,nangle,phase_limit)
    end
    return (;a,workers=min(workers,Threads.nthreads(:default),_modular_pairs(length(mode.other.blocks))),shell!)
end

function _modular_la_rule(la::InelasticLA,axes)
    nsh = length(la.emission)
    la.weights_k==axes.wk && la.step==axes.step && 1<nsh<=axes.ne &&
        size(la.covariance)==(axes.nz,axes.nz,nsh,_modular_pairs(axes.nk)) ||
        throw(ArgumentError("несовместимые сетки или мера исходной LA"))
    a = (;step=axes.step,kT=axes.kT,shifts=nsh-1)
    emission,absorption = _la_bose(a)
    emission==la.emission && absorption==la.absorption ||
        throw(ArgumentError("нарушены взаимные тепловые множители LA"))
    function shell!(block,Y,i,j,m)
        _matsubara_covariance!(block,view(la.covariance,:,:,m+1,_la_pair(i,j)),1.)
    end
    return (;a,workers=1,shell!)
end

# Упругий предел складывает оболочки с разбиением единицы до множителей
# Бозе. В нормировку каждой оболочки уже входит Xi² kBT/(ρ v_s²).
function _modular_la(axes,mode,rule)
    rings = mode.other
    active = mode.la===:inelastic_paired
    a = rule.a
    factors = if active
        emission,absorption = _la_bose(a)
        (;shifts=collect(0:a.shifts),emission,absorption)
    else
        (;)
    end
    term = _modular_term(:acoustic,rings,axes.nz,mode.diagonal;factors...)
    opened = zeros(Int,length(term.shifts),rule.workers)
    N._production_worker_ranges!(size(term.covariance,4),rule.workers;nested=true) do slot,lo,hi
        block = Matrix{Float64}(undef,axes.nz,axes.nz)
        Y = Matrix{Float64}(undef,axes.nz,256)
        absent = zeros(Int,length(term.shifts))
        for pair in lo:hi
            fill!(absent,0)
            g,h = _la_sites(pair)
            for j in rings.blocks[h], i in rings.blocks[g]
                i<=j || continue
                _,α = _modular_weight(rings,i,j)
                any_shell = false
                for m in 0:a.shifts
                    rule.shell!(block,Y,i,j,m)
                    if iszero(block)
                        active && (absent[m+1] += 1)
                        continue
                    end
                    any_shell = true
                    dest = view(term.covariance,:,:,active ? m+1 : 1,pair)
                    _modular_add!(dest,block,α)
                end
                !active && !any_shell && (absent[1] += 1)
            end
            for r in eachindex(absent)
                if !iszero(view(term.covariance,:,:,r,pair))
                    opened[r,slot] += absent[r]
                end
            end
        end
    end
    return term,vec(sum(opened;dims=2))
end

function _modular_interface(axes,mode,source)
    (;ifr,interface,spatial) = source
    size(ifr)==(axes.nk,axes.nk) && issymmetric(ifr) && all(t->isfinite(t) && t>=0,ifr) ||
        throw(ArgumentError("требуется взаимная неотрицательная мера IFR"))
    if interface===:local_product
        size(spatial)==(axes.nz,axes.nz) || throw(DimensionMismatch("пространственная IFR"))
        block = zeros(axes.nz,axes.nz)
        _matsubara_covariance!(block,spatial,1.)
        term = _modular_term(:IFR,mode.other,axes.nz,mode.diagonal)
    elseif interface===:amplitude && !mode.diagonal
        size(spatial,2)==axes.nz && all(isfinite,spatial) ||
            throw(ArgumentError("нужны физические зонды IFR"))
        block = ones(1,1)
        term = _modular_term(:IFR,mode.other,1,true;probes=spatial)
    else
        throw(ArgumentError("для диагонали IFR нужны локальные произведения"))
    end
    weights = zeros(size(term.covariance,4))
    for j in 1:axes.nk, i in 1:j
        pair,α = _modular_weight(mode.other,i,j)
        weights[pair] += α*ifr[i,j]
    end
    for pair in eachindex(weights)
        _modular_add!(view(term.covariance,:,:,1,pair),block,weights[pair])
    end
    return term
end

function _modular_assemble(reference,axes,mode,bose,rule,max_bytes)
    _modular_budget(axes,mode,isnothing(rule) ? 0 : rule.a.shifts+1,
        isnothing(rule) ? 0 : rule.workers,max_bytes)
    mode.lo && !(isfinite(bose) && bose>=0) &&
        throw(ArgumentError("неверное заполнение LO"))
    lo = mode.lo ? _modular_term(:LO,mode.lr,axes.nz,mode.diagonal;
        shifts=[axes.stride],emission=[1+bose],absorption=[bose]) : nothing
    imp = mode.impurity ? _modular_term(:impurity,mode.ir,axes.nz,mode.diagonal) : nothing
    block = mode.lo || mode.impurity ? zeros(axes.nz,axes.nz) : nothing
    function consume(channel,i,j,value)
        term = channel===:LO ? lo : imp
        pair,α = _modular_weight(term.rings,i,j)
        _matsubara_covariance!(block,value,1.)
        _modular_add!(view(term.covariance,:,:,1,pair),block,α)
    end
    source = mode.lo || mode.impurity || mode.ifr || mode.alloy ? reference(consume) : nothing
    terms = _ModularTerm[]
    mode.lo && push!(terms,lo)
    opened = Int[]
    if !isnothing(rule)
        la,opened = _modular_la(axes,mode,rule)
        push!(terms,la)
    end
    mode.impurity && push!(terms,imp)
    mode.ifr && push!(terms,_modular_interface(axes,mode,source))
    if mode.alloy
        length(source.alloy)==axes.nz && all(x->isfinite(x) && x>=0,source.alloy) ||
            throw(ArgumentError("нужна неотрицательная локальная ковариация сплава"))
        alloy = _modular_term(:alloy,_ModularRings(axes.wk,1),axes.nz,true)
        alloy.covariance[:,1,1,1] .= source.alloy
        push!(terms,alloy)
    end
    shifts = Int[]
    for t in terms
        all(isfinite,t.covariance) && all(isfinite,t.emission) && all(isfinite,t.absorption) ||
            throw(ArgumentError("неконечное ядро $(t.channel)"))
        for (r,m) in enumerate(t.shifts)
            iszero(view(t.covariance,:,:,r,:)) || push!(shifts,m)
        end
    end
    channels = Tuple(t.channel for t in terms)
    return LinkedModularKernels(axes.nz,axes.ne,axes.nk,axes.x,axes.widths,axes.radii,
        axes.en,axes.wk,axes.kT,axes.step,axes.stride,channels,sort!(unique!(shifts)),
        mode.la,mode.covariance,length(mode.lr.blocks),length(mode.other.blocks),opened,terms)
end

"""
    linked_modular_kernels(p,s,grids,profiles; max_bytes, lo=true, la=:inelastic_paired,
        impurity=true, alloy=true, ifr=true, covariance=:full,
        lo_groups=length(grids.κ), other_groups=length(grids.κ), impurity_groups=other_groups,
        la_options=(;), reference_options=(;))
    linked_modular_kernels(v::LocalCollisionKernels; max_bytes, ...)

Собрать только выбранные механизмы на равномерной энергетической сетке.
У LO сдвиг должен быть целым. Модели LA — `:elastic_cutoff`,
`:inelastic_paired` или `:off`. Диагональ `:diagonal` берётся в исходных
ячейках до проекции. Для `:full` сохраняются пространственные корреляции.
В `la_options` можно задать отсечку, вершину и квадратуру как у
`linked_inelastic_la`. В `reference_options` действуют параметры
`linked_reference_kernels`, кроме адаптации продольной оси по раме.
При включённой IFR по умолчанию используются локальные произведения.
Группировка `impurity_groups` действует только на примесь, после интеграла
по переданному импульсу. Физические входные веса остаются в свёртке.

Второй метод берёт ранее собранные ядра с присоединённой неупругой LA,
до группировки. Он предназначен для сравнения на том же входе.
`max_bytes` ограничивает основные массивы ядер и рабочие матрицы сборки.
"""
function linked_modular_kernels(p,s,g,profiles;max_bytes::Integer,lo::Bool=true,
        la::Symbol=:inelastic_paired,impurity::Bool=true,alloy::Bool=true,ifr::Bool=true,
        covariance::Symbol=:full,lo_groups::Int=length(g.κ),other_groups::Int=length(g.κ),
        impurity_groups::Int=other_groups,la_options::NamedTuple=(;),reference_options::NamedTuple=(;))
    _check_linked_period(p,s,g,length(g.x))
    kT = ustrip(u"J",CODATA.kᴮ*p.Tᴸ)/s.E₀_J
    phonon = lo ? N.scaled_value(p.ħωᴸᴼ,s,:energy) : nothing
    axes = _modular_axes(g.x,g.wˣ,g.κ,g.ε,g.wᵏ,kT,phonon)
    mode = _modular_modes(axes,lo,la,impurity,alloy,ifr,covariance,lo_groups,other_groups,impurity_groups)
    rule = la===:off ? nothing : _modular_la_rule(p,s,g,axes,mode;la_options...)
    bose = lo ? RefOps._thermal_lo_occupation(p) : 0.
    function reference(consume)
        mask = (;LO=lo,acoustic=false,impurity,IFR=ifr,alloy)
        options = merge((;interface=ifr ? :local_product : :amplitude),reference_options)
        data = _linked_reference_channels(consume,p,s,g,profiles,nothing,mask;options...)
        spatial = if !ifr
            nothing
        elseif data.interface===:local_product
            isempty(data.probes) ? zeros(axes.nz,axes.nz) :
                _field_interface_covariance(data.probes,g.wˣ)
        else
            data.probes
        end
        return (;data.ifr,data.alloy,data.interface,spatial)
    end
    return _modular_assemble(reference,axes,mode,bose,rule,max_bytes)
end

function linked_modular_kernels(v::LocalCollisionKernels;max_bytes::Integer,lo::Bool=true,
        la::Symbol=:inelastic_paired,impurity::Bool=true,alloy::Bool=true,ifr::Bool=true,
        covariance::Symbol=:full,lo_groups::Int=length(v.weights_k),other_groups::Int=length(v.weights_k),
        impurity_groups::Int=other_groups)
    raw = v.la
    !isnothing(raw) && iszero(v.radial_groups) && !v.reduced && iszero(v.acoustic) &&
        raw.weights_k==v.weights_k && raw.frame==v.coordinate_frame ||
        throw(ArgumentError("нужны исходные ядра на общей сетке с парной LA"))
    phonon = lo ? raw.stride*raw.step : nothing
    axes = _modular_axes(raw.sites,raw.widths,raw.radii,raw.energy,v.weights_k,raw.kT,phonon)
    mode = _modular_modes(axes,lo,la,impurity,alloy,ifr,covariance,lo_groups,other_groups,impurity_groups)
    if lo
        transfer = _thermal_transfers(axes.en,phonon)
        v.lo_plus==transfer.plus && v.lo_minus==transfer.minus ||
            throw(ArgumentError("нужна точная обратная пара LO"))
    end
    rule = la===:off ? nothing : _modular_la_rule(raw,axes)
    function reference(consume)
        for (active,channel,C) in ((lo,:LO,v.lo_covariance),(impurity,:impurity,v.impurity_covariance))
            active || continue
            for j in 1:axes.nk, i in 1:j
                value = view(C,:,:,i,j)
                value==view(C,:,:,j,i) || throw(ArgumentError("нарушена взаимность $channel"))
                consume(channel,i,j,value)
            end
        end
        spatial = v.interface_covariance
        if ifr && v.interface===:amplitude
            Q = v.coordinate_frame
            size(Q,1)==size(Q,2) ||
                throw(ArgumentError("нельзя восстановить физические зонды IFR по неполной раме"))
            sites = v.interface_probes*Q'
            norm(imag.(sites))<=1e-10*norm(sites) ||
                throw(ArgumentError("нужны вещественные физические зонды IFR"))
            spatial = real.(sites)
        end
        return (;ifr=v.interface_pair,v.alloy,v.interface,spatial)
    end
    return _modular_assemble(reference,axes,mode,v.bose,rule,max_bytes)
end
