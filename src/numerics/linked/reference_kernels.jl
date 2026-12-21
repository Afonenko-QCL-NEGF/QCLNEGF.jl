function _linked_interface_probes(p, s, grids)
    x, widths = grids.x, grids.wˣ
    probes = zeros(Float64,length(p.interfaces),length(x))
    height = N.scaled_value(p.Δᴵᶠᴿ,s,:length)
    correlation = N.scaled_value(p.Λᴵᶠᴿ,s,:length)
    for (index,interface) in pairs(p.interfaces)
        z = N.scaled_value(interface,s,:length)
        jump = ustrip(u"J",RefOps._band_jump(p,interface))/s.E₀_J
        # Each interface's independent covariance contains the fourth power
        # of its probe, so absorb the jump and strength at amplitude level.
        scale = (π*(height*correlation*jump)^2)^0.25
        if z <= first(x)
            probes[index,1] = scale/sqrt(first(widths))
        elseif z >= last(x)
            probes[index,end] = scale/sqrt(last(widths))
        else
            right = searchsortedfirst(x,z)
            left = right - 1
            fraction = (z-x[left])/(x[right]-x[left])
            probes[index,left] = scale*(1-fraction)/sqrt(widths[left])
            probes[index,right] = scale*fraction/sqrt(widths[right])
        end
    end
    return probes, correlation
end

# В базисе √δ·ψ диагональная вершина отвечает интерполяции произведения
# ψ*φ на границу. Один и тот же случайный параметр действует с двух сторон.
function _local_interface_product(v,sites,widths)
    nz,r = size(v.coordinate_frame)
    size(sites,2)==length(widths)==nz && size(sites,1)>0 ||
        throw(DimensionMismatch("физические координаты вершины IFR"))
    isnothing(v.interface_products) && all(x->isfinite(x) && x>0,widths) &&
        all(isfinite,sites) && isreal(sites) && sites*v.coordinate_frame ≈ v.interface_probes ||
        throw(ArgumentError("нужны исходные зонды IFR и положительные ширины"))
    root = sqrt.(widths)
    D = (real.(sites)*root).*real.(sites)./transpose(root)
    all(isfinite,D) || throw(ArgumentError("нечисловая вершина IFR"))
    return typeof(v)(v.coordinate_frame,v.weights_k,v.acoustic,v.alloy,
        zeros(ComplexF64,0,r),v.interface_pair,v.lo_covariance,v.impurity_covariance,
        v.lo_plus,v.lo_minus,v.bose,v.la,D,
        v.impurity_model,v.impurity_debye_nm_inv,v.impurity_radial)
end

function _continuum_lo_covariance(distance, q, screening, lo_scale)
    decay = hypot(q,screening)
    # В lo_scale уже входит 1/(2π) из продольной меры.
    return (π * lo_scale / decay) .* exp.(-decay .* distance)
end

# Правило для изотропного рассеяния. Фаза от 0 до π, φ=πu^p,
# dφ/π=p u^(p-1) du. При p=2 сгущение приходится на малую передачу.
function _linked_gl_angle(n,power=2)
    n isa Int && 2<=n<=1024 && power in (1,2,3) ||
        throw(ArgumentError("неверный порядок углового правила"))
    gl = gauss_rule(n)
    u = (1 .+ gl.nodes)./2
    return (;nodes=π.*u.^power,weights=(power/2).*u.^(power-1).*gl.weights)
end

function _linked_angular_average(evaluate,k,kp,rule)
    a,b = minmax(k,kp)
    iszero(a) && return evaluate(b)
    q(j) = hypot(b-a,2sqrt(a*b)*sin(rule.nodes[j]/2))
    result = rule.weights[1] .* evaluate(q(1))
    for j in 2:length(rule.nodes)
        result .+= rule.weights[j] .* evaluate(q(j))
    end
    return result
end

function _linked_angle_rules(scattering,averaged,tolerance,angles,order)
    angles isa NamedTuple && all(k->k in (:LO,:IFR,:impurity),keys(angles)) ||
        throw(ArgumentError("неизвестный канал углового правила"))
    if !isnothing(order)
        !haskey(angles,:impurity) || throw(ArgumentError("два правила угла примеси"))
        angles = (;angles...,impurity=_linked_gl_angle(order))
    end
    for (name,rule) in pairs(angles)
        isnothing(tolerance) && getproperty(scattering,name) && !(averaged && name===:impurity) ||
            throw(ArgumentError("конфликт угла с общей адаптацией, парной мерой или каналом"))
        length(rule.nodes)==length(rule.weights)>0 &&
            all(x->isfinite(x) && 0<=x<=2π,rule.nodes) &&
            all(v->isfinite(v) && v>0,rule.weights) &&
            abs(sum(rule.weights)-1)<=512eps(Float64) ||
            throw(ArgumentError("неверные узлы или нормировка угла"))
    end
    return angles
end

"""
    linked_reference_kernels(physical, scales, grids, profiles, frame, scattering;
                             angular_tolerance=nothing, angular_depth=14,
                             longitudinal_tolerance=nothing, roughness=:gaussian,
                             lo_longitudinal=:axis, impurity_radial=:node, impurity_model=:single_2d,
                             impurity_angular_order=nothing, impurity_pair_order=nothing,
                             channel_angles=(;), ifr_vertex=:amplitude)

Build the five linked collision kernels before projection of the coordinate
fields. Momentum averaging uses the supplied uniform angular nodes or a
positive locally refined rule. Donors enter with their physical cell widths.
This path uses bulk LO phonons, fixed screened Coulomb vertices, a thermal LO
population and independent interface roughness.

При `ifr_vertex=:local_product` зонд на границе интерполирует
произведение двух огибающих. Требуется включённый IFR. В этом режиме
строки `kernel.interface_products` заданы в полной координатной сетке,
`kernel.interface_probes` пуст. Возвращаемые `interface_sites` сохраняют
исходные зонды геометрии. При `:amplitude` действует прежняя формула.

При `lo_longitudinal=:axis` интеграл по продольному импульсу фонона
использует конечную ось, опционально с уточнением. При `:continuum`
вместо этой квадратуры берётся аналитическое преобразование Фурье на
всей прямой при тех же координатах узлов. Возвращаемые ось и веса в
этом случае пусты. Правило по азимутальному углу задаётся независимо.

При `impurity_model=:single_2d` учитываются доноры текущего периода
с потенциалом exp(−q|x−d|)/(q+q_s). Для `:periodic_debye` нужны примеси
с полной ионизованной дозой. Потенциал exp(−Q|x−d−nL|)/Q использует
Q²=q²+λ², где λ задана [`linked_impurity_debye_nm_inv`](@ref).
Ковариации от всех независимых периодов n суммируются до проекции.

Для примесей `impurity_radial=:node` использует узлы исходной сетки.
При `:cell_pair` ковариация усредняется по двум кольцевым ячейкам.
Их площади определяются из накопленных радиальных весов. Функции
Грина остаются в заданных узлах, а вес исходящего кольца входит
в интеграл столкновений один раз. Остальные каналы не изменяются.
Для `:node` параметр `impurity_angular_order` включает Гаусса по φ=πu².
Для `:cell_pair` задаётся отдельно `impurity_pair_order` (по умолчанию 24).
В `channel_angles` допускаются собственные положительные угловые правила
`(;nodes,weights)` для LO, IFR и узловой примеси, нормированные на единицу.
Они несовместимы с общим адаптивным углом.
"""
function linked_reference_kernels(p, s, grids, profiles, frame, scattering;
        angular_tolerance::Union{Nothing,Real}=nothing, angular_depth::Int=14,
        longitudinal_tolerance::Union{Nothing,Real}=nothing,roughness::Symbol=:gaussian,
        lo_longitudinal::Symbol=:axis,impurity_radial::Symbol=:node,
        impurity_angular_order=nothing,impurity_pair_order=nothing,channel_angles=(;),
        ifr_vertex::Symbol=:amplitude,impurity_model=:single_2d)
    ifr_vertex===:amplitude || (ifr_vertex===:local_product && scattering.IFR) ||
        throw(ArgumentError("неверный выбор пространственной вершины IFR"))
    impurity_model===:single_2d || scattering.impurity ||
        throw(ArgumentError("для выбора модели требуется канал примесей"))
    impurity_debye_nm_inv = _impurity_screening(p,impurity_model)
    averaged = impurity_radial === :cell_pair
    impurity_radial === :node || (averaged && scattering.impurity) ||
        throw(ArgumentError("для усреднения по кольцам нужны примеси и правило :cell_pair"))
    annuli = averaged ? _annular_faces(grids) : nothing
    isnothing(impurity_pair_order) ||
        (averaged && impurity_pair_order isa Int && 16<=impurity_pair_order<=128) ||
        throw(ArgumentError("порядок парной примеси от 16 до 128 требует :cell_pair"))
    radial_rule = averaged ? gauss_rule(something(impurity_pair_order,24)) : nothing
    rules = _linked_angle_rules(scattering,averaged,angular_tolerance,
        channel_angles,impurity_angular_order)
    continuum = lo_longitudinal === :continuum
    lo_longitudinal === :axis ||
        (continuum && scattering.LO && isnothing(longitudinal_tolerance)) ||
        throw(ArgumentError("choose a finite LO axis or analytic bulk LO without a qz tolerance"))
    roughness in (:gaussian,:exponential) ||
        throw(ArgumentError("linked interface roughness must be gaussian or exponential"))
    nz,nk = length(grids.x),length(grids.κ)
    size(frame,1) == nz || throw(DimensionMismatch("linked frame and profiles differ"))
    widths = grids.wˣ
    longitudinal_diagnostic = nothing
    if !isnothing(longitudinal_tolerance)
        scattering.LO && isfinite(longitudinal_tolerance) && 0 < longitudinal_tolerance < 1 ||
            throw(ArgumentError("adaptive linked qz requires LO scattering and a tolerance in (0,1)"))
        quadrature = (;N_qz=length(grids.qᶻ))
        envelopes = (;χ=frame ./ sqrt.(widths))
        grids,longitudinal_diagnostic = N._refine_lo_longitudinal(
            p,quadrature,s,grids,envelopes,longitudinal_tolerance)
    end
    L0,E0 = s.L₀_m,s.E₀_J
    local_scale = E0^2*L0^3 .* widths
    kBT = ustrip(u"J",CODATA.kᴮₑᵥ*p.Tᴸ)
    acoustic = scattering.acoustic ?
        ustrip(u"J",p.Ξ)^2*kBT/(ustrip(u"kg/m^3",p.ρ_m)*ustrip(u"m/s",p.v_s)^2) ./ local_scale :
        zeros(nz)
    alloy = scattering.alloy ?
        ustrip(u"m^3",p.Ω₀)*ustrip(u"J",p.ΔV_alloy)^2 .* profiles.x_Al .*
            (1 .- profiles.x_Al) ./ local_scale : zeros(nz)
    probes, correlation = scattering.IFR ? _linked_interface_probes(p,s,grids) : (zeros(0,nz),0.)
    phases = !continuum && scattering.LO ? cis.(grids.x * transpose(grids.qᶻ)) : nothing
    separation = continuum ? abs.(grids.x .- transpose(grids.x)) : nothing
    e,ε0 = RefOps._electron_charge(),RefOps._epsilon_zero()
    physics = N._scaled_physics(p,s)
    phonon = ustrip(u"J",p.ħωᴸᴼ)
    lo_scale = e^2*phonon/(2ε0)*(1/p.ε_∞-1/p.ε_s)/(2π*E0^2*L0)
    (!scattering.LO || (physics.qᴸᴼ_s>0 && lo_scale>=0)) &&
        (!scattering.impurity || !isnothing(impurity_debye_nm_inv) || physics.q_s>0) ||
        throw(ArgumentError("linked Coulomb vertices need positive screening and a nonnegative polar strength"))
    donor = widths .* profiles.Nᴰ ./ L0^2
    all(>=(0),donor) || throw(ArgumentError("linked donor measure cannot be negative"))
    sites = findall(>(0),donor)
    periodic = isnothing(impurity_debye_nm_inv) ? nothing :
        _periodic_impurity_data(p,s,grids,donor,sites,impurity_debye_nm_inv)
    distances = abs.(grids.x .- transpose(grids.x[sites]))
    impurity_scale = e^2/(2ε0*p.ε_s*E0)
    lo_weights(q) = lo_scale .* grids.wᑫᶻ ./ (q^2 .+ grids.qᶻ.^2 .+ physics.qᴸᴼ_s^2)
    lo_form(coefficients) = (phases .* transpose(coefficients)) * phases'
    lo_at(q) = continuum ?
        _continuum_lo_covariance(separation,q,physics.qᴸᴼ_s,lo_scale) : lo_form(lo_weights(q))
    function impurity_at(q)
        isnothing(periodic) || return _periodic_impurity(q,periodic,distances,impurity_scale)
        factor = exp.(-q .* distances) .* transpose(sqrt.(donor[sites]))
        return (impurity_scale/(q+physics.q_s))^2 .* (factor * factor')
    end
    rough_at(q) = [roughness === :gaussian ? exp(-correlation^2*q^2/4) :
        2/(1+correlation^2*q^2)^1.5]
    lo,impurity = zeros(ComplexF64,nz,nz,nk,nk),zeros(nz,nz,nk,nk)
    ifr = zeros(nk,nk)
    errors = zeros(3,nk,nk)
    function average(evaluate, kin, kout, channel)
        k,kp = grids.κ[kin],grids.κ[kout]
        key = (:LO,:impurity,:IFR)[channel]
        haskey(rules,key) && return _linked_angular_average(evaluate,k,kp,rules[key])
        if isnothing(angular_tolerance)
            return sum(evaluate(sqrt((k-kp)^2+4k*kp*sin(φ/2)^2)) for φ in grids.φ) /
                length(grids.φ)
        end
        result = RefOps.adaptive_angular_average(evaluate,k,kp;
            relative_tolerance=angular_tolerance,maximum_depth=angular_depth)
        result.accepted || throw(ArgumentError("linked angular tolerance exhausted for channel $channel at ($kin,$kout)"))
        errors[channel,kin,kout] = errors[channel,kout,kin] = result.estimated_relative_error
        return result.value
    end
    for kout in 1:nk, kin in 1:kout
        if scattering.LO
            value = !continuum && isnothing(angular_tolerance) ?
                lo_form(average(lo_weights,kin,kout,1)) : average(lo_at,kin,kout,1)
            lo[:,:,kin,kout] .= lo[:,:,kout,kin] .= value
        end
        if scattering.impurity
            value = averaged ? _annular_impurity(impurity_at,annuli,kin,kout,radial_rule) :
                average(impurity_at,kin,kout,2)
            impurity[:,:,kin,kout] .= impurity[:,:,kout,kin] .= value
        end
        if scattering.IFR
            ifr[kin,kout] = ifr[kout,kin] = only(average(rough_at,kin,kout,3))
        end
    end
    transfer = linked_energy_transfers(grids.ε,physics.ħωᴸᴼ)
    bose = scattering.LO ? RefOps._thermal_lo_occupation(p) : 0.
    kernel = LocalCollisionKernels(frame,grids.wᵏ,acoustic,alloy,probes,ifr,lo,impurity,
        transfer.plus,transfer.minus,bose;impurity_model,impurity_debye_nm_inv,impurity_radial)
    if ifr_vertex===:local_product
        _check_linked_period(p,s,grids,nz)
        kernel = _local_interface_product(kernel,probes,grids.wˣ)
    end
    longitudinal = continuum ?
        (;axis=Float64[],weights=Float64[],diagnostic=nothing,method=:continuum) :
        (;axis=grids.qᶻ,weights=grids.wᑫᶻ,diagnostic=longitudinal_diagnostic)
    return (;kernel,interface_sites=probes,longitudinal,
        angular_relative_errors=isnothing(angular_tolerance) ? nothing : errors)
end
