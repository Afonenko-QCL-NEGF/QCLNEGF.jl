export linked_bdd_axes, linked_bdd_window

# Все координаты относятся к E_ref. В плане сдвиг окна неизвестен,
# пока не получено μ. Номера частот и запас от μ не зависят.
"""
    linked_bdd_axes(p, s, g; grid, cutoff, order, nangle, phase_limit,
                    vertex, longitudinal, impurity, periods, stride,
                    impurity_model=:single_2d)

Параметры осей БДД без решения стационарной задачи. Энергии в E₀,
импульсы в 1/L₀. Радиальные веса включают 1/(2π), угловые нормированы
на единицу. Для LA возвращается правило построения положительных панелей
по каждой неупорядоченной паре и сдвигу. Для `:periodic_debye`
`impurity.debye_nm_inv` содержит размерную обратную длину Дебая в нм⁻¹.
"""
function linked_bdd_axes(p,s,g;grid,cutoff,order,nangle,phase_limit,vertex,
        longitudinal,impurity,periods,stride,impurity_model=:single_2d)
    screening = _impurity_screening(p,impurity_model)
    isnothing(screening) || _check_linked_period(p,s,g,length(g.x))
    Ω = N.scaled_value(p.ħωᴸᴼ,s,:energy)
    step,lo = _thermal_spacing(g.ε,Ω)
    a = _la_parameters(p,s,step,cutoff)
    longitudinal in (:axis,:continuum) && impurity in (:node,:cell_pair) &&
        vertex in (:cell,:point) && order isa Int && 2<=order<=128 &&
        nangle isa Int && nangle>0 && isfinite(phase_limit) && phase_limit>0 &&
        periods isa Int && isodd(periods) && periods>=3 && stride isa Int ||
        throw(ArgumentError("неверная схема осей БДД"))
    contour = linked_contour_grid(lo,Ω,a.kT)
    abs(big(stride))*contour.stride<contour.length ||
        throw(ArgumentError("нет перекрытия соседних периодов"))
    shift = stride*contour.stride
    indices = _matsubara_grid(grid,false).indices
    imaginary = (;grid,indices,omega=a.kT .* ((2. .* indices .+ 1) .* π),
        control_indices=_matsubara_control_indices(indices),weights=:moment)
    radial = (;nodes=copy(g.κ),weights=copy(g.wᵏ),measure=:k_dk_over_2pi)
    angular = (;nodes=copy(g.φ),weights=fill(inv(length(g.φ)),length(g.φ)))
    qz = longitudinal===:axis ? (;method=:axis,nodes=copy(g.qᶻ),weights=copy(g.wᑫᶻ)) :
        (;method=:continuum)
    la = (;vertex,order,nangle,phase_limit,cap=a.cap,qmax=a.qmax,hv=a.hv,
        shifts=collect(0:a.shifts),step,gauss=gauss_rule(order),
        angle_start=π/(2nangle),angle_step=π/nangle,angle_weight=1/nangle,
        zero_radius_angles=1,sides=2,panels=:hat_phase_and_bend)
    rule = (;method=impurity,order=impurity===:cell_pair ? 24 : nothing)
    axes = (;origin=:E_ref,energy_unit=:E0,wavenumber_unit=:inverse_L0,
        energy=(;nodes=copy(g.ε),grid_weights=copy(g.wᴱ),cell_weights=fill(step,length(g.ε)),
            lo_steps=lo,phonon_energy=Ω),k=radial,k_prime=deepcopy(radial),angular,qz,la,
        impurity=_impurity_axis(rule,impurity_model,screening),
        imaginary,kT=a.kT,contour,periods,shift,voltage=shift*contour.step,
        boundary=:paired_collisions,anchor=:floor_mu_over_phonon)
    return axes
end

function _bdd_line(rule)
    (;first,length,step,phase,pad,y) = rule
    node(j) = (j+phase)*step
    nodes = [node(j) for j in first:first+length-1]
    edges = [(j+phase-.5)*step for j in first:first+length]
    return (;rule,nodes,edges,height=y*step,weights=fill(step,length),
        left=[node(j) for j in first-pad:first-1],
        right=[node(j) for j in first+length:first+length+pad-1])
end

"""
    linked_bdd_window(contour, Ω, μ; periods, stride)

Обе контрольные линии, вещественное окно, запас для сдвигов и отдельная
линия проверки массы. Параметр stride задан в шагах исходной сетки.
"""
function linked_bdd_window(contour,Ω,μ;periods,stride)
    isfinite(μ) && isfinite(Ω) && Ω>0 && periods isa Int && periods>=3 &&
        isodd(periods) && stride isa Int && abs(big(stride))*contour.stride<contour.length ||
        throw(ArgumentError("неверный вход окна БДД"))
    shift = Base.checked_mul(stride,contour.stride)
    rules = [_contour_rule(contour,μ,Ω,i) for i in 1:2]
    mass,head = _field_mass_rule((;rule=rules[1],chain=(;periods),w=(;stride=shift)))
    return (;mu=μ,shift,working=_bdd_line((;rules[1]...,y=0.)),
        lines=_bdd_line.(rules),mass=_bdd_line(mass),guard=head.guard)
end
