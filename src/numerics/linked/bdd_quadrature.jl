# Нулевой момент виртуального хвоста после проекции внешних концов.
# Слагаемые I, QQᵀ и I−QQᵀ подставляются в промежуточную линию отдельно.
function _bdd_intermediate_moment(Q,vertices,scale)
    projected = vertices*Q
    residual = vertices-projected*Q'
    block(V) = projected'*(reshape(scale.*vec(sum(abs2,V;dims=2)),:,1).*projected)
    full,kept,tail = block(vertices),block(projected),block(residual)
    den = max(norm(full),floatmin(Float64))
    return (;full=norm(full),kept=norm(kept),discarded=norm(tail),
        relative=norm(tail)/den,closure=norm(full-kept-tail)/den)
end

function _bdd_product_moment(Q,D)
    r = size(Q,2)
    full,kept,tail = ntuple(_->zeros(r,r),3)
    for d in eachrow(D)
        B = d.*Q
        projected = Q'*B
        residual = B-Q*projected
        full .+= B'*B
        kept .+= projected'*projected
        tail .+= residual'*residual
    end
    den = max(norm(full),floatmin(Float64))
    return (;full=norm(full),kept=norm(kept),discarded=norm(tail),
        relative=norm(tail)/den,closure=norm(full-kept-tail)/den)
end

# Проверка действия именно тех пространственных блоков, которые получит
# _matsubara_scattering. Независимый расчёт использует исходные вершины
# и явные полные матрицы периода. У всех групп одна пробная матрица,
# поэтому ошибку частотного переноса проверяем отдельно.
function _bdd_quadrature_action(p,s,g,profiles,thermal,sites,grid)
    problem = thermal.problem
    (;phonon_energy,thermal_energy) = thermal
    v = problem.v
    la = v.la
    op = _matsubara_scattering(problem,phonon_energy,thermal_energy;grid)
    Q = op.frame
    product = !isnothing(v.interface_products)
    # Отдельная плотная опора. Не использовать собранное DᵀD при проверке.
    diagonal = [Diagonal((sum(a.*sqrt.(g.wˣ))).*a./sqrt.(g.wˣ)) for a in eachrow(sites)]
    nz,r = size(Q)
    nk = length(g.κ)
    op.wk==v.weights_k==la.weights_k==g.wᵏ && la.radii==g.κ &&
        op.shifts==[la.step.*(0:length(la.emission)-1);phonon_energy] &&
        v.lo_plus==transpose(v.lo_minus) ||
        throw(ArgumentError("не совпали веса, прямые или сопряжённые переходы"))
    # Для всех k проверяется действие на положительный блок ранга один.
    x = [sin(i*j+1.) for i in 1:r,j in 1:nk]
    for u in eachcol(x)
        normalize!(u)
    end
    X = reshape([x[i,k]*x[j,k] for i in 1:r,j in 1:r,k in 1:nk],r,r,nk)
    W = _matsubara_scratch(op,1)
    S = zeros(ComplexF64,r,r,1,nk,5)
    _matsubara_static!(S,W,op,X,1,1)
    groups = length(la.emission)
    for m in 2:groups
        _matsubara_shell!(S,W,op,op.covariance,m,1,1,2)
    end
    _matsubara_shell!(S,W,op,op.covariance,groups+1,1,1,1)

    # Контроль размерного множителя сплава и ширины каждой ячейки.
    amplitude = ustrip(u"m^3",p.Ω₀)/s.L₀_m^3*(ustrip(u"J",p.ΔV_alloy)/s.E₀_J)^2
    alloy = amplitude.*profiles.x_Al.*(1 .- profiles.x_Al)./g.wˣ
    isapprox(op.alloy,alloy;rtol=256eps(Float64)) ||
        throw(ArgumentError("нарушена пространственная мера сплава"))
    err = zeros(5)
    for ko in 1:nk
        expected = zeros(nz,nz,5)
        for ki in 1:nk
            ψ = Q*view(x,:,ki)
            M = g.wᵏ[ki]*(ψ*ψ')
            pair = _la_pair(ki,ko)
            @views begin
                expected[:,:,1] .+= (1+2v.bose) .* real.(v.lo_covariance[:,:,ki,ko]) .* M
                for m in 1:groups
                    expected[:,:,2] .+= (la.emission[m]+la.absorption[m]) .*
                        la.covariance[:,:,m,pair] .* M
                end
                expected[:,:,3] .+= v.impurity_covariance[:,:,ki,ko] .* M
                # Каждый интерфейс вносит отдельное произведение.
                # Суммирование амплитуд разных интерфейсов недопустимо.
                if product
                    for V in diagonal
                        expected[:,:,4] .+= v.interface_pair[ki,ko].*(V*M*V)
                    end
                else
                    for a in eachrow(sites)
                        expected[:,:,4] .+= (v.interface_pair[ki,ko]*dot(a,M,a)) .* a .* transpose(a)
                    end
                end
                for i in 1:nz
                    expected[i,i,5] += alloy[i]*M[i,i]
                end
            end
        end
        for c in 1:5
            projected = Q'*view(expected,:,:,c)*Q
            actual = view(S,:,:,1,ko,c)
            err[c] = max(err[c],norm(projected-actual)/max(norm(projected),floatmin(Float64)))
        end
    end
    # Нулевой момент потерянной части. Это диагностика полноты рамы,
    # не интеграл по энергиям виртуальных состояний.
    probes = sites*Q
    discarded = sites-probes*Q'
    loss = [norm(view(discarded,i,:))/max(norm(view(sites,i,:)),floatmin(Float64))
        for i in axes(sites,1)]
    leverage = vec(sum(abs2,Q;dims=2))
    spatial_loss = sum(alloy.*(1 .- leverage))/max(sum(alloy),floatmin(Float64))
    projection = if product
        # В локальном варианте проверять сами вершины, включая опору каждой строки.
        D = reduce(vcat,[transpose(V.diag) for V in diagonal])
        loss = [norm(V*Q-Q*(Q'*(V*Q)))/max(norm(V*Q),floatmin(Float64)) for V in diagonal]
        norm(v.interface_products-D)/max(norm(D),floatmin(Float64))
    else
        norm(op.probes-probes)/max(norm(probes),floatmin(Float64))
    end
    detailed = maximum(abs,la.absorption .- la.emission.*exp.(-la.step.*(0:groups-1)./la.kT))
    ifr_moment = product ? _bdd_product_moment(Q,v.interface_products) :
        _bdd_intermediate_moment(Q,sites,ones(size(sites,1)))
    alloy_moment = _bdd_intermediate_moment(Q,Matrix{Float64}(I,nz,nz),alloy)
    passed = maximum(err)<=1.e-10 && projection<=1.e-12 && detailed<=1.e-12 &&
        max(ifr_moment.closure,alloy_moment.closure)<=1.e-12
    return (;passed,relative=NamedTuple{COLLISION_CHANNELS}(Tuple(err)),
        frame_rank=r,interface_projection=projection,interface_discarded=loss,
        alloy_discarded=spatial_loss,alloy_spatial_weights=alloy,leverage,ifr_moment,alloy_moment,
        acoustic_balance=detailed,lo_stride=la.stride,lo_reciprocal=true,
        shifts=op.shifts,frequencies=op.transfer.indices,transfer=op.transfer.check)
end

function _bdd_quadrature_report(g,plan,static,acoustic,action)
    (;primary,angles,tail,order_check,alternate,comparison_order) = static.result
    (;la,gl,phase) = acoustic.result
    applied = (;static.orders...,acoustic.orders...,phase_limit=phase)
    controls = (;static.checks...,acoustic.checks...)
    paired = plan.options.impurity_radial===:cell_pair
    impurity = paired ? (;method=:cell_pair,faces=_annular_faces(g),
        rule=gauss_rule(applied.impurity),panels=:tangencies_and_endpoints) :
        (;method=:gauss_squared,_linked_gl_angle(applied.impurity)...)
    v = primary.kernel
    v.impurity_model===get(plan.options,:impurity_model,:single_2d) &&
        v.impurity_debye_nm_inv===get(plan.axes,:impurity_debye_nm_inv,nothing) &&
        v.impurity_radial===plan.options.impurity_radial ||
        throw(ArgumentError("фактическая модель примесей отличается от плана"))
    impurity = _impurity_axis(impurity,v.impurity_model,v.impurity_debye_nm_inv)
    n = la.nangle
    groups = (;angle_nodes=[π*(j-.5)/n for j in 1:n],angle_weights=fill(inv(n),n),
        order=la.order,phase_limit=phase,rule=gl,panels=:hat_phase_and_bend,
        zero_radius_angles=1,cap=la.cutoff,step=la.step,vertex=la.vertex,
        emission=la.emission,absorption=la.absorption)
    axes = (;lo_angle=angles.LO,ifr=angles.IFR,impurity,la=groups,
        alloy=(;method=:local_width,weights=copy(g.wˣ),control=:full_matrix),
        lo_longitudinal=primary.longitudinal,radial=copy(g.κ),
        weights=copy(g.wᵏ),measure=:k_dk_over_2pi)
    failed = [key for key in keys(controls) if !controls[key].passed]
    accepted = static.accepted && acoustic.accepted && action.passed
    reason = !action.passed ? :operator : accepted ? :tolerance : :budget
    return (;accepted,reason,failed,applied,plan,axes,errors=controls,
        static=static.history,acoustic=acoustic.history,lo_continuum_difference=tail,
        impurity=(;comparison_order,order_check,alternate),matsubara=action)
end

"""
    linked_bdd_quadrature(p,s,g,profiles,geo,base,plan)
    linked_bdd_quadrature(p,s,g,profiles,geo,base; kwargs...)

Собрать и независимо проверить пять каналов в раме `geo.local_frame`
перед тепловым решением и передачей в поле. Параметры передаются
в [`linked_bdd_quadrature_plan`](@ref). Используйте возвращённую `thermal`
вместе с той же цепью. При `accepted=false` результат диагностический.
При нехватке памяти `thermal` и `kernel` отсутствуют. Исчерпание
порядка или глубины сохраняет последнюю сборку и её ошибки.

В `report` находятся итоговые оси, история оценок по парам и сдвигам,
потери проекции и проверка действия оператора Мацубары. У конечной оси
LO отличие от интеграла на всей прямой приводится отдельно.
"""
function linked_bdd_quadrature(p,s,g,profiles,geo,base,plan)
    rank = size(geo.local_frame,2)
    canonical = linked_bdd_quadrature_plan(p,s,g,base;
        cutoff=plan.cutoff_meV*u"meV",plan.options...)
    canonical==plan && rank==plan.rank ||
        throw(ArgumentError("план не соответствует входу квадратуры БДД"))
    if !plan.fits
        report = (;accepted=false,reason=:memory,plan)
        return (;report.accepted,report.reason,report,kernel=nothing,thermal=nothing,
            longitudinal=nothing,interface_sites=nothing)
    end
    frame = geo.local_frame
    static = _bdd_static_rules(p,s,g,profiles,frame,base,plan)
    acoustic = _bdd_la_rules(p,s,g,frame,plan)
    primary = static.result.primary
    kernel = with_inelastic_la(primary.kernel,acoustic.result.la)
    anchor = zeros(ComplexF64,rank,rank,plan.nk,5)
    thermal = linked_equilibrium_problem(geo,p,s,g,kernel,anchor)
    action = _bdd_quadrature_action(p,s,g,profiles,thermal,primary.interface_sites,
        plan.options.grid)
    report = _bdd_quadrature_report(g,plan,static,acoustic,action)
    return (;report.accepted,report.reason,report,kernel=thermal.problem.v,thermal,
        primary.longitudinal,primary.interface_sites)
end

function linked_bdd_quadrature(p,s,g,profiles,geo,base;kwargs...)
    plan = linked_bdd_quadrature_plan(p,s,g,base;rank=size(geo.local_frame,2),kwargs...)
    return linked_bdd_quadrature(p,s,g,profiles,geo,base,plan)
end
