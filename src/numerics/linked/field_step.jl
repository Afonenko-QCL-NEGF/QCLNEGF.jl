export linked_field_problem, linked_field_from_equilibrium, linked_field_step

# При v>0 энергия электрона убывает вправо на vE₀ за период.
# Наклон уже включён в H при построении опорной геометрии.
function _field_voltage_stride(energy,v)
    step = (last(energy)-first(energy))/(length(energy)-1)
    isfinite(v) && abs(v) < length(energy)*step ||
        throw(ArgumentError("the translated energy windows must overlap"))
    stride = round(Int,v/step)
    tol = 32eps(Float64)*maximum(abs,energy)
    abs(stride)<length(energy) && iszero(stride)==iszero(v) && abs(stride*step-v)≤tol ||
        throw(ArgumentError("bias must equal a signed integer number of energy cells"))
    return stride
end

"""
    linked_field_problem(geometry, physical, scales, grids, kernels, anchor)

Строит задачу на той же мере центров, что и `linked_equilibrium_problem`.
В гамильтониане уже должно быть приложено поле. Падение энергии электрона
за период и квант LO должны быть кратны шагу энергии. Возвращает `problem`,
`phonon_energy` в единицах E₀ и масштаб `energy_eV` в электронвольтах.
"""
function linked_field_problem(geometry, physical, scales, grids, kernels, anchor)
    base = _linked_cell_problem(geometry,physical,scales,grids,kernels,anchor)
    _field_voltage_stride(base.problem.en,base.problem.geo.voltage)
    # Для S=W†W>0 матрица B S⁻¹ B† нулевая ровно при B=Q†W₀=0.
    b = centered_basis(base.problem.geo)
    all(isfinite,b) && !all(iszero,b) ||
        throw(ArgumentError("the central coordinate projection must be finite and nonzero"))
    return base
end

"""
    linked_field_from_equilibrium(p, position_fractions, stride; phonon_energy)

Приложить поле к задаче нулевого смещения в её исходном базисе мод.
Для каждого центра ячейки передать `position_fractions = (z-z₀)/L`,
где L — длина периода. В периоде j к энергии электрона добавляется
`-stride * ΔE * (j + position_fractions)` в единицах E₀. Сдвиг задаётся
целым числом ячеек со знаком. Сохраняются шкалы, сетки, локальная
проекция и все пять операторов. Возвращается `LinkedProblem`.

Передайте `source` последнего свободного шага и `potential` Хартри
отдельно в [`linked_field_step`](@ref). Здесь нет подстановки заполнений
по Ферми или повторного добавления периодического потенциала.
"""
function linked_field_from_equilibrium(p::LinkedProblem, position_fractions, stride; phonon_energy)
    iszero(p.geo.voltage) || throw(ArgumentError("expected a zero-field problem"))
    stride isa Integer && !(stride isa Bool) && -p.ne < stride < p.ne && !iszero(stride) ||
        throw(ArgumentError("expected a nonzero signed stride with overlapping windows"))
    position_fractions isa AbstractVector{<:Real} && length(position_fractions)==p.nz ||
        throw(ArgumentError("one position per physical cell is required"))
    x = collect(Float64,position_fractions)
    all(isfinite,x) && all(>(0),diff(x)) && last(x)-first(x)<1 ||
        throw(ArgumentError("cell centers must increase within one period"))
    t = _kinetic_transfers(p,phonon_energy)
    v = Int(stride)*first(t.weights)
    _field_voltage_stride(p.en,v)==stride || throw(ArgumentError("field stride changed"))
    g = p.geo
    z = vec(x .+ transpose(g.offsets))
    bias = g.modes' * (z .* g.modes)
    h = p.h .- v .* bias
    field = _linked_problem(Val(:centers),p.en,p.we,p.wk,g.modes,p.nb,g.offsets,v,
        g.reach,h,p.hops,p.const_by_channel,p.v;
        p.spin_degeneracy,p.current_scale,p.density_scale,p.target_dimless,p.energy_scale_eV)
    all(isfinite,centered_basis(field.geo)) && !all(iszero,centered_basis(field.geo)) ||
        throw(ArgumentError("the central coordinate projection must be finite and nonzero"))
    return field
end

# Целый сдвиг исключает интерполяцию у первого пропущенного центра.
# За окном исчезает лишь кинетическая часть. Дисперсионный интеграл
# и эрмитова константа действуют и на смещённых ячейках.
function _field_plan(p,phonon,phase=0.)
    t = _kinetic_transfers(p,phonon)
    all(ishermitian,eachslice(p.const_by_channel;dims=(3,4))) ||
        throw(ArgumentError("a Hermitian causal constant is required"))
    stride = _field_voltage_stride(p.en,p.geo.voltage)
    pad = abs(stride)*last(p.geo.offsets)
    central = pad .+ (1:p.ne)
    indices = (1-pad):(p.ne+pad)
    step = first(t.weights)
    points = [i<1 ? first(p.support)+i*step :
        i>p.ne ? last(p.support)+(i-p.ne-1)*step : p.en[i] for i in indices]
    rows = [i+stride*offset for i in central, offset in p.geo.offsets]
    kinetic = sparse(central,1:p.ne,ones(p.ne),length(points),p.ne)
    if !iszero(phase)
        # Сдвигаются только аргументы. Оба крайних треугольника, вся
        # исходная опора главного значения и абсолютная константа остаются.
        points .+= phase*step
        adjacent = central .- Int(sign(phase))
        keep = findall(i->i in eachindex(points),adjacent)
        kinetic = (1-abs(phase))*kinetic +
            sparse(adjacent[keep],keep,fill(abs(phase),length(keep)),length(points),p.ne)
    end
    s = p.support
    pv = [nodal_hat_pv(x,s[j],s[j+1],s[j+2]) for x in points,j in 1:p.ne]
    plan = CausalRows(points[rows],rows,kinetic,pv)
    return (;plan,central,stride,lo=t.n)
end

function _field_hartree(geo,nz,potential)
    isnothing(potential) && return zeros(ComplexF64,size(geo.metric))
    potential isa AbstractVector{<:Real} && length(potential)==nz && all(isfinite,potential) ||
        throw(ArgumentError("expected one finite Hartree energy per central coordinate"))
    w = geo.modes
    out = w'*(repeat(Float64.(potential),length(geo.offsets)).*w)
    @views for i in eachindex(geo.block_ranges), j in i+geo.reach+1:length(geo.block_ranges)
        norm(out[geo.block_ranges[i],geo.block_ranges[j]]) ≤ 1e-12 ||
            throw(ArgumentError("periodic Hartree term exceeds declared block bandwidth"))
    end
    return out
end

include("field_continuity.jl")

function _field_ring!(occ,p,k,H,translated,rows,metric,mode_sink,cell_plan,energy=p.en)
    cells = isnothing(cell_plan) ? nothing : _cell_accumulator(p.nz)
    geo = p.geo
    ws = TailWorkspace(geo)
    profile = zeros(p.nz)
    density = similar(profile)
    current = zeros(p.nz+1)
    energy_flux = zeros(p.nz+1)
    seam = zeros(p.ne,2)
    spectral = zeros(ComplexF64,p.r,p.r)
    tmp = similar(ws.d)
    id = Matrix{ComplexF64}(I,size(ws.d))
    A = similar(ws.d)
    local_A = similar(spectral)
    minimum_psd = fill(Inf,3)
    dyson,projected,num,den = 0.,0.,0.,0.
    @views for e in 1:p.ne
        for j in eachindex(geo.offsets)
            ws.triplets[:,:,:,j] .= translated[:,:,:,rows[e,j]]
        end
        sample_node!(ws,geo,energy[e],H,p.hops[:,k],ws.triplets)
        R,L,U = (ws.mode_green[:,:,c] for c in 1:3)
        mul!(tmp,ws.d,R)
        tmp .-= id
        dyson = max(dyson,norm(tmp)/sqrt(size(tmp,1)))
        # G< = iL, G> = -iU. Множители снимаем после того, как
        # sample_node! измерил ток по реальным связям.
        L .*= -im
        U .*= im
        tmp .= im.*(ws.mode_source[:,:,3].-ws.mode_source[:,:,2])
        mul!(ws.kinetic_scratch,R,tmp)
        mul!(A,ws.kinetic_scratch,R')
        isnothing(mode_sink) || mode_sink(e,k,R,L,U,A)
        weight = p.weights[e,k]
        _thermal_density!(density,ws,geo,L)
        profile .+= weight.*density
        local_R,local_L,local_U = (ws.local_green[:,:,c] for c in 1:3)
        local_L .*= -im
        local_U .*= im
        projected += weight*real(tr(local_L))
        _thermal_local!(local_A,ws,geo,A)
        spectral .+= (p.we[e]/(2π)).*local_A
        for (c,block) in enumerate((local_L,local_U,local_A))
            c ≤ 2 && pack_hermitian!(occ[:,c,e,k],block)
            ev = eigvals(Hermitian(block))
            radius = maximum(abs,ev)
            minimum_psd[c] = min(minimum_psd[c],iszero(radius) ? 0. : first(ev)/radius)
        end
        for j in 1:p.r, i in 1:p.r
            jump = im*(local_R[i,j]-conj(local_R[j,i]))
            num += weight*abs2(local_L[i,j]+local_U[i,j]-jump)
            den += weight*abs2(jump)
        end
        isnothing(cell_plan) || _cell_observe!(cells,cell_plan,p,e,k,ws,tmp)
        for z in eachindex(current)
            J = weight*p.current_scale*ws.bond_profile[z,1]
            current[z] += J
            energy_flux[z] += p.energy_scale_eV*energy[e]*J
            z==1 && (seam[e,1] = J)
            z==length(current) && (seam[e,2] = J)
        end
    end
    return (;cells,profile,projected,current,energy_flux,seam,dyson,num,den,minimum_psd,
        spectral_error=norm(spectral-metric)/norm(metric))
end

# Новый входящий источник действует на прежней R. Повторный расчёт
# R на одном кольце позволяет обойтись без хранения всех модовых матриц.
function _field_rK_ring!(occ,p,k,H,translated,rows,central,new_in)
    geo = p.geo
    ws = TailWorkspace(geo)
    num,den = 0.,0.
    @views for e in 1:p.ne
        for j in eachindex(geo.offsets)
            row = rows[e,j]
            ws.triplets[:,:,1,j] .= translated[:,:,1,row]
            trial = ws.triplets[:,:,2,j]
            if row in central
                unpack_hermitian!(trial,new_in[:,row-first(central)+1,k])
            else
                fill!(trial,0.)
            end
        end
        assemble_sources!(ws,geo,ws.triplets;components=1:2)
        ws.d .= p.en[e].*geo.metric .- H .- ws.mode_source[:,:,1]
        R = invert_chain!(ws.mode_green[:,:,1],ws.factor,ws.d,geo)
        mul!(ws.kinetic_scratch,R,ws.mode_source[:,:,2])
        trial = ws.mode_green[:,:,2]
        mul!(trial,ws.kinetic_scratch,R')
        predicted = _thermal_local!(ws.local_green[:,:,1],ws,geo,trial)
        actual = unpack_hermitian!(ws.local_green[:,:,2],occ[:,1,e,k])
        for i in eachindex(actual)
            num += p.weights[e,k]*abs2(predicted[i]-actual[i])
            den += p.weights[e,k]*abs2(actual[i])
        end
    end
    return (;num,den)
end

# Сравниваем J_R(E) с J_L(E+v) на объединении двух окон.
# Отбрасывание непарных краёв искажало бы баланс.
function _field_balance(p,current,flux,seam,stride,used,fresh)
    l1 = 0.
    outside = 0.
    for e in min(1,1-stride):max(p.ne,p.ne-stride)
        left,right = e+stride,e
        jL = 1≤left≤p.ne ? seam[left,1] : 0.
        jR = 1≤right≤p.ne ? seam[right,2] : 0.
        d = abs(jR-jL)
        l1 += d
        if !(1≤left≤p.ne && 1≤right≤p.ne)
            outside += d
        end
    end
    field = p.geo.voltage*p.energy_scale_eV*first(current)
    diff_flux = last(flux)-first(flux)
    return (; current_spread_A_cm2=maximum(current)-minimum(current),
        seam_L1_A_cm2=l1, seam_unpaired_L1_A_cm2=outside,
        continuity_A_cm2=last(current)-first(current)-sum(used.collision_A_cm2),
        energy_continuity_W_cm2=diff_flux-sum(used.power_to_electrons_W_cm2),
        field_W_cm2=field, seam_energy_defect_W_cm2=field+diff_flux,
        field_plus_used_W_cm2=field+sum(used.power_to_electrons_W_cm2),
        field_plus_fresh_W_cm2=field+sum(fresh.power_to_electrons_W_cm2))
end

_field_ratio(records) = sqrt(sum(r.num for r in records)/max(sum(r.den for r in records),floatmin(Float64)))

"""
    linked_field_step(p, src; phonon_energy, potential=nothing, workers=Threads.nthreads(:default),
                      mode_sink=nothing, cell_balance=false, kinetic_plan=nothing,
                      la_workspace=nothing, la_audit=false)

Один несмешанный шаг на конечной цепи. Принимает независимые источники
Sⁿ и Sᵖ в формате rank² × 2 × E × k × канал. Нет резервуара η, подстановки
Ферми и коррекции числа. Опциональный `potential` задаёт только периодическую
добавку Хартри в единицах E₀ на координатах центрального периода. Падение
энергии v уже входит в H. В периоде j источники читаются при ε+jv.

По умолчанию рассеяние считается в координатах. Для пакетного применения
проекций LO и примесей к обеим компонентам передайте `LinkedKineticPlan`
через `kinetic_plan`. Входной источник и расчёт L и U остаются прежними.
Вместе с планом можно передать `la_workspace` из [`field_la_workspace`](@ref)
для проверяемой локальной БПФ неупругой LA. Тогда `report.la_guard`
записывает состояние проверки этого вызова. Для полной прямой сверки
LA задайте `la_audit=true`. Вызов без плана и рабочего места остаётся
прямым контролем всех каналов.

Возвращает `source` следующего шага, `occupation` и `report`. В отчёте
`used` относится к входному источнику, `fresh` к новому на прежних L и U.
Знак мощности положителен при притоке к электронам. Токи измерены на всех
связях центрального периода, включая оба шва. Граничный дефект отделён от
невязки баланса столкновений. Прохождение шага не означает стационарности.
Поле `min_psd_relative_L_U_A` даёт для каждого локального блока минимум
по энергиям и кольцам отношения наименьшего собственного значения
к спектральному радиусу. Для нулевого блока отношение принято равным нулю.
Нулевая центральная спектральная метрика недопустима.
При объёмной LA отчёт `la` содержит лист L и U в крайних слоях ширины
максимального целого сдвига, до умножения на частотно-зависимые вершины.
Это диагностика края окна, без оценки скорости переходов вне окна.
При `cell_balance=true` формируется `report.cell_balance` с локальными
вкладами использованного источника в А/см² и первыми моментами в Вт/см².
`unexplained` содержит разность сверх измеренной численной ошибки решения
в модах. Отнесение этой разности к проекции требует независимой проверки
гамильтониана, граней и источников.
Наблюдатель `mode_sink(e,k,R,L,U,A)` получает временные матрицы только
для чтения. При нескольких рабочих потоках вызовы могут идти одновременно.
"""
function linked_field_step(p::LinkedProblem,src::AbstractArray{Float64,5};
        phonon_energy,potential=nothing,workers::Int=Threads.nthreads(:default),mode_sink=nothing,
        cell_balance::Bool=false,kinetic_plan::Union{Nothing,LinkedKineticPlan}=nothing,
        la_workspace::Union{Nothing,_FieldLAWorkspace}=nothing,la_audit::Bool=false)
    workers>0 || throw(ArgumentError("positive worker count required"))
    if isnothing(la_workspace)
        la_audit && throw(ArgumentError("la_audit requires a field LA workspace"))
    else
        isnothing(kinetic_plan) && throw(ArgumentError("field LA workspace requires a kinetic plan"))
        la_workspace.g.la === p.v.la && workers>=la_workspace.g.cache.workers ||
            throw(ArgumentError("incompatible field LA workspace or worker count"))
    end
    size(src)==(p.r^2,2,p.ne,p.nk,length(COLLISION_CHANNELS)) ||
        throw(DimensionMismatch("source must be rank² × LG × E × k × channel"))
    all(isfinite,src) || throw(ArgumentError("nonfinite collision source"))
    # Нормированная ошибка требует ненулевой меры. Положительная
    # определённость локальной метрики при усечении мод не требуется.
    metric = spectral_completeness(p.geo)
    scale = norm(metric)
    isfinite(scale) && scale>0 ||
        throw(ArgumentError("the central spectral metric must be finite and nonzero"))
    hartree = _field_hartree(p.geo,p.nz,potential)
    (;plan,central,stride,lo) = _field_plan(p,phonon_energy)
    isnothing(kinetic_plan) || _check_kinetic_plan(kinetic_plan,p,lo)
    total = dropdims(sum(src;dims=5);dims=5)
    anchor = dropdims(sum(p.const_by_channel;dims=4);dims=4)
    cell_plan = cell_balance ? _cell_plan(p.geo) : nothing
    occ = zeros(p.r^2,2,p.ne,p.nk)
    records = Vector{NamedTuple}(undef,p.nk)
    residuals = similar(records)
    slots = min(p.nk,workers,Threads.nthreads(:default))
    N._production_worker_ranges!(p.nk,slots;nested=true) do _,first_k,last_k
        @views for k in first_k:last_k
            translated = sample_packed_ring(plan,total[:,:,:,k],anchor[:,:,k];compact=true)
            records[k] = _field_ring!(occ,p,k,p.h[:,:,k]+hartree,translated,plan.rows,metric,mode_sink,cell_plan)
        end
    end
    new = similar(src)
    if isnothing(kinetic_plan)
        scatter_packed!(new,occ,p.v;workers,tile=p.ne)
    elseif !isnothing(la_workspace)
        scatter_linked_kinetics!(new,occ,p,kinetic_plan,la_workspace;workers,audit=la_audit)
    else
        _scatter_kinetic_pair!(new,occ,p.v,kinetic_plan.vertices,lo;workers)
    end
    new_in = dropdims(sum(view(new,:,1,:,:,:);dims=4);dims=4)
    N._production_worker_ranges!(p.nk,slots;nested=true) do _,first_k,last_k
        @views for k in first_k:last_k
            translated = sample_packed_ring(plan,total[:,:,:,k],anchor[:,:,k];compact=true)
            residuals[k] = _field_rK_ring!(occ,p,k,p.h[:,:,k]+hartree,translated,plan.rows,central,new_in)
        end
    end
    used = _linked_moments(p,src,occ,nothing,workers)
    fresh = _linked_moments(p,new,occ,nothing,workers)
    profile = sum(record.profile for record in records)
    current = sum(record.current for record in records)
    flux = sum(record.energy_flux for record in records)
    seam = sum(record.seam for record in records)
    balance = _field_balance(p,current,flux,seam,stride,used,fresh)
    report = (; voltage_cells=stride,lo_cells=lo,profile,raw_sheet_cm2=sum(profile)*p.density_scale,
        projected_sheet_cm2=sum(r.projected for r in records)*p.density_scale,
        r_number=abs(sum(profile)/p.target_dimless-1),r_K=_field_ratio(residuals),
        r_identity=_field_ratio(records),r_dyson=maximum(r.dyson for r in records),
        r_sigma_R_L_U=packed_source_residual(src,new,p,view(plan.pv,central,:);workers),
        spectral_error_by_ring=[r.spectral_error for r in records],
        min_psd_relative_L_U_A=reduce((a,b)->min.(a,b),(r.minimum_psd for r in records)),
        current_A_cm2=current,energy_flux_W_cm2=flux,seam_bins_A_cm2=seam,
        used,fresh,balance,edge=lo_edge_kinetic(p,occ),la=_field_la_report(p,occ))
    cell_balance && (report = merge(report,(;cell_balance=_cell_report(records))))
    if !isnothing(la_workspace)
        (;calls,audits,disabled,last) = la_workspace
        report = merge(report,(;la_guard=(;calls,audits,disabled,last)))
    end
    return (;source=new,occupation=occ,report)
end

# На границе между периодами сдвигается весь локальный источник.
# Положительные и отрицательные u_m работают в одном локальном окне.
function _check_la_cells(v,E,we,wk,voltage,support,E0)
    la = v.la
    nz,nk,ne = size(la.frame,1),length(wk),length(E)
    _,_,_,T,EJ,_,phonon = la.physical
    close(a,b) = isapprox(a,b;rtol=64eps(Float64))
    la.energy==E && la.weights_k==wk==v.weights_k && la.frame==v.coordinate_frame &&
        all(iszero,v.acoustic) && all(w->close(w,la.step),we) &&
        support==tapered_support(E) ||
        throw(ArgumentError("LA requires unchanged equal cells, weights, frame and no elastic duplicate"))
    expected_kT = ustrip(u"J",CODATA.kᴮ*(T*u"K"))/EJ
    close(ustrip(u"J",E0*u"eV"),EJ) && close(la.kT,expected_kT) ||
        throw(ArgumentError("inconsistent LA thermal or energy scale"))
    t = _thermal_transfers(E,phonon/EJ)
    t.n==la.stride && close(first(t.weights),la.step) &&
        t.plus==v.lo_plus && t.minus==v.lo_minus ||
        throw(ArgumentError("incompatible LO and LA grids"))
    _field_voltage_stride(E,voltage)
    shifts = ceil(Int,la.cutoff/la.step)
    length(la.sites)==length(la.widths)==nz && length(la.radii)==nk && 0<shifts<ne &&
        length(la.emission)==length(la.absorption)==shifts+1 &&
        size(la.covariance)==(nz,nz,shifts+1,nk*(nk+1)÷2) ||
        throw(ArgumentError("invalid LA covariance grid"))
    # Проверяем числа Бозе каждой дискретной пары до обращения к матрицам.
    a,b = _la_bose((;step=la.step,kT=la.kT,shifts))
    all(close.(a,la.emission)) && all(close.(b,la.absorption)) ||
        throw(ArgumentError("LA weights disagree with the stationary acoustic bath"))
    return nothing
end

function _field_la_report(p,occ)
    la = p.v.la
    isnothing(la) && return nothing
    m = length(la.emission)-1
    edge(region) = [p.density_scale*sum(p.weights[e,k]*sum(view(occ,1:p.r,c,e,k))
        for k in 1:p.nk, e in region) for c in 1:2]
    return (;stationary_lattice_K=la.physical[4],cutoff_meV=1000p.energy_scale_eV*la.cutoff,
        max_shift=m,lower_L_U_cm2=edge(1:m),upper_L_U_cm2=edge(p.ne-m+1:p.ne))
end
