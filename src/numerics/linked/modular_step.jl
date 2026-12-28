export linked_modular_step

function _modular_validate_state(q,x)
    (;nz,ne,nk) = q.op
    x isa NamedTuple && all(s->hasproperty(x,s),(:n,:p,:U,:mu)) &&
        x.mu isa Float64 && isfinite(x.mu) && x.U isa AbstractVector{Float64} &&
        length(x.U)==nz && all(isfinite,x.U) &&
        all(a->a isa AbstractArray{ComplexF64,4} && size(a)==(nz,nz,ne,nk),(x.n,x.p)) ||
        throw(ArgumentError("неверный вход итерации"))
    return nothing
end

function _modular_response(q,x;balance=false)
    _modular_validate_state(q,x)
    (;line,pad,workers,max_bytes) = q
    sigma = linked_modular_sigma(x.n,x.p;pad,workers,max_bytes)
    return linked_modular_green(line,x.U,sigma,x.n,x.p;balance)
end

@inline _modular_local(L::AbstractArray{T,4},i,e,k) where {T} = real(L[i,i,e,k])
@inline _modular_local(L::AbstractArray{Float64,3},i,e,k) = L[i,e,k]

@views function _modular_charge(q,L)
    (;op,units) = q
    profile = zeros(op.nz)
    for k in 1:op.nk
        factor = units.spin*op.wk[k]*op.step/(2π*units.target_dimless)
        for e in 1:op.ne, i in 1:op.nz
            profile[i] += factor*_modular_local(L,i,e,k)
        end
    end
    return profile
end

@views function _modular_moments(q,data,used,fresh)
    (;op,line,units) = q
    (;nz,ne,nk) = op
    current,flux = zeros(nz+1),zeros(nz+1)
    source,excluded = zeros(nz),zeros(nz)
    seam,collision = zeros(ne,2),zeros(ne,2)
    power = zeros(2)
    for k in 1:nk, e in 1:ne
        a = units.spin*op.wk[k]*op.step*units.current_scale/(2π)
        energy = (op.en[e]-line.voltage/2)*units.energy_scale_eV
        J = data.face_current[:,e,k]
        current .+= a .* J
        flux .+= (a*energy) .* J
        seam[e,1] += a*first(J)
        seam[e,2] += a*last(J)
        if !isnothing(data.collision)
            source .+= a .* data.collision[:,e,k]
            excluded .+= a .* data.excluded[:,e,k]
        end
        for (t,S) in enumerate((used,fresh))
            b = real(dot(S.n[:,:,e,k],data.P[:,:,e,k])-dot(S.p[:,:,e,k],data.L[:,:,e,k]))
            collision[e,t] += a*b
            power[t] += (a*energy)*b
        end
    end
    balance = _field_moment_balance(current,flux,seam,collision,power,line.shift,
        line.voltage*units.energy_scale_eV)
    local_error = isnothing(data.collision) ? nothing : diff(current)-source+excluded
    return (;current,flux,source,excluded,local_error,seam,collision,balance)
end

function _modular_minimum(matrices,workers)
    ne,nk = size(first(matrices),3),size(first(matrices),4)
    slots = _matsubara_resolvent_workers(workers,ne*nk)
    psd = fill(Inf,2,slots)
    N._production_worker_ranges!(ne*nk,slots;nested=true) do slot,lo,hi
        for a in lo:hi, X in matrices
            vals = eigvals(Hermitian(view(X,:,:,mod1(a,ne),cld(a,ne))))
            psd[1,slot] = min(psd[1,slot],first(vals))
            psd[2,slot] = min(psd[2,slot],first(vals)/max(maximum(abs,vals),floatmin(Float64)))
        end
    end
    return (;psd=minimum(view(psd,1,:)),psd_relative=minimum(view(psd,2,:)))
end

# Интеграл на имеющемся окне. При разных центрах класса локальные
# проекторы отличаются, поэтому приводим отклонение от центрального
# и его изменчивость, без утверждения о хвостах за окном.
@views function _modular_window(q,data)
    (;line,op) = q
    project = linked_modular_projector(first(line.spaces))
    reference = max(norm(project),floatmin(Float64))
    variation = 0.
    for (s,c) in zip(line.spaces,line.counts)
        for B in linked_modular_projector(s,-fld(c,2):cld(c,2)-1)
            variation = max(variation,norm(B-project)/reference)
        end
    end
    by_ring = map(1:op.nk) do k
        A = zeros(ComplexF64,op.nz,op.nz)
        for e in 1:op.ne
            G = data.G[:,:,e,k]
            A .+= (im*op.step/(2π)).*(G.-G')
        end
        norm(A-project)/reference
    end
    return (;by_ring,variation,trace=real(tr(project)))
end

_modular_blocks(A::AbstractArray{T,4}) where {T} = A
_modular_blocks(A::AbstractArray{Float64,3}) = reshape(A,1,1,:,size(A,3))

function _modular_pair_errors(op,used,fresh)
    distance(a,b) = _field_norm_ratio(_modular_blocks(a),_modular_blocks(b),op.wk)
    wn = distance(used.n,fresh.n)
    wp = distance(used.p,fresh.p)
    width = distance(used.n+used.p,fresh.n+fresh.p)
    return (;wn,wp,width)
end

function _modular_linear_check(q,used,fresh,data)
    (;op,line) = q
    thermal = [_thermal_pair(e,used.mu,op.kT) for e in op.en]
    w = (;centre=1:op.ne,f=first.(thermal),fb=last.(thermal))
    kin = _field_energy_defect(data.L,data.P,w,data.G)
    if iszero(line.shift)
        v = _field_energy_defect(used.n,used.p,w)
        t = _field_energy_defect(fresh.n,fresh.p,w)
        return (;kin.jump,kms=max(v.kms,kin.kms,t.kms))
    end
    return (;kin.jump)
end

"""
    linked_modular_step(problem, used; audit=true, check_pairs=false,
        quadrature=:centres,cell_level=nothing,guard_order=nothing,accelerator=:none,cell_rule=:fejer2,
        cell_moments=false,cell_support=:none,cell_candidate_limit=4096,
        radial_rule=:original,radial_order=nothing,radial_nodes=nothing,radial_rank=nothing,radial_inertia=false)

Одна прямая подстановка. Обе инжекции из `used` участвуют независимо.
Возвращаются измеренные G,L,P, прямые токи и профиль, новая пара источников
и выход Пуассона без смешивания. В нуле связь Кубо — Мартина — Швингера
проверяется после шага. Никакой коррекции числа здесь нет. При `audit=true`
дополнительно измеряются спектр в окне, положительность и локальный баланс
с вкладом отброшенных мод. `check_pairs=true` включает независимый подсчёт
обмена энергией через пары переходов. При `quadrature=:adaptive` всегда
выполняется полный контроль средних и центров, см. `linked_modular_cell_integral`.
Варианты `radial_rule=:gauss` и `:rational` на центрах энергии проверяют
площадь каждого кольца, см. `linked_modular_radial_integral`.
Обе квадратуры требуют `audit=true`. Задавать `cell_level,guard_order`
можно только для `:adaptive` (по умолчанию 4 и 8). Параметры
`radial_order,radial_nodes,radial_rank` применимы только при интегрировании
по кольцу (по умолчанию 8, 256 и 256). Поле `jump_mixed` (также `metrics.jump`)
равно максимуму ‖L+P−A‖/max(‖A‖,1) по энергиям и кольцам в единицах 1/E₀.
"""
function linked_modular_step(q,used;audit::Bool=true,check_pairs::Bool=false,
        quadrature::Symbol=:centres,cell_level::Union{Nothing,Int}=nothing,
        guard_order::Union{Nothing,Int}=nothing,accelerator::Symbol=:none,
        cell_rule::Symbol=:fejer2,cell_moments::Bool=false,cell_support::Symbol=:none,
        cell_candidate_limit::Int=4096,
        radial_rule::Symbol=:original,
        radial_order::Union{Nothing,Int}=nothing,radial_nodes::Union{Nothing,Int}=nothing,
        radial_rank::Union{Nothing,Int}=nothing,radial_inertia::Bool=false)
    audit || (quadrature===:centres && radial_rule===:original) ||
        throw(ArgumentError("энергетическая и радиальная квадратуры требуют audit=true"))
    plan = _modular_cell_selection(q,quadrature,cell_level,guard_order,cell_rule,cell_moments,
        cell_support;cell_candidate_limit)
    radial = _modular_radial_selection(q,radial_rule,radial_order,radial_nodes,radial_rank,plan,accelerator,radial_inertia)
    !isnothing(radial) && return _modular_radial_quadrature(q,used,radial;check_pairs)
    if !isnothing(plan)
        _modular_validate_state(q,used)
        return _modular_cell_finish(q,used,plan,check_pairs;accelerator)
    end
    accelerator===:none || throw(ArgumentError("прямая подстановка по центрам не использует ускоритель"))
    data = _modular_response(q,used;balance=audit)
    return _modular_complete_step(q,used,data;audit,check_pairs)
end

# Один и тот же порядок измерения и пересборки для центров и средних по
# ячейкам. У каждой энергии обе кинетики поступают в одно и то же ядро.
function _modular_complete_step(q,used,data;audit::Bool=true,check_pairs::Bool=false)
    terms = linked_modular_scatter(q.op,data.L,data.P;workers=q.workers)
    return _modular_finish_scatter(q,used,data,terms;audit,check_pairs)
end

# Когда LA связывает разные фазы, усредняются сами результаты свёртки.
# Для всех вариантов остаются одни и те же физические измерения.
function _modular_finish_scatter(q,used,data,terms;audit,check_pairs)
    (;op,line,units,el,workers) = q
    _modular_s_sources(q,terms)
    profile = _modular_charge(q,data.L)
    U,gauss = _field_poisson(el,used.U,units.target_dimless,profile)
    fresh = (;terms.n,terms.p,U,used.mu)
    moments = _modular_moments(q,data,used,fresh)
    channels = linked_modular_power(op,data.L,data.P,terms.by_channel;
        units.current_scale,units.energy_scale_eV,units.spin,line.voltage,check_pairs,workers,
        pair_workspace_bytes=q.storage.matrix)
    errors = _modular_pair_errors(op,used,fresh)
    test = _modular_linear_check(q,used,fresh,data)
    metrics = (;I=sum(profile),rP=gauss.r_P,gauss.mean,dU=gauss.delta_U,errors...,
        test...,moments.balance...,dyson=maximum(data.residual),
        current_mean=dot(op.widths,moments.current[1:end-1]+moments.current[2:end])/(2sum(op.widths)))
    if iszero(line.shift)
        metrics = (;metrics...,maximum_current=maximum(abs,moments.current))
    end
    window = nothing
    if audit
        minimums = _modular_minimum((used.n,used.p,fresh.n,fresh.p,data.L,data.P),workers)
        window = _modular_window(q,data)
        metrics = (;metrics...,minimums...,window=maximum(window.by_ring),
            continuity_max=maximum(abs,moments.local_error),
            projected_loss=maximum(abs,moments.excluded))
    end
    all(isfinite,metrics) && all(isfinite,U) ||
        error("неконечное измерение полевого шага")
    return (;used,fresh,data,profile,moments,metrics,channels,window,gauss,jump_mixed=metrics.jump)
end
