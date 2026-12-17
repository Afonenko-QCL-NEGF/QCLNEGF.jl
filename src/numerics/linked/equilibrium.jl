# The thermal branch and the unconstrained transport map use exactly the same
# energy points. There is no charge projection, occupation transfer or resampling.
export linked_equilibrium_problem, linked_equilibrium, linked_free_step

function _thermal_spacing(energy, phonon)
    length(energy) ≥ 2 && all(isfinite,energy) && isfinite(phonon) && phonon > 0 ||
        throw(ArgumentError("finite energies and a positive phonon energy are required"))
    step = (last(energy)-first(energy))/(length(energy)-1)
    tol = 32eps(Float64)*maximum(abs,energy)
    step > 2tol && all(i->abs(energy[i]-energy[i-1]-step) ≤ tol, 2:length(energy)) ||
        throw(ArgumentError("thermal reference requires uniform energy cells"))
    n = round(Int,phonon/step)
    0 < n < length(energy) && abs(n*step-phonon) ≤ tol ||
        throw(ArgumentError("LO energy must span an integer number of cells inside the band"))
    return step,n
end

function _thermal_transfers(energy, phonon)
    step,n = _thermal_spacing(energy,phonon)
    i = 1:length(energy)-n
    plus = sparse(i, i .+ n, ones(length(i)), length(energy), length(energy))
    return (; n, plus, minus=copy(transpose(plus)), weights=fill(step,length(energy)))
end

function _linked_cell_problem(geometry, physical, scales, grids, kernels, anchor)
    phonon_energy = N.scaled_value(physical.ħωᴸᴼ,scales,:energy)
    _check_linked_period(physical,scales,grids,size(kernels.coordinate_frame,1))
    isfinite(kernels.bose) &&
        (isapprox(kernels.bose,RefOps._thermal_lo_occupation(physical);rtol=64eps(Float64)) ||
        all(iszero,kernels.lo_covariance)) ||
        throw(ArgumentError("LO occupation differs from the declared optical bath"))
    isnothing(kernels.la) || _check_la_model(kernels.la,physical,scales,grids)
    trf = _thermal_transfers(grids.ε, phonon_energy)
    isnothing(kernels.la) || (kernels.lo_plus==trf.plus && kernels.lo_minus==trf.minus) ||
        throw(ArgumentError("rebuild LA on the prescribed exact LO shifts"))
    exact = _kernels_with_lo_transfers(kernels, trf.plus, trf.minus)
    measure = (; ε=grids.ε, wᴱ=trf.weights, wᵏ=grids.wᵏ)
    problem = _linked_reference_problem(Val(:centers),geometry,physical,scales,measure,exact,anchor)
    return (;problem, phonon_energy, energy_eV=scales.E₀_eV)
end

"""
    linked_equilibrium_problem(geometry, physical, scales, grids, kernels, anchor)

Готовит конечное окно с условиями Дирихле при нулевом поле и одинаковой
температуре решётки и LO-фононов. Равномерные узлы энергии становятся
центрами ячеек одинаковой ширины. LO-переход сдвигает индекс на целое
число узлов. За пределами окна вклад переноса равен нулю. Радиальные веса
учитывают `κ dκ/(2π)`, веса энергии включают спин и `Δε/(2π)`.
При расчёте дисперсионной части линейные базисные функции спадают до нуля
за один шаг у каждого края. Возвращает `problem`, `thermal_energy`,
`phonon_energy` в единицах решателя и `energy_eV` в электронвольтах.
"""
function linked_equilibrium_problem(geometry, physical, scales, grids, kernels, anchor)
    iszero(geometry.voltage) && physical.Tᴸ == physical.Tᴸᴼ ||
        throw(ArgumentError("equilibrium requires zero field and one bath temperature"))
    thermal_energy = ustrip(u"eV",CODATA.kᴮₑᵥ*physical.Tᴸ)/scales.E₀_eV
    base = _linked_cell_problem(geometry,physical,scales,grids,kernels,anchor)
    (;problem,phonon_energy) = base
    return (;problem, thermal_energy, phonon_energy, energy_eV=scales.E₀_eV)
end

function _thermal_stride(p, thermal_energy, phonon_energy)
    iszero(p.geo.voltage) && isfinite(thermal_energy) && thermal_energy > 0 ||
        throw(ArgumentError("expected zero voltage and a positive thermal energy"))
    t = _thermal_transfers(p.en, phonon_energy)
    p.v.lo_plus == t.plus && p.v.lo_minus == t.minus &&
        isapprox(p.we,t.weights;rtol=64eps(Float64)) ||
        throw(ArgumentError("thermal solve requires exact reciprocal LO shifts and equal cells"))
    isapprox(p.v.bose,inv(expm1(phonon_energy/thermal_energy));rtol=64eps(Float64)) ||
        all(iszero,p.v.lo_covariance) ||
        throw(ArgumentError("LO Bose factor does not match the electronic temperature"))
    la = p.v.la
    isnothing(la) || (la.stride==t.n && isapprox(la.kT,thermal_energy;rtol=64eps(Float64))) ||
        throw(ArgumentError("LA temperature or energy step changed"))
    all(ishermitian,eachslice(p.const_by_channel;dims=(3,4))) ||
        throw(ArgumentError("a Hermitian causal constant is required"))
    return t.n
end

# Both tails retain their small component even when 1-f rounds to zero.
@inline function _thermal_pair(E, μ, kT)
    x = (E-μ)/kT
    t = exp(-abs(x))
    return x ≥ 0 ? (t/(1+t),1/(1+t)) : (1/(1+t),t/(1+t))
end

function _thermal_number(energies, weights, kT, target)
    all(isfinite,weights) && minimum(weights) ≥ 0 ||
        throw(ArgumentError("spectral charge weights must be nonnegative and finite"))
    number(μ) = sum(weights[i]*first(_thermal_pair(energies[i],μ,kT)) for i in eachindex(weights))
    low, high = first(energies)-80kT, last(energies)+80kT
    number(low) < target < number(high) ||
        throw(ArgumentError("charge target exceeds the represented spectrum"))
    μ = find_zero(x->number(x)-target,(low,high),Bisection())
    return μ,number(μ)
end

function _thermal_scatter!(out, occupation, v)
    workers = Threads.nthreads(:default)
    return scatter_packed!(out,occupation,v; workers,tile=size(occupation,3))
end

# Construction only, after validating reciprocal integer shifts. A(E,k) is
# stored in the first occupation slot. Reuse its coordinate projection for
# all five channels, with K_LO[A] temporarily in the second slot. Neither
# L nor U is reconstructed from the sum of the two collision sources.
function _thermal_spectral_scatter!(out,occ,p,μ,kT,stride,vertices=nothing;
        apply_la! = _scatter_la_packed!)
    ker = p.v
    n = p.ne
    factors = [_thermal_pair(E,μ,kT) for E in p.en]
    workers = min(n,Threads.nthreads(:default))
    spatial = isnothing(vertices)
    spatial || _apply_spatial_kernels!(out,occ,ker.weights_k,vertices)
    N._production_worker_ranges!(n,workers;nested=true) do _,lo,hi
        ws = _collision_workspace(ker;spatial)
        @views for e in lo:hi
            _scatter_elastic!(out,occ,ker,ws,1,e;spatial)
            spatial && _scatter_lo!(occ[:,2,e,:],ker,ws)
            f,g = factors[e]
            for c in 2:length(COLLISION_CHANNELS), k in 1:p.nk
                c==2 && !isnothing(ker.la) && continue
                out[:,2,e,k,c] .= g .* out[:,1,e,k,c]
                out[:,1,e,k,c] .*= f
            end
        end
    end
    # The energy translation acts on the incoming occupations. All rings
    # at a given energy have the same f, g. Missing neighbours contribute zero.
    b = ker.bose
    N._production_worker_ranges!(n,workers;nested=true) do _,lo,hi
        @views for e in lo:hi, k in 1:p.nk
            L,U = out[:,1,e,k,1],out[:,2,e,k,1]
            if e+stride ≤ n
                f,g = factors[e+stride]
                L .= ((1+b)*f) .* occ[:,2,e+stride,k]
                U .= (b*g) .* occ[:,2,e+stride,k]
            else
                fill!(L,0)
                fill!(U,0)
            end
            if e > stride
                f,g = factors[e-stride]
                L .+= (b*f) .* occ[:,2,e-stride,k]
                U .+= ((1+b)*g) .* occ[:,2,e-stride,k]
            end
        end
    end
    if !isnothing(ker.la)
        # The spectrum is in slot 1. Both Fermi factors act on the incoming
        # energy, including the thermal construction with packed vertices.
        apply_la!(view(out,:,:,:,:,2),occ,ker.la,workers,factors)
    end
    return out
end

function _thermal_occupations!(occ,p,μ,kT)
    Threads.@threads for k in 1:p.nk
        @views for e in 1:p.ne
            f,g = _thermal_pair(p.en[e],μ,kT)
            occ[:,2,e,k] .= g .* occ[:,1,e,k]
            occ[:,1,e,k] .*= f
        end
    end
    return occ
end

_thermal_pv(p; fft=false) = packed_pv(p.en,p.support;fft)

_thermal_total(src,pv) = _thermal_total!(similar(src,size(src,1),3,size(src,3),size(src,4)),src,pv)

function _thermal_total!(total,src,pv)
    Threads.@threads for k in axes(src,4)
        @views begin
            total[:,1:2,:,k] .= src[:,:,:,k,1]
            for c in 2:size(src,5)
                total[:,1:2,:,k] .+= src[:,:,:,k,c]
            end
            mul_packed_pv!(total[:,3,:,k],total[:,1,:,k]+total[:,2,:,k],pv)
        end
    end
    return total
end

# All periods share the same local operator at F=0. Fold a local matrix into
# the *entire* mode space including translated tails on either side.
function _thermal_fold!(out, scratch, matrix, geo)
    fill!(out,0)
    for basis in geo.bases
        mul!(scratch,matrix,basis)
        mul!(out,basis',scratch,1,1)
    end
    return out
end

function _thermal_retarded!(ws,p,total,constant,e,k,eta,hartree)
    @views begin
        l,g,sigma = (ws.local_green[:,:,i] for i in 1:3)
        unpack_hermitian!(l,total[:,1,e,k])
        unpack_hermitian!(g,total[:,2,e,k])
        unpack_hermitian!(sigma,total[:,3,e,k])
        sigma .+= constant[:,:,k] .- 0.5im.*(l.+g)
        _thermal_fold!(ws.d,ws.vertex_scratch,sigma,p.geo)
        ws.d .= complex(p.en[e],eta).*p.geo.metric .- p.h[:,:,k] .- hartree .- ws.d
        copyto!(ws.factor,ws.d)
        R = ws.mode_green[:,:,1]
        copyto!(R, I)
        ldiv!(lu!(ws.factor),R)
        return R
    end
end

function _thermal_local!(out,ws,geo,matrix)
    b = centered_basis(geo)
    mul!(ws.observer_scratch,b,matrix)
    mul!(out,ws.observer_scratch,b')
    return out
end

function _thermal_density!(out,ws,geo,matrix)
    @views coordinates = geo.modes[geo.monitor,:]
    mul!(ws.monitor_scratch,coordinates,matrix)
    @views for i in eachindex(out)
        out[i] = real(dot(coordinates[i+1,:],ws.monitor_scratch[i+1,:]))
    end
    return out
end

# Construction only. Solve N(μ)=N_D on each new retarded spectrum, using
# the actual coordinate trace in the central period, not the total mode count.
function _dress!(occ,p,total,constant,kT,eta,hartree;spectral=false,
        density=Array{Float64}(undef,p.nz,p.ne,p.nk))
    count = p.ne*p.nk
    N._production_worker_ranges!(count,min(count,Threads.nthreads(:default));nested=true) do _,lo,hi
        ws = TailWorkspace(p.geo)
        @views for i in lo:hi
            e,k = mod1(i,p.ne),cld(i,p.ne)
            R = _thermal_retarded!(ws,p,total,constant,e,k,eta,hartree)
            # i(R-R†) can lose every significant digit where the spectral
            # weight is small. Use the exact resolvent identity without
            # clipping eigenvalues or dropping any node. Audit the jump below.
            gamma = ws.local_green[:,:,3]
            gamma .= ws.local_green[:,:,1] .+ ws.local_green[:,:,2]
            A = _thermal_kinetic!(ws.mode_green[:,:,2],ws,p.geo,R,gamma,2eta)
            _thermal_density!(density[:,e,k],ws,p.geo,A)
            density[:,e,k] .*= p.weights[e,k]
            local_A = _thermal_local!(ws.local_green[:,:,3],ws,p.geo,A)
            pack_hermitian!(occ[:,1,e,k],local_A)
        end
    end
    weights = vec(sum(density;dims=(1,3)))
    μ,number = _thermal_number(p.en,weights,kT,p.target_dimless)
    profile = zeros(p.nz)
    projected = 0.
    @views for e in 1:p.ne
        f,g = _thermal_pair(p.en[e],μ,kT)
        if !spectral
            occ[:,2,e,:] .= g.*occ[:,1,e,:]
            occ[:,1,e,:] .*= f
        end
        for k in 1:p.nk
            profile .+= f.*density[:,e,k]
            projected += p.weights[e,k]*(spectral ? f : 1.)*sum(occ[1:p.r,1,e,k])
        end
    end
    return (; μ,number,projected,profile)
end

_thermal_weighted_residual(old,new,p,pv;collapse_local=false) =
    packed_source_residual(old,new,p,pv;workers=Threads.nthreads(:default),collapse_local)

function _thermal_mix!(source,new,mix)
    workers = min(length(source),Threads.nthreads(:default))
    N._production_worker_ranges!(length(source),workers;nested=true) do _,lo,hi
        @inbounds @simd for i in lo:hi
            source[i] = (1-mix)*source[i] + mix*new[i]
        end
    end
    return source
end

# L = -iG<, U = iG>. The sign and orientation match observe_profile!,
# which uses G< = iL on the (z+1,z) bond.
function _thermal_current!(current,ws,geo,matrix,hopping,weight)
    @views coordinates = geo.modes[geo.monitor,:]
    mul!(ws.monitor_scratch,coordinates,matrix)
    @views for z in eachindex(current)
        current[z] -= weight*2hopping[z]*imag(dot(coordinates[z,:],ws.monitor_scratch[z+1,:]))
    end
    return current
end

_thermal_moments(p,src,occ,μ,kT) = _linked_moments(p,src,occ,(μ,kT),Threads.nthreads(:default))

# Моменты заряда и энергии не требуют опорной функции Ферми.
# Только проверка равновесия задаёт её и запрашивает отклонения KMS.
function _linked_moments(p,src,occ,reference,workers,energy=p.en)
    fro = pack_fro_weights(p.r)
    # При переносе нормированных заполнений между узлами приложенный
    # источник имеет только общую пару. Свежая подстановка сохраняет каналы.
    data = zeros(7,size(src,5),p.nk)
    N._production_worker_ranges!(p.nk,min(workers,p.nk,Threads.nthreads(:default));nested=true) do _,lo,hi
        @inbounds for k in lo:hi, e in 1:p.ne
            if !isnothing(reference)
                f,g = _thermal_pair(energy[e],reference...)
            end
            for c in axes(src,5)
                gain,loss = 0.,0.
                for i in eachindex(fro)
                    sn,sp = src[i,1,e,k,c],src[i,2,e,k,c]
                    w = fro[i]*p.weights[e,k]
                    if !isnothing(reference)
                        data[1,c,k] += w*(g*sn-f*sp)^2
                        data[2,c,k] += w*(f*(sn+sp))^2
                    end
                    gain += w*sn*occ[i,2,e,k]
                    loss += w*sp*occ[i,1,e,k]
                end
                data[3,c,k] += gain-loss
                data[4,c,k] += abs(gain)+abs(loss)
                data[5,c,k] += energy[e]*(gain-loss)
                data[6,c,k] += abs(energy[e]*(gain-loss))
                data[7,c,k] += abs(gain-loss)
            end
        end
    end
    m = dropdims(sum(data;dims=3);dims=3)
    scale = p.current_scale*p.energy_scale_eV
    moments = (; collision_A_cm2=m[3,:].*p.current_scale,
        collision_relative=abs.(m[3,:])./max.(m[4,:],floatmin(Float64)),
        power_to_electrons_W_cm2=m[5,:].*scale,
        absolute_power_integral_W_cm2=m[6,:].*scale,
        absolute_collision_integral_A_cm2=m[7,:].*p.current_scale)
    isnothing(reference) && return moments
    return (; kms_relative=sqrt.(m[1,:]./max.(m[2,:],floatmin(Float64))),
        kms_weighted=sqrt.(m[1,:]),moments...)
end

function _thermal_kinetic!(dest,ws,geo,R,source,regulator)
    sigma = view(ws.mode_source,:,:,1)
    _thermal_fold!(sigma,ws.vertex_scratch,source,geo)
    sigma .+= regulator.*geo.metric
    mul!(ws.kinetic_scratch,R,sigma)
    mul!(dest,ws.kinetic_scratch,R')
    return dest
end

function _thermal_audit_ring!(occ,p,src,total,constant,μ,kT,eta,hartree,k,metric,mode_sink,spectral_sink=nothing)
    ws = TailWorkspace(p.geo)
    profile = zeros(p.nz)
    density = similar(profile)
    current = zeros(p.nz+1,3+length(COLLISION_CHANNELS))
    spectral = zeros(ComplexF64,p.r,p.r)
    spectral_mode = similar(ws.d)
    tmp = similar(ws.d)
    field = similar(spectral)
    id = Matrix{ComplexF64}(I,size(ws.d))
    min_relative = zeros(3)
    max_dyson, projected = 0.,0.
    # Record the worst cancellation in the independent retarded jump:
    # relative minimum eigenvalue, absolute eigenvalue, E, ||A||₂, ||R||F.
    jump_psd = zeros(5)
    jump_backward = 0.
    norms = zeros(6)
    @views for e in 1:p.ne
        f,g = _thermal_pair(p.en[e],μ,kT)
        weight = p.weights[e,k]
        R = _thermal_retarded!(ws,p,total,constant,e,k,eta,hartree)
        mul!(tmp,ws.d,R)
        max_dyson = max(max_dyson,norm(tmp-id)/sqrt(size(tmp,1)))
        # The regulator is a separate FDT reservoir with Γη=2ηS.
        # At η=0 no Fermi factor enters either equation of motion.
        L = _thermal_kinetic!(ws.mode_green[:,:,2],ws,p.geo,R,ws.local_green[:,:,1],2eta*f)
        U = _thermal_kinetic!(ws.mode_green[:,:,3],ws,p.geo,R,ws.local_green[:,:,2],2eta*g)
        gamma = ws.local_green[:,:,3]
        gamma .= ws.local_green[:,:,1] .+ ws.local_green[:,:,2]
        _thermal_kinetic!(spectral_mode,ws,p.geo,R,gamma,2eta)
        isnothing(mode_sink) || mode_sink(e,k,R,L,U,spectral_mode)
        isnothing(spectral_sink) || spectral_sink(e,k,R,L,U,spectral_mode,gamma)
        tmp .= im.*(R.-R')
        jump = _thermal_local!(field,ws,p.geo,tmp)
        ev_jump = eigvals(Hermitian(jump))
        jump_norm = maximum(abs,ev_jump)
        ratio = first(ev_jump)/max(jump_norm,floatmin(Float64))
        if ratio < jump_psd[1]
            jump_psd .= (ratio,first(ev_jump),p.en[e],jump_norm,norm(R))
        end
        jump_backward = max(jump_backward,norm(tmp-spectral_mode)/norm(R))
        for (c,matrix) in enumerate((L,U,spectral_mode))
            block = _thermal_local!(ws.local_green[:,:,c],ws,p.geo,matrix)
            if c ≤ 2
                pack_hermitian!(occ[:,c,e,k],block)
            else
                spectral .+= (p.we[e]/(2π)).*block
            end
            ev = eigvals(Hermitian(block))
            min_relative[c] = min(min_relative[c],first(ev)/max(maximum(abs,ev),floatmin(Float64)))
        end
        _thermal_density!(density,ws,p.geo,L)
        profile .+= weight.*density
        projected += weight*real(tr(ws.local_green[:,:,1]))
        local_L,local_U,local_A = (ws.local_green[:,:,i] for i in 1:3)
        for i in eachindex(local_A)
            # Test FDT and L+U against the direct jump, independently of
            # the stable product used to form and integrate the spectrum.
            li,ui,ai = local_L[i],local_U[i],jump[i]
            norms[1] += weight*abs2(li-f*ai)
            norms[2] += weight*abs2(f*ai)
            norms[3] += weight*abs2(li+ui-ai)
            norms[4] += weight*abs2(ai)
            norms[5] += weight*abs2(ui-g*ai)
            norms[6] += weight*abs2(g*ai)
        end
        wj = p.current_scale*weight
        hop = p.hops[:,k]
        _thermal_current!(current[:,1],ws,p.geo,L,hop,wj)
        _thermal_current!(current[:,2],ws,p.geo,tmp,hop,wj*f)
        tmp .= L.+U.-tmp
        _thermal_current!(current[:,3],ws,p.geo,tmp,hop,wj*f)
        # Exact linear decomposition at this fixed R. Never replace the
        # actual collision source with f Γ in either kinetic product.
        for c in eachindex(COLLISION_CHANNELS)
            unpack_hermitian!(field,g.*src[:,1,e,k,c].-f.*src[:,2,e,k,c])
            _thermal_kinetic!(tmp,ws,p.geo,R,field,0.)
            _thermal_current!(current[:,3+c],ws,p.geo,tmp,hop,wj)
        end
    end
    return (;profile,projected,current,norms,min_relative,max_dyson,jump_backward,jump_psd,
        spectral_error=norm(spectral-metric)/norm(metric))
end

# Independently reapply the new in-scattering on the last fixed R. This
# diagnoses the Keldysh fixed point, distinct from a check against f A.
function _thermal_rK(p,occ,new,total,constant,μ,kT,eta,hartree)
    norms = zeros(2,p.nk)
    Threads.@threads for k in 1:p.nk
        ws = TailWorkspace(p.geo)
        field = zeros(p.r^2)
        kinetic = zeros(ComplexF64,p.r,p.r)
        @views for e in 1:p.ne
            R = _thermal_retarded!(ws,p,total,constant,e,k,eta,hartree)
            f,_ = _thermal_pair(p.en[e],μ,kT)
            fill!(field,0)
            for c in eachindex(COLLISION_CHANNELS)
                field .+= new[:,1,e,k,c]
            end
            unpack_hermitian!(kinetic,field)
            trial = _thermal_kinetic!(ws.mode_green[:,:,2],ws,p.geo,R,kinetic,2eta*f)
            predicted = _thermal_local!(ws.local_green[:,:,1],ws,p.geo,trial)
            unpack_hermitian!(kinetic,occ[:,1,e,k])
            for i in eachindex(kinetic)
                norms[1,k] += p.weights[e,k]*abs2(predicted[i]-kinetic[i])
                norms[2,k] += p.weights[e,k]*abs2(kinetic[i])
            end
        end
    end
    return sqrt(sum(norms[1,:])/max(sum(norms[2,:]),floatmin(Float64)))
end

function _thermal_free!(occ,new,p,src,pv,constant,μ,kT,eta,hartree;mode_sink=nothing,
        spectral_sink=nothing,vertices=nothing,stride=0)
    total = _thermal_total(src,pv)
    metric = spectral_completeness(p.geo)
    records = Vector{NamedTuple}(undef,p.nk)
    Threads.@threads for k in 1:p.nk
        records[k] = _thermal_audit_ring!(occ,p,src,total,constant,μ,kT,eta,hartree,k,metric,mode_sink,spectral_sink)
    end
    if isnothing(vertices)
        _thermal_scatter!(new,occ,p.v)
    else
        _scatter_kinetic_pair!(new,occ,p.v,vertices,stride)
    end
    profile = sum(record.profile for record in records)
    current = sum(record.current for record in records)
    norms = sum(record.norms for record in records)
    errors = sqrt.(norms[1:2:5]./max.(norms[2:2:6],floatmin(Float64)))
    min_relative = reduce((a,b)->min.(a,b), (record.min_relative for record in records))
    return (; collision_method=isnothing(vertices) ? :coordinate : :packed_pair,
        profile,raw_sheet_cm2=sum(profile)*p.density_scale,
        projected_sheet_cm2=sum(record.projected for record in records)*p.density_scale,
        r_number=abs(sum(profile)/p.target_dimless-1),
        r_K=_thermal_rK(p,occ,new,total,constant,μ,kT,eta,hartree),
        r_lesser=errors[1], r_identity=errors[2], r_greater=errors[3],
        r_dyson=maximum(record.max_dyson for record in records),
        r_sigma_R_L_U=_thermal_weighted_residual(src,new,p,pv),
        spectral_error_by_ring=[record.spectral_error for record in records],
        min_psd_relative_L_U_A=min_relative,
        jump_psd_by_ring=[record.jump_psd for record in records],
        jump_backward=maximum(record.jump_backward for record in records),
        current_A_cm2=current[:,1], fdt_current_A_cm2=current[:,2],
        spectral_current_A_cm2=current[:,3], kms_current_A_cm2=current[:,4:end],
        closure_A_cm2=maximum(abs,current[:,1]-vec(sum(current[:,2:end];dims=2))),
        used=_thermal_moments(p,src,occ,μ,kT), fresh=_thermal_moments(p,new,occ,μ,kT),
        edge=lo_edge_kinetic(p,occ))
end

"""
    linked_free_step(p, src; chemical_potential, thermal_energy, phonon_energy, eta=0)

Выполняет один несмешанный шаг Дайсона, Келдыша и столкновений при
фиксированном гамильтониане. Заполнение и заряд не корректируются.
Химпотенциал задаёт опорное равновесие для диагностики и, только при
`eta > 0`, заполнение дополнительного резервуара. Энергетические параметры
безразмерны. Поле `source` содержит источник для следующего свободного
шага. Положительная мощность означает приток энергии к электронам.
"""
function linked_free_step(p::LinkedProblem,src;chemical_potential,thermal_energy,
        phonon_energy,eta=0.)
    isfinite(chemical_potential) && isfinite(eta) && eta ≥ 0 ||
        throw(ArgumentError("invalid reference chemical potential or broadening"))
    _thermal_stride(p,thermal_energy,phonon_energy)
    size(src) == (p.r^2,2,p.ne,p.nk,length(COLLISION_CHANNELS)) ||
        throw(DimensionMismatch("source must be rank² × LG × E × k × channel"))
    new = similar(src)
    occ = zeros(p.r^2,2,p.ne,p.nk)
    constant = dropdims(sum(p.const_by_channel;dims=4);dims=4)
    report = _thermal_free!(occ,new,p,src,_thermal_pv(p),constant,
        chemical_potential,thermal_energy,eta,zeros(size(p.geo.metric)))
    return (; source=new,occupation=occ,report)
end

# Evaluate the stored potential against the electrons that it generated.
# Checking only the new linear Poisson solution can falsely accept an
# unfinished outer iteration when the change in energy is already small.
function _thermal_gauss(electrostatics,potential,profile)
    (;profiles,grids,scales) = electrostatics
    donors = profiles.Nᴰ
    density = profile ./ grids.wˣ
    right = scales.λ_P .* (density.-donors)
    matrix = RefOps.build_poisson_matrix(profiles,grids)
    r_P = norm(matrix*potential-right)/(norm(right)+scales.λ_P*1e-14)
    neutrality = abs(dot(grids.wˣ,donors.-density))/dot(grids.wˣ,donors)
    mean = dot(grids.wˣ,potential)/sum(grids.wˣ)
    return (;r_P,neutrality,mean)
end

_thermal_gauss_passed(r) = r.r_P ≤ 1e-9 && r.neutrality ≤ 1e-10 && abs(r.mean) ≤ 1e-10

function _thermal_la_guard(p,options,spectral)
    isnothing(options) && return nothing
    spectral && !isnothing(p.v.la) ||
        throw(ArgumentError("guarded LA needs spectral construction and inelastic LA"))
    options isa NamedTuple && keys(options) ⊆ (:max_bytes,:nfft,:audit_period) &&
        haskey(options,:max_bytes) && options.max_bytes isa Integer &&
        !(options.max_bytes isa Bool) && options.max_bytes>0 &&
        get(options,:audit_period,24) isa Int ||
        throw(ArgumentError("expected la_guard=(;max_bytes, nfft=nothing, audit_period=24)"))
    _check_la_cells(p.v,p.en,p.we,p.wk,p.geo.voltage,p.support,p.energy_scale_eV)
    return _guarded_la_plan(p;options...)
end

"""
    linked_equilibrium(p; thermal_energy, phonon_energy, seed_broadening,
                       tolerance, max_dress, free_steps, ...)

Строит тепловое состояние на одетом спектре по одной дискретной мере.
Затравочное уширение `seed_broadening` действует при инициализации.
На каждом новом спектре решатель находит общий химпотенциал из уравнения
числа и смешивает только источники рассеяния. Для `dressed_converged` нужны
три последовательные итерации с несмешанными невязками всех компонент
и всех каналов в пределах `tolerance`. При `spectral_scatter=true` на этапе
построения ядра применяются один раз к спектру, затем взвешиваются обеими
функциями заполнения до сдвига LO. Дополнительная опция `packed_vertices=true`
заранее строит точные операторы LO и примесей на эрмитовых матрицах для
симметричных по k ковариаций. Для хранения числовых данных полного
оператора нужно `8r⁴ nk(nk+1)` байт. При строго вещественных локальном
базисе и обеих ковариациях для `r>1` обрабатываются отдельно симметричная
и кососимметричная части с общим объёмом `4(r⁴+r²) nk(nk+1)` байт.
Обе части входа сохраняются. Оператор неупругой LA не изменяется.
При `packed_kinetics=true` начальное состояние и промежуточные свободные
шаги используют эти же пространственные операторы для двух независимых
компонент заполнения. Неупругая LA применяется напрямую к исходным
компонентам, без добавления упругой акустики. Последний свободный шаг
всегда выполняется в координатах.

При неупругой LA и `spectral_scatter=true` можно задать
`la_guard=(;max_bytes, nfft=nothing, audit_period=24)` для локальной БПФ
на одетом спектре. Нужен вещественный базис ранга > 1 и явный бюджет
дополнительных массивов по [`la_guard_storage`](@ref). По умолчанию LA
считается прямым методом. Флаг `fft` для дисперсии независим.

Два разбиения по энергии сравниваются в каждой ячейке. При расхождении
или нарушении KMS выше `5e-13` подозрительные участки заменяются прямым
расчётом. На первом и каждом `audit_period`-м шаге (от 1 до 24), при
неразрешимом сравнении и на первом кандидате на сходимость применяется
полный прямой ответ. Ошибка выше `2e-12`, нарушение KMS выше `1e-10` или
неразрешимое сравнение с прямым ответом отключают ускорение. С первого
кандидата до конца LA вычисляется напрямую. Все три зачётные итерации,
затравка и свободные шаги используют прямую LA.

Только в этом режиме результат содержит `la_guard` со счётчиками и
признаком отказа `shutdown`. В `history[i].la_check` поля `relative`,
`kms` и `weighted` показывают локальную ошибку двух компонент, локальную
и интегральную невязки KMS. Для `:fft` это сравнение разбиений до замен,
для `:audit` и `:freeze` сравнение после замен с прямой суммой. В режиме
`:direct` сравнения нет. `unresolved>0` означает неопределённую оценку.
Счётчики относятся только к одеванию, `audits` включает `:freeze`.

Для периодического Пуассона задайте `electrostatics=(;profiles,grids,scales)`
и положительное число `poisson_steps`. Базис окна фиксирован.
`poisson_tolerance` ограничивает абсолютное изменение энергии Хартри в
единицах решателя. Закон Гаусса проверяется на использованном потенциале.
При `poisson_interval>0` первые две трети бюджета циклов допускают
обновление потенциала через указанное число внутренних итераций. Эта
фаза прерывается при росте невязки источников или приращения Хартри более
чем в четыре раза между циклами. Итоговое условие по всем трём
внутренним итерациям всегда проверяется при фиксированном потенциале.
Затем `free_steps` шагов с последним источником проверяют равновесие без
смешивания, подстановки функции Ферми и подбора химпотенциала.
Сходимость построения и точность дискретизации оцениваются отдельно.

Обработчик `mode_sink(e,k,R,L,U,A)` получает индексы энергии и кольца
и матрицы последнего свободного шага в базисе мод. Дополнительный
`spectral_sink(e,k,R,L,U,A,Γ)` получает также локальную эрмитову матрицу
`Γ = Sn + Sp` размера `r × r` из входного источника этого шага, без
регулятора. В `A` регулятор учтён. Для каждого узла вызываются оба
заданных обработчика. Вызовы для разных колец могут идти параллельно.

После обработки всех колец `used_sink(src,pv,density)` вызывается один раз
в вызывающей задаче. `src` содержит вход последнего свободного шага в осях
`r² × (n,p) × E × k × канал`, а возвращаемое `source` содержит выход.
`mul_packed_pv!(out,γ,pv)` применяет тот же оператор главного значения к
упакованной матрице `γ` с энергией по столбцам. `density[z,e,k]` относится
к последнему **одетому** спектру. В неё включены веса `p.weights[e,k]`,
включая спин. Сумма по E и k с множителем Ферми даёт
`last_dressed.profile`. Все данные обработчиков доступны только для чтения
до возврата из вызова. Для хранения сделайте копии.
"""
function linked_equilibrium(p::LinkedProblem; thermal_energy,phonon_energy,seed_broadening,
        tolerance,max_dress::Int,free_steps::Int,mix=0.5,eta=0.,
        electrostatics=nothing,poisson_steps::Int=0,poisson_tolerance=1e-7,
        poisson_mix=0.5,fft=false,observe=_->nothing,mode_sink=nothing,
        spectral_sink=nothing,used_sink=nothing,
        spectral_scatter::Bool=false,poisson_interval::Int=0,packed_vertices::Bool=false,
        packed_kinetics::Bool=false,la_guard=nothing)
    stride = _thermal_stride(p,thermal_energy,phonon_energy)
    (poisson_interval == 0 || (0 < poisson_interval < max_dress && poisson_steps ≥ 2)) ||
        throw(ArgumentError("early Poisson updates require an interior interval and multiple cycles"))
    all(isfinite,(eta,mix,tolerance,seed_broadening,poisson_tolerance,poisson_mix)) &&
        0 < mix ≤ 1 && 0 < tolerance < 1 && seed_broadening > 0 && eta ≥ 0 &&
        max_dress > 0 && free_steps > 0 && poisson_steps ≥ 0 &&
        0 < poisson_mix ≤ 1 && poisson_tolerance > 0 ||
        throw(ArgumentError("invalid dressing, regulator or iteration controls"))
    iszero(poisson_steps) == isnothing(electrostatics) ||
        throw(ArgumentError("supply Poisson profiles, grid and scales iff requested"))
    packed_vertices && !spectral_scatter &&
        throw(ArgumentError("packed vertices require spectral construction"))
    packed_kinetics && !packed_vertices &&
        throw(ArgumentError("kinetic batching requires packed vertices"))
    guard = _thermal_la_guard(p,la_guard,spectral_scatter)
    apply_la! = isnothing(guard) ? _scatter_la_packed! : guard
    vertices = packed_vertices ? _packed_spatial_kernels(p.v) : nothing
    pv = _thermal_pv(p;fft)
    constant = dropdims(sum(p.const_by_channel;dims=4);dims=4)
    src = zeros(p.r^2,2,p.ne,p.nk,length(COLLISION_CHANNELS))
    new = similar(src)
    occ = zeros(p.r^2,2,p.ne,p.nk)
    hartree = zeros(ComplexF64,size(p.geo.metric))
    potential = zeros(p.nz)
    density = Array{Float64}(undef,p.nz,p.ne,p.nk)
    total = _thermal_total(src,pv)
    initial = _dress!(occ,p,total,constant,thermal_energy,seed_broadening,hartree;density)
    if packed_kinetics
        _scatter_kinetic_pair!(src,occ,p.v,vertices,stride)
    else
        _thermal_scatter!(src,occ,p.v)
    end
    observe((;stage=:seed, μ=initial.μ, number=initial.number))
    history = NamedTuple[]
    outer = NamedTuple[]
    last_dressed = initial
    dressed_converged = false
    poisson_converged = false
    warm_cycles = iszero(poisson_interval) ? 0 : (2poisson_steps)÷3
    previous_r = previous_change = Inf
    for cycle in 1:max(poisson_steps,1)
        passes = 0
        early = false
        dressed_converged = false
        for iteration in 1:max_dress
            start = time_ns()
            _thermal_total!(total,src,pv)
            last_dressed = _dress!(occ,p,total,constant,thermal_energy,eta,hartree;
                spectral=spectral_scatter,density)
            t1 = time_ns()
            if spectral_scatter
                _thermal_spectral_scatter!(new,occ,p,last_dressed.μ,thermal_energy,stride,vertices;apply_la!)
            else
                _thermal_scatter!(new,occ,p.v)
            end
            t2 = time_ns()
            residual = _thermal_weighted_residual(src,new,p,pv;collapse_local=spectral_scatter)
            r = maximum(residual)
            recheck = UInt64(0)
            if !isnothing(guard) && r ≤ tolerance
                # После замены LA пересчитываем все 15 невязок до счётчика сходимости.
                t3 = time_ns()
                replaced = _guarded_la_commit!(guard,view(new,:,:,:,:,2),occ,last_dressed.μ,thermal_energy)
                recheck = time_ns()-t3
                if replaced
                    residual = _thermal_weighted_residual(src,new,p,pv;collapse_local=spectral_scatter)
                    r = maximum(residual)
                end
            end
            isfinite(r) || error("nonfinite collision residual")
            record = (;cycle,iteration,μ=last_dressed.μ,number=last_dressed.number,
                projected=last_dressed.projected,r_sigma=r,
                dyson_seconds=(t1-start)*1e-9,collision_seconds=(t2-t1+recheck)*1e-9,
                residual_seconds=(time_ns()-t2-recheck)*1e-9)
            if !isnothing(guard)
                record = (;record...,la_check=guard.stats.last)
            end
            push!(history,record)
            observe((;stage=:dress,record...))
            passes = r ≤ tolerance ? passes+1 : 0
            dressed_converged = passes ≥ 3
            if dressed_converged || iteration == max_dress
                src,new = new,src
                break
            end
            _thermal_mix!(src,new,mix)
            if cycle ≤ warm_cycles && iteration == poisson_interval
                early = true
                break
            end
        end
        (isnothing(electrostatics) || !(dressed_converged || early)) && break
        (;profiles,grids,scales) = electrostatics
        used = _thermal_gauss(electrostatics,potential,last_dressed.profile)
        trial,ζ,linear_residual,neutrality = RefOps.solve_periodic_poisson(
            profiles,grids,scales,last_dressed.profile ./ grids.wˣ)
        change = maximum(abs,trial-potential)
        r_sigma = last(history).r_sigma
        if r_sigma > 4previous_r || change > 4previous_change || !early
            warm_cycles = 0
        end
        previous_r,previous_change = r_sigma,change
        record = (;cycle,change,ζ,linear_residual,used...,early,r_sigma)
        push!(outer,record)
        observe((;stage=:poisson,record...))
        poisson_converged = dressed_converged && change ≤ poisson_tolerance && linear_residual ≤ 1e-9 &&
            neutrality ≤ 1e-10 && _thermal_gauss_passed(used)
        (poisson_converged || cycle == poisson_steps) && break
        potential .+= poisson_mix.*(trial.-potential)
        sites = repeat(potential,length(p.geo.offsets))
        mul!(hartree,p.geo.modes',sites.*p.geo.modes)
    end
    spectral_scatter && _thermal_occupations!(occ,p,last_dressed.μ,thermal_energy)
    construction = _thermal_moments(p,src,occ,last_dressed.μ,thermal_energy)
    free = NamedTuple[]
    for iteration in 1:free_steps
        report = _thermal_free!(occ,new,p,src,pv,constant,last_dressed.μ,
            thermal_energy,eta,hartree;mode_sink=iteration==free_steps ? mode_sink : nothing,
            spectral_sink=iteration==free_steps ? spectral_sink : nothing,
            vertices=packed_kinetics && iteration<free_steps ? vertices : nothing,stride)
        if !isnothing(electrostatics)
            gauss = _thermal_gauss(electrostatics,potential,report.profile)
            poisson_converged &= _thermal_gauss_passed(gauss)
            (;profiles,grids,scales) = electrostatics
            trial = first(RefOps.solve_periodic_poisson(profiles,grids,scales,report.profile ./ grids.wˣ))
            report = (;report...,gauss=(;gauss...,change=maximum(abs,trial-potential)))
        end
        push!(free,report)
        observe((;stage=:free,iteration,raw_sheet_cm2=report.raw_sheet_cm2,
            r_lesser=report.r_lesser,r_sigma=maximum(report.r_sigma_R_L_U),
            max_current_A_cm2=maximum(abs,report.current_A_cm2)))
        iteration==free_steps && !isnothing(used_sink) && used_sink(src,pv,density)
        src,new=new,src
    end
    result = (;initial,history,outer,potential,construction,last_dressed,dressed_converged,
        poisson_converged,free,source=src,occupation=occ)
    return isnothing(guard) ? result : (;result...,la_guard=_guarded_la_info(guard))
end
