# Для всех наблюдаемых одна мера и один вход до расчёта Пуассона.
# Энергия в E₀, ток в А/см², мощность в Вт/см². Нормировка плотности
# на целевой лист делается один раз, отдельно от меры для тока.
function _field_split_weights(rule,μ,kT,stride)
    (;pad,step,first,phase,y,cut,tau) = rule
    n = rule.length
    lower = [complex(j+phase)*step for j in first-pad:first+n+pad-1]
    upper = lower .+ im*(y*step)
    0<y*step<π*min(tau,kT) || throw(ArgumentError("верхняя линия пересекает полюс"))
    f = _contour_fermi.((real.(lower).-μ)./kT)
    fb = _contour_fermi.((μ.-real.(lower))./kT)
    # F+B=f. Та же гладкая отсечка F, что и при проверке нуля.
    B = f .* _contour_fermi.((real.(lower).-cut)./tau)
    F = f .* _contour_fermi.((cut.-real.(lower))./tau)
    fy = _contour_fermi.((upper.-μ)./kT)
    By = fy .* _contour_fermi.((upper.-cut)./tau)
    Fy = fy .* _contour_fermi.((cut.-upper)./tau)
    centre = pad+1:pad+n
    return (;lower,upper,f,fb,B,F,By,Fy,centre,step,stride,voltage=step*stride)
end

function _field_density(p,w,lo,hi)
    n,h = lo.kinetics[1].density,lo.kinetics[2].density
    T = zeros(p.nz,p.nk)
    D,direct = similar(T),similar(T)
    fill!(D,0.)
    fill!(direct,0.)
    for k in 1:p.nk, e in w.centre
        a = p.spin_degeneracy*p.wk[k]*w.step/(2π*p.target_dimless)
        for i in 1:p.nz
            T[i,k] -= 2a*imag(w.Fy[e]*hi.diagonal[i,e,k])
            D[i,k] += a*((w.fb[e]+w.B[e])*n[i,e,k]-w.F[e]*h[i,e,k])
            direct[i,k] += a*n[i,e,k]
        end
    end
    by_ring = T+D
    charge = (;profile=vec(sum(by_ring;dims=2)),by_ring,number=sum(by_ring),
        thermal=sum(T),correction=sum(D),direct_number=sum(direct),
        direct_difference=norm(by_ring-direct,1))
    iszero(w.stride) || return charge
    # F — действительная доля с той же отсечкой, что и на верхнем контуре.
    # A получаем из скачка G независимо от обеих кинетических компонент.
    FA = zeros(p.nz,p.nk)
    for k in 1:p.nk, e in w.centre
        a = p.spin_degeneracy*p.wk[k]*w.step/(2π*p.target_dimless)
        for i in 1:p.nz
            FA[i,k] -= 2a*w.F[e]*imag(lo.diagonal[i,e,k])
        end
    end
    return (;charge...,zero_measure=(;T=vec(T),D=vec(D),I=vec(direct),FA=vec(FA)))
end

# Меняем долю между двумя положительными источниками только при подготовке.
# Суммарная ширина и R неизменны, поэтому производная числа точна и учитывает
# также инжекцию обоих соседей. Сохраняем число до вмешательства.
function _field_prepare(p,w,X,lo,hi,fit)
    raw = _field_density(p,w,lo,hi)
    err = raw.number-1
    if !fit || abs(err)<=1e-14
        return X,raw,(;before=err,amount=0.,response=0.)
    end
    ix = err>0 ? 1 : 2
    v = lo.kinetics[ix+2]
    response = 0.
    for k in 1:p.nk, e in w.centre, i in 1:p.nz
        response += p.spin_degeneracy*p.wk[k]*w.step*v.density[i,e,k]/(2π*p.target_dimless)
    end
    amount = -err/response
    response>1e-12 && isfinite(amount) && abs(amount)<=1 ||
        error("невозможен перенос при фиксированной ширине")
    N,P = copy(X.n),copy(X.p)
    for k in 1:p.nk, (j,e) in enumerate(w.centre), b in 1:p.r, a in 1:p.r
        shift = amount*(ix==1 ? w.fb[e]*N[a,b,j,k] : w.f[e]*P[a,b,j,k])
        N[a,b,j,k] += shift
        P[a,b,j,k] -= shift
    end
    for name in (:green,:density,:flow)
        first = getproperty(lo.kinetics[1],name)
        last = getproperty(lo.kinetics[2],name)
        delta = getproperty(v,name)
        first .+= amount .* delta
        last .-= amount .* delta
    end
    fixed = _field_density(p,w,lo,hi)
    abs(fixed.number-1)<=1e-11 || error("ошибка линейного отклика листа")
    return (;X...,n=N,p=P),fixed,(;before=err,amount,response)
end

function _field_moments(p,w,chain,lo,hi,used,fresh)
    n,h = lo.kinetics[1],lo.kinetics[2]
    last = p.nz+1
    current,direct,flux = ntuple(_->zeros(last),3)
    seam = zeros(length(w.centre),2)
    collision = zeros(length(w.centre),2)
    power = zeros(2)
    for k in 1:p.nk, (j,e) in enumerate(w.centre)
        a = p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
        energy = (real(w.lower[e])-w.voltage/2)*p.energy_scale_eV
        for i in 1:last
            L = n.flow[i,e,k]
            if i==1 || i==last
                d = i==1 ? -2a*L : 2a*L
                seam[j,i==1 ? 1 : 2] += d
                y = d
            else
                factor = 2a*chain.links[i-1]
                d = factor*L
                T = w.Fy[e]*hi.anti[i-1,e,k]
                y = factor*((w.fb[e]+w.B[e])*L-w.F[e]*h.flow[i,e,k]+real(T))
                # На верхней линии берём Re[(z−V/2)T]. Вклад
                # −Im(z)Im(T) отсутствует только на действительных швах.
                flux[i] -= factor*p.energy_scale_eV*imag(w.upper[e])*imag(T)
            end
            current[i] += y
            direct[i] += d
            flux[i] += y*energy
        end
        for (t,S) in enumerate((used,fresh))
            b = real(dot(view(S.n,:,:,j,k),view(h.green,:,:,e,k))-
                dot(view(S.p,:,:,j,k),view(n.green,:,:,e,k)))
            collision[j,t] += a*b
            power[t] += a*energy*b
        end
    end
    # Согласование на смещённом шве и непрерывность на одинаковой
    # энергии — разные измерения.
    step = w.stride
    ne = size(seam,1)
    mismatch = sum(abs((1<=i<=ne ? seam[i,2] : 0.)-
        (1<=i+step<=ne ? seam[i+step,1] : 0.)) for i in min(1,1-step):max(ne,ne-step))
    defect = seam[:,2]-seam[:,1]-collision[:,1]
    field = w.voltage*p.energy_scale_eV*current[1]
    balance = (;spread=maximum(current)-minimum(current),seam_L1=mismatch,
        continuity_L1=norm(defect,1),collision_used=sum(collision[:,1]),
        collision_fresh=sum(collision[:,2]),energy_continuity=flux[end]-flux[1]-power[1],
        seam_power=field+flux[end]-flux[1],field,used=power[1],fresh=power[2],
        field_plus_used=field+power[1],field_plus_fresh=field+power[2])
    return (;current,direct,flux,seam,collision,balance)
end

function _field_norm_ratio(A,B,w)
    a = b = d = 0.
    for k in eachindex(w)
        x = selectdim(A,4,k)
        y = selectdim(B,4,k)
        for j in eachindex(x,y)
            d += w[k]*abs2(x[j]-y[j])
            a += w[k]*abs2(x[j])
            b += w[k]*abs2(y[j])
        end
    end
    return sqrt(d/max(a,b,floatmin(Float64)))
end

function _field_spectrum(p,w,G)
    r = p.r
    result = zeros(p.nk)
    for k in 1:p.nk
        A = zeros(ComplexF64,r,r)
        for e in w.centre
            v = view(G,:,:,e,k)
            A .+= (im*w.step/(2π)) .* (v .- v')
        end
        result[k] = norm(A-I)/sqrt(r)
    end
    return result
end
