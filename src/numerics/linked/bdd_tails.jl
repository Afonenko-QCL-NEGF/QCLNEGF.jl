export linked_bdd_tail_audit

# Каждый полюс относится ровно к одной области. На самой границе
# приоритет имеет исходное окно. За панелями сохраняем оба хвоста.
function _bdd_pole_region(x,E)
    a,b = E.bounds
    c,d = E.limits
    return x < c ? 4 : x < a ? 2 : x <= b ? 1 : x <= d ? 3 : 5
end

# Интеграл ядра Пуассона на той же полосе сравниваем с суммой по
# фактическим узлам. Высота пробы не входит ни в H, ни в заполнение.
function _bdd_probe_mass(E,Y,energy,height)
    a,b = E.bounds
    c,d = E.limits
    exact = zeros(size(Y,1),size(Y,1),3)
    sampled = similar(exact)
    for (j,(lo,hi)) in enumerate(((a,b),(c,a),(b,d)))
        integral = zeros(length(energy))
        rule = zeros(length(energy))
        for (i,x) in pairs(energy)
            integral[i] = atan(height*(hi-lo),height^2+(lo-x)*(hi-x))/π
            for h in eachindex(E.nodes)
                _bdd_pole_region(E.nodes[h],E)==j || continue
                rule[i] += E.weights[h]*height/(π*((E.nodes[h]-x)^2+height^2))
            end
        end
        exact[:,:,j] .= (Y .* transpose(integral))*Y'
        sampled[:,:,j] .= (Y .* transpose(rule))*Y'
    end
    return (;height,exact,sampled,error=norm(sampled-exact))
end

function _bdd_tail_spectrum(chain,U,diagonal,μ,kT,probes,E)
    (;frame,periods,links,hop,left,right) = chain
    nz,r = size(frame)
    d = repeat(diagonal+U,periods)
    d[1] += left
    d[end] += right
    h = repeat([links;hop],periods)
    pop!(h)
    rows = (periods÷2)*nz .+ (1:nz)
    (;energy,centre,residual) = _matsubara_spectrum(d,h,rows)
    Y = frame'*centre
    F = [_thermal_pair(x,μ,kT) for x in energy]
    regions = [_bdd_pole_region(x,E) for x in energy]
    mass = zeros(r,r,5)
    occupied = zeros(nz,5)
    for j in 1:5
        ids = findall(==(j),regions)
        mass[:,:,j] .= Y[:,ids]*Y[:,ids]'
        occupied[:,j] .= abs2.(centre[:,ids])*first.(F[ids])
    end
    # Моменты разложения G на бесконечности сверяем с H и H²
    # непосредственно. В H² остаются обе связи с соседями.
    P = zeros(length(d),r)
    P[rows,:] .= frame
    HP = SymTridiagonal(d,h)*P
    direct = (Matrix{Float64}(I,r,r),P'*HP,HP'*HP)
    moments = (Y*Y',(Y .* energy')*Y',(Y .* (energy.^2)')*Y')
    error = ntuple(j->norm(moments[j]-direct[j])/max(1.,norm(direct[j])),3)
    dispersion = 0.
    for z in probes
        A = Tridiagonal(complex.(-h),z .- d,complex.(-h))
        G = P'*(A \ P)
        KK = (Y ./ transpose(z .- energy))*Y'
        dispersion = max(dispersion,norm(G-KK)/max(1.,norm(G)))
    end
    quadrature = _bdd_probe_mass(E,Y,energy,imag(first(probes)))
    all(isfinite,(error...,residual,dispersion,quadrature.error)) && all(isfinite,occupied) ||
        throw(ArgumentError("нечисловая мера внешних полюсов БДД"))
    return (;energy,Y,F,regions,mass,occupied,moments,error,residual,dispersion,quadrature)
end

# Парные матрицы рассеяния и множители полюсов те же, что на мнимой
# оси. Для известного конечного спектра не нужна аппроксимация переноса.
function _bdd_tail_operator(v,Ω)
    nz,nk = length(v.alloy),length(v.weights_k)
    covariance = _matsubara_kernels((;nz,nk,v))
    shifts = [v.la.step.*(0:length(v.la.emission)-1);Ω]
    return (;frame=real.(v.coordinate_frame),wk=v.weights_k,shifts,covariance,
        probes=real.(v.interface_probes),interfaces=v.interface_pair,alloy=v.alloy,
        v.interface,v.interface_covariance,v.reduced)
end

function _bdd_tail_response!(X,states,inner,z,shift,kT,part)
    # Две доли для знаменателей z−ε+Ω и z−ε−Ω. Суммарная
    # интенсивность уже входит в ковариацию каждого канала.
    t = exp(-shift/kT)
    fill!(X,0.)
    active = false
    for (i,s) in pairs(states)
        groups = i in inner ? (1,2,2,5,5) : (3,4,4,5,5)
        w = zeros(ComplexF64,length(s.energy))
        selected = false
        for j in eachindex(w)
            iszero(part) || groups[s.regions[j]] == part || continue
            f,b = s.F[j]
            y = z-s.energy[j]
            w[j] = ((f+t*b)/(y+shift)+(b+t*f)/(y-shift))/(1+t)
            selected = true
        end
        selected || continue
        active = true
        mul!(view(X,:,:,i),s.Y .* transpose(w),transpose(s.Y))
    end
    return active
end

function _bdd_tail_action!(S,work,op,X,a)
    for part in 1:2
        Y = part==1 ? real.(X) : imag.(X)
        if a==1
            _matsubara_static!(S,work,op,Y,1,part)
        else
            _matsubara_lift!(work,op.frame,Y)
            channel = a==length(op.shifts) ? 1 : 2
            _matsubara_shell!(S,work,op,op.covariance,a,1,part,channel)
        end
    end
end

@views function _bdd_tail_terms(op,states,panels,probes,kT)
    r,nk = size(op.frame,2),length(op.wk)
    work = _matsubara_scratch(op,1)
    X = zeros(ComplexF64,r,r,nk)
    S = zeros(ComplexF64,r,r,1,nk,5)
    terms = zeros(ComplexF64,r,r,length(probes),length(panels.indices),5,5)
    for (e,z) in pairs(probes), region in 1:5
        fill!(S,0.)
        for (a,shift) in pairs(op.shifts)
            _bdd_tail_response!(X,states,panels.k_prime.inner,z,shift,kT,region) || continue
            _bdd_tail_action!(S,work,op,X,a)
        end
        terms[:,:,e,:,:,region] .= S[:,:,1,panels.indices,:]
    end
    return terms
end

# При z=iR вклад линии x в Re(zΣ) имеет множитель R²/(R²+x²).
# Для R ≥ 2²² max|x| его отличие от единицы не больше 2⁻⁴⁴.
# Независимое значение коэффициента 1/z получаем действием всех
# пространственных вершин на единицу, без полюсов и заполнений.
function _bdd_sigma_moment(op,states,panels,kT)
    r,nk = size(op.frame,2),length(op.wk)
    radius = maximum(s->maximum(abs,s.energy),states) + maximum(op.shifts)
    z = im*ldexp(max(1.,radius),22)
    work = _matsubara_scratch(op,1)
    exact = zeros(ComplexF64,r,r,1,nk,5)
    check = zero(exact)
    unit = repeat(Matrix{ComplexF64}(I,r,r),1,1,nk)
    X = similar(unit)
    for (a,shift) in pairs(op.shifts)
        _bdd_tail_action!(exact,work,op,unit,a)
        _bdd_tail_response!(X,states,panels.k_prime.inner,z,shift,kT,0)
        _bdd_tail_action!(check,work,op,X,a)
    end
    coefficient = real.(exact[:,:,1,panels.indices,:])
    measured = real.(z .* check[:,:,1,panels.indices,:])
    error = maximum(zip(eachslice(coefficient;dims=(3,4)),eachslice(measured;dims=(3,4)))) do (a,b)
        norm(a-b)/max(1.,norm(a))
    end
    return (;coefficient,measured,frequency=imag(z),error)
end

@views function _bdd_tail_rebuild(chain,U,terms,probes)
    Q = chain.frame
    r,_,n,nk = size(terms)[1:4]
    sigma = zeros(ComplexF64,r,r,n,nk,3)
    green = similar(sigma)
    residual = reciprocity = 0.
    min_psd = Inf
    w = zeros(ComplexF64,r,r)
    for (e,z) in pairs(probes), k in 1:nk
        for (j,stop) in enumerate((1,4,5))
            σ = sigma[:,:,e,k,j]
            for b in 1:stop, a in 1:5
                σ .+= terms[:,:,e,k,a,b]
            end
            # В каждом варианте решается вся цепь с новой Σ и прежней U.
            system = _bdd_audit_system(chain,chain.periods,k,z,U,Q*σ*Q')
            G,err = _bdd_audit_block(system)
            green[:,:,e,k,j] .= Q'*G*Q
            residual = max(residual,err)
            for block in (σ,green[:,:,e,k,j])
                gap,floor = _matsubara_reciprocity!(w,block)
                reciprocity = max(reciprocity,gap)
                min_psd = min(min_psd,floor)
            end
        end
    end
    delta_real_sigma = real.(sigma[:,:,:,:,2]-sigma[:,:,:,:,1])
    delta_green = green[:,:,:,:,2]-green[:,:,:,:,1]
    return (;sigma,green,delta_real_sigma,delta_green,residual,reciprocity,min_psd)
end

function _bdd_tail_inputs(chain,panels,v,U,μ,kT,Ω,probes)
    (;energy,k,k_prime,source_grids) = panels
    (;frame,periods,diagonal,links,left,right,hop) = chain
    la = v.la
    isnothing(la) && throw(ArgumentError("для контроля пяти каналов БДД нужен неупругий LA"))
    _bdd_check_panel(energy,false)
    _bdd_check_panel(k,true)
    _bdd_check_panel(k_prime,true)
    nz,r = size(frame)
    nk = length(k.inner)
    size(diagonal)==(nz,nk) && nk >= 2 && length(links)==nz-1 &&
        U isa AbstractVector{<:Real} && length(U)==nz ||
        throw(DimensionMismatch("цепь, радиусы и потенциал БДД не согласованы"))
    periods isa Int && isodd(periods) && periods >= 3 && all(isfinite,(left,right,hop)) &&
        all(a->all(isfinite,a),(links,diagonal,U)) && isreal(frame) &&
        norm(frame'*frame-I,Inf) <= 1e-12 ||
        throw(ArgumentError("неверная открытая цепь БДД"))
    _field_centres(chain,source_grids)
    k_prime.nodes == la.radii && k_prime.weights == v.weights_k == la.weights_k &&
        source_grids.x == la.sites && source_grids.wˣ == la.widths &&
        source_grids.ε == la.energy && frame == v.coordinate_frame == la.frame &&
        panels.indices == _bdd_source_indices(k,k_prime) ||
        throw(ArgumentError("ядра не согласованы с радиусами, весами, ячейками или Q"))
    all(iszero,v.acoustic) && all(x->isfinite(x) && x>=0,v.alloy) &&
        all(x->isfinite(x) && x>=0,v.interface_pair) && issymmetric(v.interface_pair) &&
        isreal(v.interface_probes) && all(isfinite,v.interface_probes) ||
        throw(ArgumentError("некорректные ядра БДД или двойной учёт LA"))
    all(isfinite,(μ,kT,Ω)) && kT>0 && Ω>0 &&
        isapprox(la.kT,kT;rtol=64eps(Float64)) && isapprox(Ω,la.stride*la.step;rtol=64eps(Float64)) &&
        (isapprox(v.bose,inv(expm1(Ω/kT));rtol=64eps(Float64)) || all(iszero,v.lo_covariance)) ||
        throw(ArgumentError("для спектральной подстановки нужна одна тепловая ванна"))
    probes isa AbstractVector && !isempty(probes) &&
        all(z->isfinite(z) && imag(z)>0 && first(energy.bounds)<=real(z)<=last(energy.bounds),probes) ||
        throw(ArgumentError("пробы должны лежать над исходным энергетическим окном"))
end

function _bdd_tail_budget(chain,panels,v,nprobes)
    z,r = big.(size(chain.frame))
    m = z*chain.periods
    nk = big(length(panels.k_prime.nodes))
    nt = big(length(panels.k.nodes))
    n = length(panels.k.inner)
    # Одна диагонализация или плотная факторизация за раз, сохранённые
    # вычеты, пространственные ядра, разложение Σ и три решения Дайсона.
    solve = 16*(6m^2+12m*z)
    states = 8*(nk+nt)*((r+6)*m+16r^2+5z)
    covariance = 8z^2*(length(v.la.emission)+2)*(nk*(nk+1)÷2)
    buffers = 16*(nk*(z^2+24r^2+size(v.interface_probes,1))+8z^2)
    result = 16r^2*n*nprobes*36
    return solve+states+covariance+buffers+result
end

function _bdd_tail_diagonal(chain,k)
    x = k.nodes[k.inner]
    if hasproperty(chain,:radial)
        (;radial) = _bdd_radial_geometry(chain,x,chain.radial.weights)
        return u->radial.base .+ u^2 .* radial.slope
    end
    d = chain.diagonal
    slope = (d[:,end]-d[:,1]) ./ (last(x)^2-first(x)^2)
    all(t->isfinite(t) && t>0,slope) || throw(ArgumentError("неверная поперечная масса БДД"))
    predicted(u) = d[:,1] + (u^2-first(x)^2).*slope
    all(j->isapprox(predicted(x[j]),d[:,j];rtol=128eps(Float64)),eachindex(x)) ||
        throw(ArgumentError("поперечная энергия расходится с радиальной осью БДД"))
    return predicted
end

"""
    linked_bdd_tail_audit(chain,panels,kernels; potential,mu,thermal_energy,
                          phonon_energy,probes,max_bytes)

Контроль одного теплового обновления от свободной открытой БДД с заданным
потенциалом. `panels` постройте через [`linked_bdd_panels`](@ref), ядра
со включённым неупругим LA соберите на `panels.source_grids`. Вектор
`probes` задаёт комплексные энергии в верхней полуплоскости над исходным
окном. Все энергии, включая U и μ, в E₀.

В `target` для каждого k возвращены точные полюса конечной цепи, матричные
массы в Q и заселённости по ячейкам без радиального веса и спина. `profile`
включает веса k. В `terms` раздельны пять каналов и пять областей источника.
`rebuild` содержит Σ и новые проекции G во внутренних узлах k при том же U.
Статус `:conditional` относится только к невязкам этого контроля.
При нехватке памяти для основных массивов возвращается `:budget`.
"""
function linked_bdd_tail_audit(chain,panels,kernels::LocalCollisionKernels;
        potential,mu::Real,thermal_energy::Real,phonon_energy::Real,probes,max_bytes::Int)
    max_bytes >= 0 || throw(ArgumentError("отрицательный бюджет памяти БДД"))
    μ,kT,Ω = Float64.((mu,thermal_energy,phonon_energy))
    _bdd_tail_inputs(chain,panels,kernels,potential,μ,kT,Ω,probes)
    bytes = _bdd_tail_budget(chain,panels,kernels,length(probes))
    budget = (;max_bytes,required_bytes=bytes)
    bytes <= max_bytes || return (;status=:budget,budget,physical_validation=:pending)
    (;energy,k,k_prime) = panels
    U,z = Float64.(potential),collect(ComplexF64,probes)
    predicted = _bdd_tail_diagonal(chain,k)
    poles(x) = _bdd_tail_spectrum(chain,U,predicted(x),μ,kT,z,energy)
    # Для общих радиусов используем ровно исходные диагонали.
    target = [i in k.inner ? _bdd_tail_spectrum(chain,U,chain.diagonal[:,i],μ,kT,z,energy) :
        poles(k.nodes[i]) for i in eachindex(k.nodes)]
    source = map(eachindex(k_prime.nodes)) do i
        j = searchsortedfirst(panels.indices,i)
        j<=length(panels.indices) && panels.indices[j]==i ? target[j] : poles(k_prime.nodes[i])
    end
    profile = zeros(length(U),5,2)
    for (i,s) in pairs(target)
        view(profile,:,:,i in k.inner ? 1 : 2) .+= k.weights[i] .* s.occupied
    end
    op = _bdd_tail_operator(kernels,Ω)
    sigma_moment = _bdd_sigma_moment(op,source,panels,kT)
    terms = _bdd_tail_terms(op,source,panels,z,kT)
    rebuild = _bdd_tail_rebuild(chain,U,terms,z)
    states = Iterators.flatten((target,source))
    check = (;moments=maximum(s->maximum(s.error),states),sigma_moment=sigma_moment.error,
        dispersion=maximum(s->s.dispersion,states),eigen_residual=maximum(s->s.residual,states),
        rebuild.residual,rebuild.min_psd,rebuild.reciprocity)
    all(isfinite,profile) && all(isfinite,values(check)) || error("нечисловая проверка БДД")
    status = max(check.moments,check.sigma_moment,check.dispersion,check.residual,check.eigen_residual) <= 1e-10 ?
        :conditional : :unresolved
    return (;status,budget,check,probes=z,target,source,profile,terms,sigma_moment,rebuild,
        regions=(:inner,:lower,:upper,:below,:above),channels=COLLISION_CHANNELS,
        contributions=(:inner,:energy,:k_prime,:joint,:uncovered),
        variants=(:inner,:extended,:all_energy),physical_validation=:pending)
end
