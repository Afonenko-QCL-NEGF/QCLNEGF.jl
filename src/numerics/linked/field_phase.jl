export linked_field_phase, linked_field_rule, linked_field_quadrature

_phase_unresolved(reason,ring,index) = (;status=:unresolved,reason,ring,index)

# При неразрешимом ранге доли в ядре Γ не заданы. Не дополняем их
# произвольным заполнением и не регуляризуем матрицу малой константой.
function _phase_root(a,inverse)
    λ,V = eigen(Hermitian((a+a')/2))
    first(λ)>64length(λ)*eps(Float64)*last(λ) && last(λ)>0 || return nothing
    d = inverse ? inv.(sqrt.(λ)) : sqrt.(λ)
    return (;value=(V.*transpose(d))*V',ratio=first(λ)/last(λ))
end

# Обе матричные функции заданы в общем ортонормированном базисе.
# Вычисление I−F через Sᵖ сохраняет малую долю даже там, где F округлена до I.
@views function _phase_fractions(total,r,k)
    ne = size(total,3)
    V = Array{ComplexF64}(undef,r,r,2,ne)
    f = Array{Float64}(undef,r,2,ne)
    sn,sp = ntuple(_->Matrix{ComplexF64}(undef,r,r),2)
    ratio = 1.
    for e in 1:ne
        unpack_hermitian!(sn,total[:,1,e])
        unpack_hermitian!(sp,total[:,2,e])
        root = _phase_root(sn+sp,true)
        isnothing(root) && return _phase_unresolved(:singular_gamma,k,e)
        ratio = min(ratio,root.ratio)
        n,h = (root.value*a*root.value' for a in (sn,sp))
        norm(n+h-I) <= 1e-10*sqrt(r) || return _phase_unresolved(:invalid_fraction,k,e)
        for (c,a) in enumerate((n,h))
            λ,U = eigen(Hermitian((a+a')/2))
            first(λ)>=-1e-10 && last(λ)<=1+1e-10 || return _phase_unresolved(:invalid_fraction,k,e)
            f[:,c,e] .= clamp.(λ,0.,1.)
            V[:,:,c,e] .= U
        end
    end
    return (;status=:ok,V,f,ratio)
end

# f/(f+(1−f)exp(δ)) без растущей экспоненты и с обоими точными пределами.
@inline function _phase_odds(f,δ)
    (iszero(f) || isone(f)) && return f
    a = exp(-abs(δ))
    return δ>0 ? f*a/(f*a+(1-f)) : f/(f+(1-f)*a)
end

@views function _phase_pair!(A,B,work,pair,knots,left,phase,step_kT,ne)
    fill!(A,0.)
    fill!(B,0.)
    cubic = 1<left<ne-1
    offsets = cubic ? (-1:2) : (0:1)
    m = Int(phase<0)
    for j in offsets
        i = left+j
        1<=i<=ne || continue
        # При t≈0 сохраняем малый остаток в (1+t)−1. На внешнем
        # скосе единственный вклад уже масштабирован шапкой в Γ.
        w = left in (0,ne) ? 1. : prod((phase+(m-z))/(j-z) for z in offsets if z!=j)
        fill!(pair,0.)
        for (c,dst) in enumerate((A,B))
            U = knots.V[:,:,c,i]
            δ = (c==1 ? 1 : -1)*(phase+(m-j))*step_kT
            for b in axes(U,2)
                u = _phase_odds(knots.f[b,c,i],δ)
                t = cubic ? sqrt(u) : u
                for a in axes(U,1)
                    work[a,b] = t*U[a,b]
                end
            end
            mul!(pair,work,cubic ? work' : U',1.,1.)
            mul!(dst,work,U',w,1.)
        end
        # При большом |δ| округление большей доли к единице может
        # нарушить взаимодополнение ещё до интерполяции. Нормировка
        # конечной суммы к Γ скрыла бы эту потерю информации.
        for b in axes(pair,1)
            pair[b,b] -= 1
        end
        norm(pair)<=1e-10*sqrt(size(pair,1)) || return nothing
    end
    return cubic
end

# Ретардированная часть в trip уже содержит исходный PV, константу и
# −iΓ/2. Обновляются только iSⁿ и −iSᵖ. Оба внешних скоса учитываются и
# в сдвинутых соседних периодах, за скосами остаётся одна дисперсия.
@views function _phase_transport!(trip,knots,phase,step_kT,central,k)
    r,ne = size(trip,1),length(central)
    A,B,work,pair = ntuple(_->zeros(ComplexF64,r,r),4)
    peak = 0.
    for row in axes(trip,4)
        e = row-first(central)+1
        left = e-Int(phase<0)
        0<=left<=ne || continue
        index = clamp(e,1,ne)
        Γ = im.*(trip[:,:,3,row].-trip[:,:,2,row])
        root = _phase_root(Γ,false)
        isnothing(root) && return _phase_unresolved(:singular_gamma,k,index)
        cubic = _phase_pair!(A,B,work,pair,knots,left,phase,step_kT,ne)
        isnothing(cubic) && return _phase_unresolved(:invalid_fraction,k,index)
        normalizer = _phase_root(cubic ? A*A'+B*B' : A+B,true)
        isnothing(normalizer) && return _phase_unresolved(:singular_normalizer,k,index)
        Y = root.value*normalizer.value
        sn,sp = if cubic
            L,H = Y*A,Y*B
            L*L',H*H'
        else
            Y*A*Y',Y*B*Y'
        end
        peak = max(peak,norm(sn+sp-Γ)/norm(Γ))
        peak<=1e-10 || return _phase_unresolved(:gamma_closure,k,index)
        trip[:,:,2,row] .= im.*sn
        trip[:,:,3,row] .= -im.*sp
    end
    return (;status=:ok,peak)
end

# В узлах делить на Γ не требуется. Нулевой ранг оставляем в отчёте.
@views function _phase_nodal_ratio(total,r)
    width = zeros(ComplexF64,r,r)
    return minimum(axes(total,3)) do i
        unpack_hermitian!(width,total[:,1,i]+total[:,2,i])
        λ = eigvals!(Hermitian(width))
        iszero(last(λ)) ? 0. : first(λ)/last(λ)
    end
end

@views function _phase_ring!(applied,occ,p,src,k,plan,central,phase,kT,energy,metric,hartree,mode_sink)
    total = dropdims(sum(src[:,:,:,k,:];dims=4);dims=4)
    knots = iszero(phase) ? nothing : _phase_fractions(total,p.r,k)
    isnothing(knots) || knots.status===:ok || return knots
    anchor = dropdims(sum(p.const_by_channel[:,:,k,:];dims=3);dims=3)
    trip = sample_packed_ring(plan,total,anchor;compact=true)
    peak = 0.
    if iszero(phase)
        applied[:,:,:,k] .= total
        ratio = _phase_nodal_ratio(total,p.r)
    else
        ratio = knots.ratio
        check = _phase_transport!(trip,knots,phase,first(p.we)/kT,central,k)
        check.status===:ok || return check
        peak = check.peak
        for e in 1:p.ne
            pack_hermitian!(applied[:,1,e,k],-im.*trip[:,:,2,central[e]])
            pack_hermitian!(applied[:,2,e,k],im.*trip[:,:,3,central[e]])
        end
    end
    ring = _field_ring!(occ,p,k,p.h[:,:,k]+hartree,trip,plan.rows,metric,mode_sink,nothing,energy)
    return (;status=:ok,ring...,min_gamma_ratio=ratio,max_gamma_error=peak)
end

function _phase_residual(p,used,fresh,integral,weight)
    fro = pack_fro_weights(p.r)
    old_trace,new_trace = zeros(3),zeros(3)
    residual = zeros(3)
    for c in 1:3
        cols = c==3 ? (1:2) : (c:c)
        scale = max(maximum(abs,view(used,:,cols,:,:)),maximum(abs,view(fresh,:,cols,:,:)))
        iszero(scale) && continue
        num = old = new = 0.
        @inbounds for k in 1:p.nk, e in 1:p.ne, i in eachindex(fro)
            a = c==3 ? used[i,1,e,k]+used[i,2,e,k] : used[i,c,e,k]
            b = c==3 ? fresh[i,1,e,k]+fresh[i,2,e,k] : fresh[i,c,e,k]
            w = p.weights[e,k]
            if i<=p.r
                old_trace[c] += w*a
                new_trace[c] += w*b
            end
            num += w*fro[i]*abs2((a-b)/scale)
            old += w*fro[i]*abs2(a/scale)
            new += w*fro[i]*abs2(b/scale)
        end
        residual[c] = iszero(num) ? 0. : sqrt(num/max(old,new))
        if !isnothing(integral)
            # Общий масштаб для трёх квадратов каждой компоненты.
            # Никакая физическая норма не возводится в квадрат до деления.
            peak = max(integral[1,c],scale)
            prior = abs2(integral[1,c]/peak)
            factor = weight*abs2(scale/peak)
            integral[1,c] = peak
            for (i,u) in enumerate((num,old,new))
                integral[i+1,c] = prior*integral[i+1,c]+factor*u
            end
        end
    end
    return (;r_source_n_p_gamma=residual,used_trace_n_p_gamma=old_trace,fresh_trace_n_p_gamma=new_trace)
end

"""
    linked_field_phase(p, src, phase; phonon_energy, kT, potential=nothing,
                       workers=Threads.nthreads(:default), mode_sink=nothing)

Проверить последний **применённый** источник свободного шага в точках
`p.en .+ phase*h`, где h — шаг ячейки. Допустимы все фазы строго внутри
(−1/2, 1/2), включая 0 для узловой сверки. Все энергии, включая kT и удержанный
потенциал Хартри, даны в единицах E₀. Мера по центрам ячеек, сдвиги
LO и LA и базис совпадают с [`linked_field_step`](@ref). Используется
общая температура активных фононных ванн.
Функция не меняет вход. Пробы не заменяют квадратуру и стационарное решение.

Ширина Γ и её главное значение следуют исходным линейным шапкам. Доли
Γ⁻¹ᐟ² Sⁿ Γ⁻¹ᐟ² и Γ⁻¹ᐟ² Sᵖ Γ⁻¹ᐟ² переносятся по закону изменения
отношения заполнений при данной температуре. Внутри интерполируются
матричные квадратные корни на четырёх узлах с восстановлением суммы Γ.
На крайних интервалах берутся положительные линейные комбинации долей.

При `status=:ok` результат содержит `applied`, `fresh`, `occupation` размера
rank² × 2 × E × k (суммарные Sⁿ/Sᵖ и локальные L/U) и `report`.
В `report.used` один суммарный канал, в `report.fresh` пять после прямой
подстановки. Токи в А/см², мощности в Вт/см², энергия `energy` в E₀.
В порядке Sⁿ, Sᵖ, Γ возвращаются следы с весами `p.weights` и относительные
невязки `r_source_n_p_gamma` в норме Фробениуса с той же мерой. Делитель
равен большей из двух норм. При двух нулях невязка равна нулю.

В `min_gamma_ratio` записан минимум λmin/λmax на исходных узлах,
в `max_gamma_error` максимум ‖Sⁿ+Sᵖ−Γ‖/‖Γ‖ по сдвинутым точкам с Γ≠0.
При ненулевом сдвиге для Γ и нормировочной матрицы нужно λmin/λmax > 64 rank ε
при машинном ε и λmax > 0. Для выхода собственных значений долей из
[0,1] и относительного нарушения их суммы в узлах и после температурного
переноса предел округления равен 10⁻¹⁰. При нулевом сдвиге доли не
вычисляются, для нулевой Γ в отчёт идёт отношение 0.
Если ранг Γ неразрешим или проверка долей и их суммы не пройдена,
возвращается только `(;status=:unresolved,reason,ring,index)` с нумерацией
от единицы. В этом случае все частичные данные `mode_sink` надо отбросить.
Наблюдатель имеет тот же интерфейс и ограничения, что `linked_field_step`.
"""
function linked_field_phase(p::LinkedProblem,src::AbstractArray{Float64,5},phase;
        phonon_energy,kT,potential=nothing,workers::Int=Threads.nthreads(:default),mode_sink=nothing)
    phase isa Real && !(phase isa Bool) && -.5<Float64(phase)<.5 &&
        iszero(phase)==iszero(Float64(phase)*first(p.we)) ||
        throw(ArgumentError("expected a representable energy shift strictly inside (-1/2,1/2) cells"))
    return _field_phase(p,src,Float64(phase),phonon_energy,kT,potential,workers,mode_sink,nothing,1.)
end

function _field_phase(p,src,phase,phonon_energy,kT,potential,workers,mode_sink,integral,weight)
    kT isa Real && !(kT isa Bool) && isfinite(kT) && kT>0 ||
        throw(ArgumentError("expected a positive thermal energy"))
    workers>0 || throw(ArgumentError("positive worker count required"))
    size(src)==(p.r^2,2,p.ne,p.nk,length(COLLISION_CHANNELS)) ||
        throw(DimensionMismatch("source must be rank² × LG × E × k × channel"))
    all(isfinite,src) || throw(ArgumentError("nonfinite collision source"))
    isapprox(p.v.bose,inv(expm1(phonon_energy/kT));rtol=64eps(Float64)) ||
        all(iszero,p.v.lo_covariance) || throw(ArgumentError("inconsistent optical temperature"))
    isnothing(p.v.la) || isapprox(p.v.la.kT,kT;rtol=64eps(Float64)) ||
        throw(ArgumentError("inconsistent acoustic temperature"))
    metric = spectral_completeness(p.geo)
    scale = norm(metric)
    isfinite(scale) && scale>0 || throw(ArgumentError("invalid spectral metric"))
    hartree = _field_hartree(p.geo,p.nz,potential)
    (;plan,central,stride,lo) = _field_plan(p,phonon_energy,phase)
    energy = p.en .+ phase*first(p.we)
    occ = zeros(p.r^2,2,p.ne,p.nk)
    applied = similar(occ)
    records = Vector{NamedTuple}(undef,p.nk)
    slots = min(p.nk,workers,Threads.nthreads(:default))
    N._production_worker_ranges!(p.nk,slots;nested=true) do _,lo_k,hi_k
        for k in lo_k:hi_k
            records[k] = _phase_ring!(applied,occ,p,src,k,plan,central,phase,kT,energy,metric,hartree,mode_sink)
        end
    end
    for record in records
        record.status===:ok || return record
    end
    channels = similar(src)
    scatter_packed!(channels,occ,p.v;workers,tile=p.ne)
    fresh = dropdims(sum(channels;dims=5);dims=5)
    used = _linked_moments(p,reshape(applied,size(applied)...,1),occ,nothing,workers,energy)
    moments = _linked_moments(p,channels,occ,nothing,workers,energy)
    profile = sum(r.profile for r in records)
    current = sum(r.current for r in records)
    flux = sum(r.energy_flux for r in records)
    seam = sum(r.seam for r in records)
    balance = _field_balance(p,current,flux,seam,stride,used,moments)
    report = (;phase,energy,voltage_cells=stride,lo_cells=lo,profile,
        raw_sheet_cm2=sum(profile)*p.density_scale,
        projected_sheet_cm2=sum(r.projected for r in records)*p.density_scale,
        r_number=abs(sum(profile)/p.target_dimless-1),r_identity=_field_ratio(records),
        r_dyson=maximum(r.dyson for r in records),
        spectral_error_by_ring=[r.spectral_error for r in records],
        min_psd_relative_L_U_A=reduce((a,b)->min.(a,b),(r.minimum_psd for r in records)),
        current_A_cm2=current,energy_flux_W_cm2=flux,seam_bins_A_cm2=seam,used,fresh=moments,balance,
        min_gamma_ratio=minimum(r.min_gamma_ratio for r in records),
        max_gamma_error=maximum(r.max_gamma_error for r in records),
        _phase_residual(p,applied,fresh,integral,weight)...)
    return (;status=:ok,applied,fresh,occupation=occ,report)
end

"""
    linked_field_rule(order, power)

Пары `(phase, weight)` для интегрирования по единичной ячейке энергии.
На каждой половине используется правило Гаусса — Лежандра порядка
от 2 до 32 на (0,1) с заменой t = ±xᵖ/2 при p = 3 или 4.
Сначала идут отрицательные фазы, затем положительные, в обеих
половинах по возрастанию x. Веса положительны, в сумме дают единицу.
"""
function linked_field_rule(order,power)
    order isa Integer && 2<=order<=32 && power isa Integer && power in (3,4) ||
        throw(ArgumentError("expected order 2:32 and power 3 or 4"))
    n,d = Int(order),Int(power)
    rule = gauss_rule(n)
    pairs = Tuple{Float64,Float64}[]
    for side in (-1,1), i in 1:n
        x = (rule.nodes[i]+1)/2
        push!(pairs,(side*x^d/2, rule.weights[i]*d*x^(d-1)/4))
    end
    abs(sum(last,pairs)-1)<1e-12 && all(q->0<abs(q[1])<.5 && q[2]>0,pairs) ||
        error("invalid transformed Gauss rule")
    return pairs
end

# Те же B, A = R Γ R† и dE/(2π), что в _field_ring!. Кольца независимы.
function _phase_spectral_sink(p,spectrum,tmp,weight)
    b = centered_basis(p.geo)
    return function(e,k,R,L,U,A)
        @views mul!(tmp[:,:,k],b,A)
        @views mul!(spectrum[:,:,k],tmp[:,:,k],b',weight*(p.we[e]/(2π)),1.)
        return nothing
    end
end

_phase_moments(n) = (;collision_A_cm2=zeros(n),power_to_electrons_W_cm2=zeros(n),
    absolute_power_integral_W_cm2=zeros(n),absolute_collision_integral_A_cm2=zeros(n))

function _phase_add!(dst,src,w)
    for name in keys(dst)
        a,b = getproperty(dst,name),getproperty(src,name)
        a .+= w.*b
    end
end

"""
    linked_field_quadrature(p,src,order,power;phonon_energy,kT,potential=nothing,
                            workers=Threads.nthreads(:default),sink=nothing)

Интегрировать [`linked_field_phase`](@ref) по правилу
[`linked_field_rule`](@ref). Аргументы, единицы, базис и полный
применённый источник неизменны. Каждая фаза получает свою прямую
подстановку рассеяния. Результат служит проверкой интегралов при
фиксированном состоянии. Итерация самосогласования здесь не выполняется.

Необязательный наблюдатель `sink(j,phase,weight,probe)` вызывается
последовательно один раз после каждой фазы, включая отказ. Индекс j
начинается с единицы. Вход и временные массивы результата доступны
только для чтения. При отказе возвращается
`(;status=:unresolved,reason,ring,index,j,phase,weight)` без интеграла.
Все наблюдения до отказа относятся к неполному правилу.

Успех даёт `(;status=:ok,report,spectrum)`. В `spectrum[:,:,k]` записан
интеграл локальной матрицы A по dE/(2π). Спектральная невязка каждого
кольца измеряется в норме Фробениуса относительно B S⁻¹ B† после
интегрирования. Невязки Sⁿ, Sᵖ, Γ используют интегралы квадратов норм
разности и обоих источников с весами `p.weights` и весами фаз.
`max_r_identity` и `max_r_dyson` дают худшую фазу. Размах тока вычислен
по интегралам на гранях, а L¹ на швах учитывает модуль до суммирования
по фазам, в том числе в непарных краевых ячейках.
"""
function linked_field_quadrature(p::LinkedProblem,src::AbstractArray{Float64,5},order,power;
        phonon_energy,kT,potential=nothing,workers::Int=Threads.nthreads(:default),sink=nothing)
    rule = linked_field_rule(order,power)
    spectrum = zeros(ComplexF64,p.r,p.r,p.nk)
    tmp = zeros(ComplexF64,size(centered_basis(p.geo))...,p.nk)
    integrals = (;profile=zeros(p.nz),current_A_cm2=zeros(p.nz+1),energy_flux_W_cm2=zeros(p.nz+1),
        seam_bins_A_cm2=zeros(p.ne,2),used_trace_n_p_gamma=zeros(3),fresh_trace_n_p_gamma=zeros(3))
    used,fresh = _phase_moments(1),_phase_moments(length(COLLISION_CHANNELS))
    squares = zeros(4,3)
    minimum_psd = fill(Inf,3)
    projected = seam = unpaired = identity = dyson = closure = 0.
    ratio = 1.
    voltage_cells = lo_cells = 0
    for (j,(phase,weight)) in enumerate(rule)
        observe = _phase_spectral_sink(p,spectrum,tmp,weight)
        probe = _field_phase(p,src,phase,phonon_energy,kT,potential,workers,observe,squares,weight)
        if probe.status===:unresolved
            isnothing(sink) || sink(j,phase,weight,probe)
            return (;probe...,j,phase,weight)
        end
        a = probe.report
        voltage_cells,lo_cells = a.voltage_cells,a.lo_cells
        _phase_add!(integrals,a,weight)
        _phase_add!(used,a.used,weight)
        _phase_add!(fresh,a.fresh,weight)
        projected += weight*a.projected_sheet_cm2
        seam += weight*a.balance.seam_L1_A_cm2
        unpaired += weight*a.balance.seam_unpaired_L1_A_cm2
        minimum_psd .= min.(minimum_psd,a.min_psd_relative_L_U_A)
        identity,dyson = max(identity,a.r_identity),max(dyson,a.r_dyson)
        ratio,closure = min(ratio,a.min_gamma_ratio),max(closure,a.max_gamma_error)
        isnothing(sink) || sink(j,phase,weight,probe)
    end
    b = _field_balance(p,integrals.current_A_cm2,integrals.energy_flux_W_cm2,
        integrals.seam_bins_A_cm2,voltage_cells,used,fresh)
    balance = merge(b,(;seam_L1_A_cm2=seam,seam_unpaired_L1_A_cm2=unpaired))
    residual = [iszero(squares[2,c]) ? 0. :
        sqrt(squares[2,c]/max(squares[3,c],squares[4,c])) for c in 1:3]
    metric = spectral_completeness(p.geo)
    spectral_error_by_ring = [norm(a-metric)/norm(metric) for a in eachslice(spectrum;dims=3)]
    number = sum(integrals.profile)
    report = (;order=Int(order),power=Int(power),count=length(rule),weight_sum=sum(last,rule),
        voltage_cells,lo_cells,integrals...,used,fresh,balance,spectral_error_by_ring,
        raw_sheet_cm2=number*p.density_scale,projected_sheet_cm2=projected,
        r_number=abs(number/p.target_dimless-1),r_source_n_p_gamma=residual,
        max_r_identity=identity,max_r_dyson=dyson,min_psd_relative_L_U_A=minimum_psd,
        min_gamma_ratio=ratio,max_gamma_error=closure)
    return (;status=:ok,report,spectrum)
end
