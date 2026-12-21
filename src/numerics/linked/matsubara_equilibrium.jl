export linked_matsubara_equilibrium, linked_matsubara_tolerances

"""
    linked_matsubara_tolerances(tolerance, poisson_tolerance)

Действующие верхние границы относительной невязки самоэнергии и
изменения потенциала в единицах E₀ для входа в свободный участок
[`linked_matsubara_equilibrium`](@ref). Можно задать более строгие пределы.
"""
function linked_matsubara_tolerances(tolerance,poisson_tolerance)
    all(x->x isa Real && !(x isa Bool) && isfinite(x) && x>0,(tolerance,poisson_tolerance)) ||
        throw(ArgumentError("invalid Matsubara tolerances"))
    return (;tolerance=min(tolerance,1e-12),poisson_tolerance=min(poisson_tolerance,1e-7))
end

# Верхняя норма по частотам, кольцам и каналам. Раздельная проверка не
# допускает компенсации двух больших ошибок при суммировании по каналам.
function _matsubara_relative(A,B)
    size(A)==size(B) || throw(DimensionMismatch("Matsubara blocks differ"))
    worst = 0.
    @inbounds for t in CartesianIndices(size(A)[3:end])
        n = a = b = 0.
        for j in axes(A,2), i in axes(A,1)
            x,y = A[i,j,t],B[i,j,t]
            a += abs2(x)
            b += abs2(y)
            n += abs2(x-y)
        end
        worst = max(worst,n/max(1.,a,b))
    end
    isfinite(worst) || error("nonfinite Matsubara residual")
    return sqrt(worst)
end

_matsubara_channels(X,S) = [_matsubara_relative(selectdim(X,5,c),selectdim(S,5,c)) for c in axes(S,5)]
_matsubara_sum(S) = dropdims(sum(S;dims=5);dims=5)
function _matsubara_minimum(A)
    smallest = Inf
    for t in CartesianIndices(size(A)[3:end])
        M = view(A,:,:,t)
        smallest = min(smallest,eigmin(Hermitian(.5im*(M-M'))))
    end
    return smallest
end

function _matsubara_energy_interval(ctx)
    return minimum(x->first(x.energy),ctx.bare),maximum(x->last(x.energy),ctx.bare)
end

function _matsubara_mu(ctx,kT,weights)
    charge(μ) = dot(vec(sum(_matsubara_bare(ctx,μ,kT);dims=1)),weights)-1.
    low,high = _matsubara_energy_interval(ctx)
    left,right = low-80kT,high+80kT
    charge(left)<0<charge(right) || throw(ArgumentError("target outside bare-chain Fermi bracket"))
    μ = find_zero(charge,(left,right),Bisection())
    abs(charge(μ))<=1e-11 || error("unresolved Fermi bracket for bare chain")
    return μ
end

# Две формы одного момента. Вычитаем полную свободную цепь при тех же
# μ и U, отдельно контролируем прямую сумму с половиной единичной матрицы.
function _matsubara_profiles(ctx,μ,kT,moment,R,weights)
    occ = _matsubara_bare(ctx,μ,kT)
    profile,raw_profile = zeros(size(occ,1)),zeros(size(occ,1))
    @inbounds for k in axes(occ,2), i in axes(occ,1)
        full = offset = c1 = c2 = 0.
        for j in eachindex(moment)
            v,z = real(R.diagonal[i,j,k]),real(R.free[i,j,k])
            a = moment[j]*v-c1
            b = moment[j]*(v-z)-c2
            n1,n2 = full+a,offset+b
            c1,c2 = (n1-full)-a,(n2-offset)-b
            full,offset = n1,n2
        end
        f,g = occ[i,k]+offset,.5+full
        -1e-10<=min(f,g) && max(f,g)<=1+1e-10 ||
            error("Matsubara cell occupation outside [0,1]")
        profile[i] += weights[k]*f
        raw_profile[i] += weights[k]*g
    end
    return (;profile,raw_profile,number=sum(profile),raw_number=sum(raw_profile),
        profile_L1=norm(profile-raw_profile,1))
end

function _matsubara_poisson(electrostatics,U,sheet,out)
    (;profiles,grids,scales) = electrostatics
    function test(profile)
        charge = sheet*profile
        gauss = _thermal_gauss(electrostatics,U,charge)
        trial,_,linear,neutrality = RefOps.solve_periodic_poisson(
            profiles,grids,scales,charge./grids.wˣ)
        linear<=1e-9 && max(neutrality,gauss.neutrality)<=1e-10 ||
            error("inconsistent thermal Poisson trial")
        return (;trial,gauss.r_P,gauss.mean,delta=maximum(abs,trial-U))
    end
    a,b = test(out.profile),test(out.raw_profile)
    return (;change=a.trial-U,r_P=max(a.r_P,b.r_P),delta_U=max(a.delta,b.delta),mean_U=a.mean)
end

# Различаем первый и последующие внешние шаги. Обратная секущая
# применяется только к невязке Пуассона и не меняет свободный участок.
function _matsubara_update!(B,prev,U,change,w)
    if !isnothing(prev)
        dy = prev.change-change
        if dot(dy,dy)>1e-26
            B .+= ((U-prev.U-B*dy)/dot(dy,dy))*transpose(dy)
        end
    end
    move = B*change
    all(isfinite,move) && maximum(abs,move)<=2maximum(abs,change) || (move=change)
    trial = U+move
    trial .-= dot(trial,w)/sum(w)
    return trial
end

# При Ω=0 карта переноса представляет саму резольвенту. Реальные
# и мнимые части имеют разную чётность по энергии относительно μ.
function _matsubara_interpolate(t,X)
    r,_,n,nk = size(X)
    out = Array{ComplexF64}(undef,r,r,length(t.dest_indices),nk)
    for k in 1:nk
        A = reshape(view(X,:,:,:,k),r*r,n)
        block = complex.(real.(A)*transpose(view(t.realmap,:,:,1)),
                         imag.(A)*transpose(view(t.imagmap,:,:,1)))
        out[:,:,:,k] .= reshape(block,r,r,:)
    end
    return out
end

function _matsubara_control(p,phonon_energy,kT,grid,ctx,μ,S,G,indices,workers)
    dest = _matsubara_control_indices(indices)
    op = _matsubara_scattering(p,phonon_energy,kT;grid,dest_indices=dest)
    t = op.transfer
    trial = cat((_matsubara_interpolate(t,selectdim(S,5,c)) for c in axes(S,5))...;dims=5)
    R = _matsubara_dyson(ctx,μ,t.dest_omega,_matsubara_sum(trial);workers)
    fresh = _matsubara_scatter(op,G;Gdest=R.G,workers)
    r_green = _matsubara_relative(R.G,_matsubara_interpolate(t,G))
    channels = _matsubara_channels(fresh,trial)
    r_sigma = maximum(channels)
    common = searchsortedfirst.(Ref(indices),dest[1:5])
    r_anchor = _matsubara_relative(view(fresh,:,:,1:5,:,:),view(S,:,:,common,:,:))
    r_new = _matsubara_relative(view(fresh,:,:,6:length(dest),:,:),view(trial,:,:,6:length(dest),:,:))
    min_S = min(_matsubara_minimum(trial),_matsubara_minimum(fresh))
    min_G = _matsubara_minimum(R.G)
    passed = max(r_green,r_sigma,r_new,r_anchor)<=1e-8 && min(min_S,min_G)>=-1e-10
    return (;indices=dest,r_green,r_sigma,channel_residuals=channels,r_new,r_anchor,
        min_G,min_S,passed,t.check)
end

"""
    linked_matsubara_equilibrium(p, chain; thermal_energy, phonon_energy,
        electrostatics, grid=:standard, max_dress=210, free_steps=8,
        poisson_steps=40, tolerance=1e-12, poisson_tolerance=1e-7,
        workers=Threads.nthreads(:default), compress=false, observe=identity,
        contour=false, observe_contour=identity, spectral_charge=false,
        annular_order=0)

Нуль поля на открытой цепи БДД при единой температуре. Начальные U и все
пять Σ нулевые. Химический потенциал свободной цепи определяется дозой.
Все энергии в E₀, профили содержат спин и веса колец и даны в долях дозы.
Прямая подстановка на мнимой оси использует KMS только в равновесии.

Сохраняются входные и свежие Σ, G и оба профиля одной подстановки.
После свободного участка проверяются пять общих и 28 дополнительных
частот. Статус `:converged` относится только к этой дискретной задаче.
Он не гарантирует вещественный спектр, ток или независимость от сетки.

При `annular_order=0` берётся исходная сетка κ. Для диагностики при
`annular_order=1:128` оставляем одну Σ на кольцо и усредняем резольвенту,
обе диагонали и свободное заполнение по κ² положительной квадратурой.
Порядок 1 соответствует середине площади. Узлы вершин рассеяния остаются
исходными. Выбранный порядок входит в результат и каждое событие.
Такая постановка пока доступна только на мнимой оси без `contour`.

При `contour=true` после сходимости заново решить уравнения на двух
сдвинутых контурах при фиксированных U и μ. Сопоставить интегральные
профили и Пуассон. Результат проверки хранится отдельно в `contour`.
У контурной квадратуры есть левая отсечка. Её проверяют сравнением
с профилем мнимой оси. Статус решения на мнимой оси не меняется.

Флаг `spectral_charge=true` добавляет к обеим линиям квадратуру только по
−Im Gᴿ. В `contour.spectral` отдельно возвращаются профиль, число и
проверка Пуассона с той же дозой при неизменных μ и U. Эта проверка
не меняет критерии сходимости или приёмки.
"""
function linked_matsubara_equilibrium(p::LinkedProblem,chain;
        thermal_energy,phonon_energy,electrostatics,grid=:standard,max_dress::Int=210,
        free_steps::Int=8,poisson_steps::Int=40,tolerance=1e-12,poisson_tolerance=1e-7,
        workers::Int=Threads.nthreads(:default),compress::Bool=false,observe=identity,
        contour::Bool=false,observe_contour=identity,spectral_charge::Bool=false,
        annular_order::Int=0)
    spectral_charge && !contour && throw(ArgumentError("для спектральной оценки нужны оба контура"))
    0<=annular_order<=128 || throw(ArgumentError("неверный порядок кольца"))
    contour && !iszero(annular_order) &&
        throw(ArgumentError("узловой контур несовместим с усреднением на мнимой оси"))
    kT = Float64(thermal_energy)
    max_dress>0 && free_steps>=8 && poisson_steps>0 && workers>0 &&
        all(x->x isa Real && !(x isa Bool) && isfinite(x) && x>0,
            (thermal_energy,phonon_energy)) ||
        throw(ArgumentError("invalid Matsubara iteration controls"))
    limits = linked_matsubara_tolerances(tolerance,poisson_tolerance)
    (;grids,profiles) = electrostatics
    w = grids.wˣ
    length(w)==p.nz && length(profiles.Nᴰ)==p.nz && all(>(0),w) &&
        isapprox(dot(w,profiles.Nᴰ),p.target_dimless;rtol=1e-12) &&
        grids.wᵏ==p.wk && chain.frame==p.v.coordinate_frame &&
        size(chain.diagonal)==(p.nz,p.nk) && chain.periods>=3 ||
        throw(ArgumentError("inconsistent Matsubara chain, measure, frame or sheet"))
    op = _matsubara_scattering(p,phonon_energy,kT;grid,compress)
    t = op.transfer
    weights = p.spin_degeneracy/p.target_dimless*p.wk
    U = zeros(p.nz)
    radial(V) = iszero(annular_order) ? _matsubara_chain(chain,V;workers) :
        _matsubara_radial_chain(chain,V,grids.κ,p.wk,annular_order;workers)
    ctx = radial(U)
    measure = iszero(annular_order) ? (;) : (;annular_order)
    μ = bare_mu = _matsubara_mu(ctx,kT,weights)
    S = zeros(ComplexF64,p.r,p.r,length(t.indices),p.nk,length(COLLISION_CHANNELS))
    B = Matrix{Float64}(I,p.nz,p.nz)
    previous = secant = nothing
    outer = free_count = 0
    history = NamedTuple[]
    direct_only = !compress
    for step in 1:max_dress
        R = _matsubara_dyson(ctx,μ,t.omega,_matsubara_sum(S);workers)
        charge = _matsubara_profiles(ctx,μ,kT,t.moment,R,weights)
        (;number,raw_number,profile_L1) = charge
        number>0 && isfinite(number) && isfinite(raw_number) || error("invalid thermal charge")
        r_green = isnothing(previous) ? 1. : _matsubara_relative(R.G,previous)
        # На каждом восьмом шаге, после сбоя оценки и до решения о
        # сходимости берём все LA. Последний экспорт всегда прямой.
        direct = direct_only || step==1 || step==max_dress || iszero(step%8) ||
            r_green<=1e-8 || abs(number-1)<=1e-8
        audit = Ref{NamedTuple}()
        X = _matsubara_scatter(op,R.G;workers,direct,observe=x->audit[]=x)
        direct_only |= audit[].mode===:fallback
        channel_residuals = _matsubara_channels(X,S)
        r_sigma = maximum(channel_residuals)
        ready = r_sigma<=limits.tolerance && r_green<=1e-11 &&
            abs(number-1)<=1e-11 && profile_L1<=2e-11
        nextU,nextμ = U,μ
        action = :raw
        checks = (;)
        if ready
            state = _matsubara_poisson(electrostatics,U,p.target_dimless,charge)
            min_S = min(_matsubara_minimum(X),_matsubara_minimum(S))
            min_G = _matsubara_minimum(R.G)
            min(min_S,min_G)>=-1e-10 || error("noncausal thermal state")
            checks = (;state.r_P,state.delta_U,state.mean_U,min_S,min_G)
            if state.r_P<=1e-9 && state.delta_U<=limits.poisson_tolerance &&
                    abs(state.mean_U)<=1e-10
                action = :free
            else
                action = :poisson
                if outer<poisson_steps && step<max_dress
                    nextU = _matsubara_update!(B,secant,U,state.change,w)
                    secant = (;U,state.change)
                    nextμ += dot(charge.profile,nextU-U)
                end
                checks = (;checks...,charge.profile,charge.raw_profile,U,next_U=nextU)
            end
        elseif abs(number-1)>8e-13
            action = :chemical
            step<max_dress && (nextμ -= kT*clamp(log(number),-.7,.7))
        end
        # Первая допустимая подстановка фиксирует U и μ. Считаем
        # только последующие шаги, полностью выполненные при этих U и μ.
        free_count = action===:free && !isempty(history) && last(history).action===:free ?
            free_count+1 : 0
        record = (;step,action,mu=μ,number,raw_number,profile_L1,r_sigma,r_green,
            channel_residuals,free_count,delta_mu=nextμ-μ,audit[]...,checks...,measure...)
        push!(history,record)
        observe(record)
        if free_count>=free_steps || step==max_dress || (action===:poisson && outer==poisson_steps)
            control = free_count>=free_steps ?
                _matsubara_control(p,phonon_energy,kT,grid,ctx,μ,S,R.G,t.indices,workers) : nothing
            status = isnothing(control) ? :budget : control.passed ? :converged : :unresolved
            out = (;status,mu=μ,bare_mu,potential=U,used=S,fresh=X,G=R.G,previous,
                history,free_count,t.indices,t.omega,t.moment,t.check,charge.profile,
                charge.raw_profile,control,chain_check=ctx.check,dyson_check=R.check,measure...)
            out = _mark_ifr_vertex(out,p.v)
            contour && status===:converged || return out
            audit_pair = _contour_pair(p,ctx,op,out,kT,phonon_energy,electrostatics,
                weights,workers,observe_contour;spectral_charge)
            return (;out...,contour=audit_pair)
        end
        if action===:poisson
            outer += 1
            ctx = radial(nextU)
        end
        if action===:chemical && abs(number-1)>.15
            X .= .5 .* (X .+ S)
        end
        S,previous,μ,U = X,R.G,nextμ,nextU
    end
end
