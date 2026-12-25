# Проверка на той же сетке и том же нижнем состоянии. Продолжаем
# самоэнергию верхней линии за край на весь ход цепи и два фонона.
# Это условная проверка массы. Наличие общей положительной меры
# отдельно проверяется по h и независимым контрольным интегралам.
function _field_mass_rule(ctx)
    (;rule,chain,w) = ctx
    rule.pad>0 || throw(ArgumentError("нет запаса для фононного сдвига"))
    reach = Base.checked_mul(chain.periods÷2,Base.checked_abs(w.stride))
    # Сверх хода контактов нужны два фонона и как минимум 12
    # центров для независимой проверки вертикальных сторон контура.
    extent = Base.checked_add(reach,max(Base.checked_mul(2,rule.pad),12))
    guard = Base.checked_mul(cld(extent,rule.pad),rule.pad)
    r = (;rule...,first=Base.checked_sub(rule.first,guard),
        length=Base.checked_add(rule.length,Base.checked_mul(2,guard)))
    Base.checked_sub(r.first,r.pad)
    Base.checked_add(Base.checked_add(r.first,r.length),r.pad)
    head = (;kind="extended-line-v1",source="used",first=r.first,length=r.length,
        phase=r.phase,step=r.step,y=r.y,guard)
    return r,head
end

function _field_mass_pad(A,g)
    B = zeros(eltype(A),size(A,1),size(A,2),size(A,3)+2g,size(A,4))
    @views B[:,:,g+1:end-g,:] .= A
    return B
end

# Тепловой полюс остаётся на прежних μ, U и моментах. Удлинение
# не меняет фазу и узлы центрального окна.
function _field_mass_zero(ctx,r,w,kT,g,plan,observe;max_steps=72)
    max_steps isa Int && max_steps>0 || throw(ArgumentError("неверный предел итераций опоры"))
    (;thermal,chain,basis,op,workers) = ctx
    z = w.upper
    H = _field_mass_pad(ctx.H0,g)
    reg = _contour_regular(thermal.G,thermal.mu,thermal.omega,thermal.moment,z)
    fixed = _contour_scatter!(similar(H),plan,op,reg,true,workers)
    previous = nothing
    free = 0
    for step in 1:max_steps
        sol = _field_chain(chain,basis,z,H,thermal.potential,r.step,0,workers;projected_only=true)
        fresh = _contour_scatter!(similar(H),plan,op,sol.green,false,workers)
        fresh .+= fixed
        rs = _matsubara_relative(H,fresh)
        rg = isnothing(previous) ? Inf : _matsubara_relative(previous,sol.green)
        free = max(rs,rg)<=1.e-8 ? free+1 : 0
        observe((;stage=:mass_zero,step,rs,rg,free))
        if free>=8 && max(rs,rg)<=1.e-12
            return (;Y=sol.green,H,thermal_steps=step,thermal_free=free)
        end
        previous = sol.green
        H = fresh
    end
    return nothing
end

# D и удаление непарных коллизий берутся от исходной кинетики,
# в новых внешних узлах нижние возбуждения не вводятся.
@views function _field_mass_lower(ctx,state,g,disp)
    (;w,p,workers) = ctx
    L,P = parent(state.data.L),parent(state.data.P)
    size(L)==size(P)==size(ctx.G) || throw(DimensionMismatch("нижняя линия без запаса"))
    dn,dp = _field_outer_rates(ctx,L,P,ctx.outer_weights)
    gamma = zeros(eltype(L),p.r,p.r,length(w.lower)+2g,p.nk)
    gamma[:,:,w.centre .+ g,:] .= dn .+ dp
    delta = _field_dispersion(disp,zero(gamma),gamma,workers)
    return _field_mass_defect(ctx,L,P,g),delta
end

@views function _field_mass_defect(ctx,L,P,g)
    (;w,p) = ctx
    size(L)==size(P)==size(ctx.G) || throw(DimensionMismatch("нижняя линия без запаса"))
    D = zeros(eltype(L),p.r,p.r,length(w.lower)+2g,p.nk)
    for k in 1:p.nk, e in eachindex(w.lower)
        A = ctx.G[:,:,e,k]
        D[:,:,e+g,k] .= (w.fb[e]+w.B[e]) .* L[:,:,e,k] .-
            w.F[e] .* P[:,:,e,k] .- (im*w.B[e]) .* (A .- A')
    end
    return D
end

@views function _field_mass_charge(ctx,state,hi,g)
    (;w,p,chain,basis,workers) = ctx
    X = state.used
    old = _field_chain(chain,basis,w.upper,X.h,X.U,w.step,w.stride,workers)
    T = zeros(p.nz,p.nk)
    Y0 = zeros(ComplexF64,p.r,p.r,p.nk)
    for k in 1:p.nk, e in w.centre
        a = p.spin_degeneracy*p.wk[k]*w.step/(2π*p.target_dimless)
        for i in 1:p.nz
            T[i,k] -= 2a*imag(w.Fy[e]*(hi.diagonal[i,e+g,k]-old.diagonal[i,e,k]))
        end
        Y = hi.green[:,:,e+g,k]
        Y0[:,:,k] .+= (im*w.step/(2π)) .* (Y .- Y')
    end
    return sum(state.charge.by_ring.+T),norm(T,1),Y0
end


@views function _field_mass_inner(ctx,state,a,delta,g)
    (;p,workers,scatter,op,w) = ctx
    G = parent(state.data.G)
    all(size(G).==size(ctx.G)) || throw(DimensionMismatch("нижняя линия без запаса"))
    rows = g+1:g+length(w.lower)
    A = ctx.a .+ reshape(w.F.-.5,1,1,:,1).*G .+ a.real_axis[:,:,rows,:]
    R = _field_scatter(scatter,op,G,A,:r,workers)
    if isnothing(delta)
        iszero(w.stride) || throw(ArgumentError("поле требует граничной поправки"))
    else
        for k in 1:p.nk, j in eachindex(w.centre)
            dd = delta.real_axis[:,:,g+w.centre[j],k]
            R[:,:,j,k] .-= .5 .* (dd.+dd')
        end
    end
    return _matsubara_relative(R,state.used.r),_field_norm_ratio(R,state.used.r,p.wk)
end

function _field_mass_check(x)
    max(x.r_inner,x.r_inner_weighted)<=1.e-8 || return :inner
    x.minimum_psd>=-1.e-10 || return :psd
    x.jump_error<=1.e-10 || return :jump
    max(abs(x.number-1),x.profile_L1)<=1.e-10 || return :density
    return :ok
end

@views function _field_spectral_mass(ctx,state,kT;observe=identity)
    (;p,chain,basis,op,thermal,workers) = ctx
    m = ctx.w.stride
    X = state.used
    r,head = _field_mass_rule(ctx)
    failure(reason) = (;report=(;head...,status=:unresolved,reason),h=nothing,Y0=nothing)
    g = head.guard
    w = _field_split_weights(r,thermal.mu,kT,m)
    rows = g+1:g+length(ctx.w.lower)
    w.lower[rows]==ctx.w.lower && w.upper[rows]==ctx.w.upper ||
        throw(ArgumentError("разные узлы при продолжении"))
    # Столбцы plus и minus нужны лишь тепловой свёртке. Поле читает
    # только размер и t. Буфер и ковариации остаются общими.
    contour = _contour_plan(op,r,w.upper,thermal.mu,kT)
    ref = _field_mass_zero(ctx,r,w,kT,g,contour,observe)
    isnothing(ref) && return failure(:thermal)
    plan = (;contour...,odd=similar(contour.work))
    disp = _field_dispersion_plan(length(w.upper),r.y;cutoff=min(π,2r.y*r.step/r.tau))
    D,delta = _field_mass_lower(ctx,state,g,disp)
    fixed = _field_reference(thermal,w.upper,w.By,ref.Y)
    H = ref.H
    H[:,:,g+1:g+ctx.rule.length,:] .= X.h
    previous = nothing
    free_count = 0
    for steps in 1:82
        hi = _field_chain(chain,basis,w.upper,H,X.U,r.step,m,workers)
        T = reshape(w.Fy,1,1,:,1) .* (hi.green.-ref.Y)
        a = _field_dispersion(disp,T,D,workers)
        a.upper .+= fixed .+ reshape(w.Fy.-.5,1,1,:,1).*hi.green
        fresh = _field_scatter(plan,op,hi.green,a.upper,:upper,workers)
        fresh .-= delta.upper[:,:,w.centre,:]
        r_sigma = _matsubara_relative(fresh,H)
        r_green = isnothing(previous) ? Inf : _matsubara_relative(previous,hi.green)
        free_count = max(r_sigma,r_green)<=1.e-8 ? free_count+1 : 0
        observe((;stage=:mass,steps,r_sigma,r_green,free_count))
        if free_count>=8 && max(r_sigma,r_green)<=1.e-12
            number,profile_L1,Y0 = _field_mass_charge(ctx,state,hi,g)
            r_inner,r_inner_weighted = _field_mass_inner(ctx,state,a,delta,g)
            metrics = (;ref.thermal_steps,ref.thermal_free,steps,free_count,r_sigma,r_green,
                r_inner,r_inner_weighted,number,profile_L1,minimum_psd=_matsubara_minimum(H),
                a.jump_error)
            observe((;stage=:mass_check,metrics...))
            reason = _field_mass_check(metrics)
            reason===:ok || return failure(reason)
            return (;report=(;head...,status=:conditional,metrics...),h=H,Y0)
        end
        previous = hi.green
        H = fresh
    end
    return failure(:upper)
end
