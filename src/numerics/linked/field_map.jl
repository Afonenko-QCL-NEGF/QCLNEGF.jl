# Подстановка на одном U. Два контура равновесия не заменяют измерения
# на вещественной оси в поле. Тепловая доля вычисляется на верхней линии,
# остаток обеих кинетик и их фононные сдвиги — на действительной оси.
function _field_reference(thermal,z,B,zero)
    h = _contour_regular(thermal.G,thermal.mu,thermal.omega,thermal.moment,z)
    for k in axes(h,4), e in eachindex(z)
        @views h[:,:,e,k] .+= B[e] .* zero[:,:,e,k]
    end
    return h
end

function _field_context(p,chain,thermal,op,rule,kT,stride,S,H,workers)
    stride isa Int && -rule.length<stride<rule.length ||
        throw(ArgumentError("неверный сдвиг периода"))
    w = _field_split_weights(rule,thermal.mu,kT,stride)
    basis = _field_frame(chain)
    scatter = _field_scatter_plan(op,rule,w.lower,thermal.mu,kT)
    cutoff = min(Float64(π),2rule.y*rule.step/rule.tau)
    disp = _field_dispersion_plan(length(w.lower),rule.y;cutoff)
    G = _field_chain(chain,basis,w.lower,S,thermal.potential,rule.step,0,workers;projected_only=true).green
    Y = _field_chain(chain,basis,w.upper,H,thermal.potential,rule.step,0,workers;projected_only=true).green
    a = _field_reference(thermal,w.lower,w.B,G)
    b = _field_reference(thermal,w.upper,w.By,Y)
    outer_weights = permutedims(scatter.C,(3,1,2))
    return (;p,chain,basis,w,op,scatter,disp,G,Y,a,b,workers,outer_weights,
        rule,thermal,S0=S,H0=H)
end

function _field_initial(S,H,U,w)
    r,n,p = ntuple(_->similar(S),3)
    for k in axes(S,4), (j,e) in enumerate(w.centre)
        a = view(S,:,:,j,k)
        @views begin
            r[:,:,j,k] .= .5 .* (a .+ a')
            n[:,:,j,k] .= (im*w.f[e]) .* (a .- a')
            p[:,:,j,k] .= (im*w.fb[e]) .* (a .- a')
        end
    end
    return (;r,n,p,h=copy(H),U=copy(U))
end

@views function _field_analytic(ctx,lo,hi)
    (;w) = ctx
    L,P = lo.kinetics[1].green,lo.kinetics[2].green
    D,X = similar(L),similar(L)
    ne = size(L,3)
    count = ne*size(L,4)
    slots = _matsubara_resolvent_workers(ctx.workers,count)
    N._production_worker_ranges!(count,slots;nested=true) do _,loi,hii
        for row in loi:hii
            k,e = cld(row,ne),mod1(row,ne)
            A = ctx.G[:,:,e,k]
            D[:,:,e,k] .= (w.fb[e]+w.B[e]) .* L[:,:,e,k] .-
                w.F[e] .* P[:,:,e,k] .- (im*w.B[e]) .* (A .- A')
            X[:,:,e,k] .= w.Fy[e] .* (hi.green[:,:,e,k].-ctx.Y[:,:,e,k])
        end
    end
    (;real_axis,upper,jump_error) = _field_dispersion(ctx.disp,X,D,ctx.workers)
    N._production_worker_ranges!(count,slots;nested=true) do _,loi,hii
        for row in loi:hii
            k,e = cld(row,ne),mod1(row,ne)
            real_axis[:,:,e,k] .+= ctx.a[:,:,e,k] .+ (w.F[e]-.5) .* lo.green[:,:,e,k]
            upper[:,:,e,k] .+= ctx.b[:,:,e,k] .+ (w.Fy[e]-.5) .* hi.green[:,:,e,k]
        end
    end
    return (;real_axis,upper,jump_error)
end

function _field_fresh(ctx,lo,hi)
    (;scatter,op,workers) = ctx
    a = _field_analytic(ctx,lo,hi)
    r = _field_scatter(scatter,op,lo.green,a.real_axis,:r,workers)
    n = _field_scatter(scatter,op,lo.kinetics[1].green,nothing,:n,workers)
    p = _field_scatter(scatter,op,lo.kinetics[2].green,nothing,:p,workers)
    h = _field_scatter(scatter,op,hi.green,a.upper,:upper,workers)
    fresh = (;r,n,p,h)
    if iszero(ctx.w.stride)
        return fresh,a.jump_error,(;n=0.,p=0.,removed_current=0.,dispersion=0.)
    end
    L,P = lo.kinetics[1].green,lo.kinetics[2].green
    dn,dp = _field_outer_rates(ctx,L,P,ctx.outer_weights)
    delta = _field_outer_dispersion(ctx,dn,dp)
    boundary = _field_boundary_report(ctx,L,P,dn,dp,fresh,delta)
    _field_pair!(fresh,ctx,dn,dp,delta)
    return fresh,max(a.jump_error,delta.jump_error),boundary
end

function _field_poisson(electrostatics,U,sheet,profile)
    (;profiles,grids,scales) = electrostatics
    charge = sheet*profile
    g = _thermal_gauss(electrostatics,U,charge)
    trial,_,linear,neutrality =
        RefOps.solve_periodic_poisson(profiles,grids,scales,charge./grids.wˣ)
    return trial,(;g.r_P,g.mean,delta_U=norm(trial-U,Inf),linear,neutrality)
end

_field_full_sigma(X) = X.r .- .5im .* (X.n .+ X.p)
_field_sources(X,w) = (;X.n,X.p,f=w.f[w.centre],fb=w.fb[w.centre])

function _field_positivity(matrices,workers)
    n,nk = size(first(matrices),3),size(first(matrices),4)
    count = n*nk
    slots = _matsubara_resolvent_workers(workers,count)
    values = fill(Inf,length(matrices),slots)
    N._production_worker_ranges!(count,slots;nested=true) do slot,lo,hi
        for ai in lo:hi
            e,k = mod1(ai,n),cld(ai,n)
            for (j,A) in enumerate(matrices)
                q = eigvals(Hermitian(view(A,:,:,e,k)))
                values[j,slot] = min(values[j,slot],first(q)/max(maximum(abs,q),floatmin(Float64)))
            end
        end
    end
    return vec(minimum(values;dims=2))
end

function _field_data(ctx,used,lo,hi)
    rows = ctx.w.centre
    S = _field_full_sigma(used)
    G = view(lo.green,:,:,rows,:)
    Y = view(hi.green,:,:,rows,:)
    L = view(lo.kinetics[1].green,:,:,rows,:)
    P = view(lo.kinetics[2].green,:,:,rows,:)
    return (;S,G,Y,L,P)
end

function _field_excess(X,w)
    d = similar(X.n)
    for k in axes(d,4), (q,e) in enumerate(w.centre)
        @views d[:,:,q,k] .= w.fb[e] .* X.n[:,:,q,k] .- w.f[e] .* X.p[:,:,q,k]
    end
    return d
end

function _field_stationary(ctx,used,fresh,data,previous)
    (;G,Y,L,P,S) = data
    wk = ctx.p.wk
    width = _field_norm_ratio(used.n.+used.p,fresh.n.+fresh.p,wk)
    next_S = _field_full_sigma(fresh)
    r_sigma = max(_matsubara_relative(next_S,S),_field_norm_ratio(S,next_S,wk))
    r_excess = _matsubara_relative(_field_excess(used,ctx.w),_field_excess(fresh,ctx.w))
    r_n = _field_norm_ratio(used.n,fresh.n,wk)
    r_p = _field_norm_ratio(used.p,fresh.p,wk)
    r_upper = max(_matsubara_relative(used.h,fresh.h),_field_norm_ratio(used.h,fresh.h,wk))
    r_green = isnothing(previous) ? 1. :
        max(_matsubara_relative(G,previous.G),_matsubara_relative(Y,previous.Y))
    r_l = isnothing(previous) ? 1. : _field_norm_ratio(L,previous.L,wk)
    r_u = isnothing(previous) ? 1. : _field_norm_ratio(P,previous.P,wk)
    return (;r_sigma,r_n,r_p,r_excess,r_width=width,r_upper,r_green,r_l,r_u)
end

function _field_free_checks(ctx,used,fresh,data)
    (;chain,basis,w,workers) = ctx
    (;S,G,L,P) = data
    # Меняем только источник. Ретардированная матрица и потенциал
    # принадлежат измеряемому входу, включая оба конца цепи.
    test = _field_chain(chain,basis,w.lower,S,used.U,w.step,w.stride,workers;
        sources=_field_sources(fresh,w),projected_only=true)
    function residual(A,j)
        X = view(test.kinetics[j].green,:,:,w.centre,:)
        num = den = 0.
        for k in axes(A,4)
            a = selectdim(A,4,k)
            b = selectdim(X,4,k)
            for i in eachindex(a,b)
                num += ctx.p.wk[k]*abs2(a[i]-b[i])
                den += ctx.p.wk[k]*abs2(a[i])
            end
        end
        return sqrt(num/max(den,floatmin(Float64)))
    end
    A = L+P
    jump = similar(A)
    for k in axes(G,4), e in axes(G,3)
        r = view(G,:,:,e,k)
        view(jump,:,:,e,k) .= im .* (r .- r')
    end
    minimum_psd = _field_positivity((used.n,used.p,fresh.n,fresh.p,L,P,A),workers)
    return (;r_K_n=residual(L,1),r_K_p=residual(P,2),
        r_identity=_matsubara_relative(A,jump),minimum_psd,
        spectral_error_by_ring=_field_spectrum(ctx.p,w,test.green))
end

function _field_map(ctx,X,electrostatics;fit=false,previous=nothing,audit=!fit,window=nothing)
    isnothing(window) || (!fit && audit) || error("регистрация только на свободном шаге")
    monitor = !isnothing(window) && window.reason===:ok
    (;p,chain,basis,w,workers) = ctx
    S = _field_full_sigma(X)
    lo = _field_chain(chain,basis,w.lower,S,X.U,w.step,w.stride,workers;
        sources=_field_sources(X,w),fit,monitor)
    hi = _field_chain(chain,basis,w.upper,X.h,X.U,w.step,w.stride,workers;monitor)
    used,charge,transfer = _field_prepare(p,w,X,lo,hi,fit)
    U,gauss = _field_poisson(electrostatics,used.U,p.target_dimless,charge.profile)
    new,jump_error,boundary = _field_fresh(ctx,lo,hi)
    fresh = (;new...,U)
    currents = _field_moments(p,w,chain,lo,hi,used,fresh)
    data = _field_data(ctx,used,lo,hi)
    errors = _field_stationary(ctx,used,fresh,data,previous)
    check = audit ? _field_free_checks(ctx,used,fresh,data) : nothing
    state = (;used,fresh,charge,transfer,gauss,currents,data,errors,check,jump_error,boundary)
    isnothing(window) || _field_window_capture!(window,ctx,state,lo,hi)
    return state
end
