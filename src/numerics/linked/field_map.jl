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

function _field_context(p,chain,thermal,op,rule,kT,stride,S,H,workers;tile=rule.length)
    stride isa Int && -rule.length<stride<rule.length ||
        throw(ArgumentError("неверный сдвиг периода"))
    w = _field_split_weights(rule,thermal.mu,kT,stride)
    basis = _field_frame(chain)
    scatter = _field_scatter_plan(op,rule,w.lower,thermal.mu,kT;tile)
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

function _field_fresh(ctx,lo,hi,integrand=identity,a=_field_analytic(ctx,lo,hi))
    (;scatter,op,workers) = ctx
    # В прямом расчёте у каждой вершины своё состояние входного радиуса.
    # Контроль раздельных средних меняет и внешние переходы тех же кинетик.
    L,P = integrand(lo.kinetics[1].green),integrand(lo.kinetics[2].green)
    r = _field_scatter(scatter,op,integrand(lo.green),integrand(a.real_axis),:r,workers)
    n = _field_scatter(scatter,op,L,nothing,:n,workers)
    p = _field_scatter(scatter,op,P,nothing,:p,workers)
    h = _field_scatter(scatter,op,integrand(hi.green),integrand(a.upper),:upper,workers)
    fresh = (;r,n,p,h)
    if iszero(ctx.w.stride)
        return fresh,a.jump_error,(;n=0.,p=0.,removed_current=0.,dispersion=0.)
    end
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

# Три производных массива нужны только для невязок. Обрабатываем их
# элементы в порядке (i,j,q,k), как в _field_norm_ratio, а верхнюю норму
# вычисляем по той же отдельной матрице, что и в _matsubara_relative.
function _field_derived_error(ctx,used,fresh,S,::Val{kind}) where kind
    (;w) = ctx
    wk = ctx.p.wk
    r = size(S,1)
    a = b = d = worst = 0.
    for k in eachindex(wk), (q,e) in enumerate(w.centre)
        u = v = z = 0.
        for j in 1:r, i in 1:r
            if kind===:width
                x = used.n[i,j,q,k]+used.p[i,j,q,k]
                y = fresh.n[i,j,q,k]+fresh.p[i,j,q,k]
            elseif kind===:sigma
                x = S[i,j,q,k]
                y = fresh.r[i,j,q,k]-.5im*(fresh.n[i,j,q,k]+fresh.p[i,j,q,k])
            else
                x = w.fb[e]*used.n[i,j,q,k]-w.f[e]*used.p[i,j,q,k]
                y = w.fb[e]*fresh.n[i,j,q,k]-w.f[e]*fresh.p[i,j,q,k]
            end
            xx,yy,delta = abs2(x),abs2(y),abs2(x-y)
            if kind!==:excess
                d += wk[k]*delta
                a += wk[k]*xx
                b += wk[k]*yy
            end
            if kind!==:width
                u += xx
                v += yy
                z += delta
            end
        end
        kind===:width || (worst = max(worst,z/max(1.,u,v)))
    end
    isfinite(worst) || error("nonfinite Matsubara residual")
    return max(sqrt(worst),sqrt(d/max(a,b,floatmin(Float64))))
end

function _field_stationary(ctx,used,fresh,data,previous)
    (;G,Y,L,P,S) = data
    wk = ctx.p.wk
    r = size(S,1)
    shape = (r,r,length(ctx.w.centre),length(wk))
    all(x->size(x)==shape,(S,used.n,used.p,fresh.n,fresh.p,fresh.r)) ||
        throw(DimensionMismatch("матрицы для проверки стационарности"))
    # Разделяем целые проверки между задачами. В каждую взвешенную
    # сумму по-прежнему последовательно входят все кольца и энергии.
    terms = ones(11)
    count = isnothing(previous) ? 7 : 11
    slots = _matsubara_resolvent_workers(ctx.workers,count)
    N._production_worker_ranges!(count,slots;nested=true) do _,lo,hi
        for index in lo:hi
            terms[index] = if index==1
                _field_derived_error(ctx,used,fresh,S,Val(:sigma))
            elseif index==2
                _field_derived_error(ctx,used,fresh,S,Val(:width))
            elseif index==3
                _field_norm_ratio(used.n,fresh.n,wk)
            elseif index==4
                _field_derived_error(ctx,used,fresh,S,Val(:excess))
            elseif index==5
                _field_norm_ratio(used.p,fresh.p,wk)
            elseif index==6
                _field_norm_ratio(used.h,fresh.h,wk)
            elseif index==7
                _matsubara_relative(used.h,fresh.h)
            elseif index==8
                _matsubara_relative(G,previous.G)
            elseif index==9
                _matsubara_relative(Y,previous.Y)
            elseif index==10
                _field_norm_ratio(L,previous.L,wk)
            else
                _field_norm_ratio(P,previous.P,wk)
            end
        end
    end
    return (;r_sigma=terms[1],r_n=terms[3],r_p=terms[5],r_excess=terms[4],
        r_width=terms[2],r_upper=max(terms[6],terms[7]),
        r_green=max(terms[8],terms[9]),r_l=terms[10],r_u=terms[11])
end

function _field_free_checks(ctx,used,fresh,data;radial=nothing)
    isnothing(radial) || return _bdd_joint_free(ctx,radial,used,fresh,data)
    (;chain,basis,w,workers) = ctx
    # Меняем только источник. Ретардированная матрица и потенциал
    # принадлежат измеряемому входу, включая оба конца цепи.
    test = _field_chain(chain,basis,w.lower,data.S,used.U,w.step,w.stride,workers;
        sources=_field_sources(fresh,w),projected_only=true,shared_contacts=_field_shared(ctx))
    return _field_free_checks(ctx,used,fresh,data,test)
end

function _field_free_checks(ctx,used,fresh,data,test)
    (;w,workers) = ctx
    (;G,L,P) = data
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

function _field_map_lines(ctx,X;fit=false,monitor=false,upper=X.h,complete_upper=false)
    (;p,chain,basis,w,workers) = ctx
    S = _field_full_sigma(X)
    shared_contacts = _field_shared(ctx)
    lo = _field_chain(chain,basis,w.lower,S,X.U,w.step,w.stride,workers;
        sources=_field_sources(X,w),fit,monitor,shared_contacts)
    hi = _field_chain(chain,basis,w.upper,upper,X.U,w.step,w.stride,workers;
        monitor,shared_contacts,complete_upper)
    return (;lo,hi)
end

function _field_map(ctx,X,electrostatics;fit=false,previous=nothing,audit=!fit,window=nothing,
        measure=nothing,integrand=identity,first_map=nothing,radial=nothing)
    isnothing(window) || (!fit && audit) || error("регистрация только на свободном шаге")
    if !isnothing(radial)
        isnothing(window) || throw(ArgumentError("узловая оценка вершины неприменима к кольцевым средним"))
        # Кинетики и обе линии усредняются только внутри дочерней
        # ячейки. В _field_fresh площадь входит ровно один раз через op.
        (;lo,hi) = _field_ring_pair(ctx,radial,X;fit)
        return _field_map_result(ctx,X,electrostatics,lo,hi;
            fit,previous,audit,window,measure,integrand,first_map,radial)
    end
    monitor = !isnothing(window) && window.reason===:ok
    (;lo,hi) = _field_map_lines(ctx,X;fit,monitor)
    return _field_map_result(ctx,X,electrostatics,lo,hi;fit,previous,audit,window,measure,integrand,first_map)
end

function _field_map_result(ctx,X,electrostatics,lo,hi;fit,previous,audit,window,measure,integrand,first_map=nothing,radial=nothing)
    (;p,chain,w) = ctx
    # Подготовка может изменить обе плотности на месте. До неё нужны
    # исходные заполнения и профиль при том же напряжении на период.
    initial = if !isnothing(first_map)
        raw = _field_density(p,w,lo,hi)
        (;input=X,raw,occupied=lo.kinetics[1].density[:,w.centre,:],
            empty=lo.kinetics[2].density[:,w.centre,:],upper=hi.diagonal[:,w.centre,:])
    end
    used,charge,transfer = _field_prepare(p,w,X,lo,hi,fit)
    U,gauss = _field_poisson(electrostatics,used.U,p.target_dimless,charge.profile)
    new,jump_error,boundary = _field_fresh(ctx,lo,hi,integrand)
    fresh = (;new...,U)
    currents = _field_moments(p,w,chain,lo,hi,used,fresh)
    data = _field_data(ctx,used,lo,hi)
    errors = _field_stationary(ctx,used,fresh,data,previous)
    check = audit ? _field_free_checks(ctx,used,fresh,data;radial) : nothing
    state = (;used,fresh,charge,transfer,gauss,currents,data,errors,check,jump_error,boundary)
    isnothing(first_map) || first_map((;initial...,state))
    isnothing(window) || _field_window_capture!(window,ctx,state,lo,hi)
    isnothing(measure) || measure(ctx,state,lo)
    return state
end
