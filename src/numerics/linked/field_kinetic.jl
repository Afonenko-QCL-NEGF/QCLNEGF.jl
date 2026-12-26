# Подпространство изменений заполнения при фиксированных Γ, R и U.
# T x = (+Γx,−Γx). Производная Gⁿ по x содержит центральный блок и два
# входа ранга один. Последние собирают ВСЕ периоды с соответствующей стороны.
@views function _field_directions!(ws,t,src,F,W,feeds,pad,e,k)
    r = size(F,1)-2
    q = e-pad
    if 1<=q<=size(src.n,3)
        gamma = ws.D
        gamma .= src.n[:,:,q] .+ src.p[:,:,q]
        v,u = F[1:r,1:r],W[:,1:r]
        mul!(ws.G,v,gamma)
        mul!(t.V[:,:,1,e,k],ws.G,v')
        mul!(ws.C,u,gamma)
        t.dose[1,e,k] = real(dot(u,ws.C))
    end
    for a in 1:2
        g = feeds[1,a]+feeds[2,a]
        b = F[1:r,r+a]
        for j in 1:r, i in 1:r
            t.V[i,j,a+1,e,k] = g*(b[i]*conj(b[j]))
        end
        t.dose[a+1,e,k] = g*sum(abs2,W[:,r+a])
        if !iszero(g)
            t.fraction[:,a,e,k] ./= g
        elseif !all(iszero,t.fraction[:,a,e,k])
            error("нулевой вклад контакта при ненулевой инжекции")
        end
    end
end

function _field_transfer(ctx,used)
    _field_shared(ctx) && throw(ArgumentError("полосовая производная построена для отдельных окон"))
    (;p,basis,chain,w,workers) = ctx
    z = w.lower
    r,nk,m = p.r,p.nk,length(z)
    t = (;V=zeros(ComplexF64,r,r,3,m,nk),dose=zeros(3,m,nk),
        fraction=zeros(chain.periods÷2,2,m,nk))
    S = _field_full_sigma(used)
    _field_chain_ranges!(nothing,chain,basis,z,S,used.U,w.step,w.stride,
        first(w.centre)-1,workers,_field_sources(used,w),t)
    return t
end

function _field_project_workspace(plan)
    (;Q,P) = plan
    nz = size(Q,1)
    return (;tmp=similar(Q),G=similar(Q,nz,nz),probes=similar(P))
end

# Для эрмитовых аргументов Tr(X K[Y]) — вещественное скалярное
# произведение верхних треугольников, при весе 2 вне диагонали.
@views function _field_project!(out,plan,X,work=_field_project_workspace(plan))
    (;Q,P,pairs) = plan
    (;G,tmp,probes) = work
    mul!(tmp,Q,X)
    mul!(G,tmp,transpose(Q))
    for (a,(i,j)) in enumerate(pairs)
        out[a] = (i==j ? 1. : sqrt(2.))*G[i,j]
    end
    mul!(probes,P,X)
    for a in axes(P,1)
        out[length(pairs)+a] = dot(P[a,:],probes[a,:])
    end
end

function _field_vertex_weights(plan,op)
    (;C,pairs,shifts) = plan
    nt,ng,nk = length(pairs),length(shifts),length(op.wk)
    W = zeros(nt+size(plan.P,1),nk,nk,ng)
    for g in 1:ng, k in 1:nk, j in 1:nk
        for a in 1:nt
            W[a,j,k,g] = C[(j-1)*ng+g,k,a]
        end
        g==1 && (view(W,nt+1:size(W,1),j,k,g) .= op.wk[j]*op.interfaces[j,k])
    end
    return W
end

function _field_direction_columns(ctx,t)
    (;p,workers,scatter) = ctx
    nz = length(scatter.pairs)+size(scatter.P,1)
    nk,m = p.nk,size(t.V,4)
    V = Array{ComplexF64}(undef,nz,3,nk,m)
    N._production_worker_ranges!(nk*m,min(nk*m,workers);nested=true) do _,lo,hi
        work = _field_project_workspace(scatter)
        for i in lo:hi
            k,e = mod1(i,nk),cld(i,nk)
            for a in 1:3
                _field_project!(view(V,:,a,k,e),scatter,view(t.V,:,:,a,e,k),work)
            end
        end
    end
    return V
end

# Одно обращение к пространственным парам для всех трёх производных.
@inline function _field_contract(W,X,V)
    a = b = c = 0.
    @inbounds @simd for i in eachindex(X)
        x,y = W[i]*real(X[i]),W[i]*imag(X[i])
        a += x*real(V[i,1])+y*imag(V[i,1])
        b += x*real(V[i,2])+y*imag(V[i,2])
        c += x*real(V[i,3])+y*imag(V[i,3])
    end
    return (a,b,c)
end

# Строки идут по (энергия, кольцо), кольцо меняется быстрее.
# По строке якобиана распределяем три скалярные чувствительности
# через те же точные сдвиги, что и при инжекции в конечную цепь.
@inline function _field_distribute!(A,i,band,t,e,k,w,vals,nk)
    n = length(w.centre)
    q = e-first(w.centre)+1
    if 1<=q<=n
        j = (q-1)*nk+k
        _field_add!(A,i,j,band,vals[1])
    end
    for side in 1:2, m in axes(t.fraction,1)
        a = q+(2side-3)*m*w.stride
        if 1<=a<=n
            j = (a-1)*nk+k
            _field_add!(A,i,j,band,vals[side+1]*t.fraction[m,side,e,k])
        end
    end
end

function _field_mass(ctx,t)
    (;p,w) = ctx
    mass = zeros(p.nk,length(w.centre))
    for k in 1:p.nk, (q,e) in enumerate(w.centre)
        a = p.spin_degeneracy*p.wk[k]*w.step/(2π*p.target_dimless)
        mass[k,q] += a*t.dose[1,e,k]
        for side in 1:2, m in axes(t.fraction,1)
            j = q+(2side-3)*m*w.stride
            if 1<=j<=length(w.centre)
                mass[k,j] += a*t.dose[side+1,e,k]*t.fraction[m,side,e,k]
            end
        end
    end
    return vec(mass)
end

@views function _field_kinetic_matrix(ctx,state,t;packed=nothing,weight=1.,add=false,layout=nothing,units=nothing)
    (;p,w,scatter,op,workers) = ctx
    (;used,fresh,data) = state
    nk,n = p.nk,length(w.centre)
    V = _field_direction_columns(ctx,t)
    W = _field_vertex_weights(scatter,op)
    radius = size(t.fraction,1)
    band = isnothing(layout) ? min(n*nk-1,(maximum(scatter.shifts)+radius*abs(w.stride)+1)*nk-1) : layout.band
    !isnothing(layout) && isnothing(packed) &&
        throw(ArgumentError("для перестановки нужна исходная полоса"))
    A = isnothing(packed) ? zeros(3band+1,n*nk) : packed
    _field_check_band(A,n*nk,band)
    den = zeros(n*nk)
    # Отрицательная производная Tr[(Fⁿ−Sⁿ)Gᵖ−(Fᵖ−Sᵖ)Gⁿ].
    N._production_worker_ranges!(n*nk,min(workers,n*nk);nested=true) do _,lo,hi
        buffer = isnothing(packed) ? A : zeros(2band+1)
        row = isnothing(layout) ? buffer : _FieldSharedRow(buffer,layout.position)
        X = Vector{ComplexF64}(undef,size(W,1))
        Z = similar(X)
        rhs = similar(X)
        work = _field_project_workspace(scatter)
        gamma,extra,total = ntuple(_->Matrix{ComplexF64}(undef,p.r,p.r),3)
        for i in lo:hi
            k,q = mod1(i,nk),cld(i,nk)
            e = w.centre[q]
            gn,gp = data.L[:,:,q,k],data.P[:,:,q,k]
            gamma .= used.n[:,:,q,k].+used.p[:,:,q,k]
            total .= gn.+gp
            scale = p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
            extra .= fresh.n[:,:,q,k].+fresh.p[:,:,q,k].-gamma
            if !isnothing(units)
                # L и P уже умножены на R. Здесь ещё остаются прямой
                # столбец Γ и член с изменением функционала следа.
                gamma .*= units.right[i]
                extra .*= units.left[i]
            end
            den[i] = scale*real(dot(gamma,total))
            isnothing(packed) || fill!(buffer,0.)
            _field_add!(row,i,i,band,den[i])
            shift = ntuple(a->scale*real(dot(extra,view(t.V,:,:,a,e,k))),3)
            _field_distribute!(row,i,band,t,e,k,w,shift,nk)
            _field_project!(X,scatter,total,work)
            total .= gp.-gn
            _field_project!(Z,scatter,total,work)
            for g in eachindex(scatter.shifts)
                d = scatter.shifts[g]
                for s in (-1,1)
                    d==0 && s<0 && continue
                    a = d==0 ? -scale : -.5scale
                    b = a*s*scatter.t[g]
                    @. rhs = a*X+b*Z
                    j = e+d*s
                    j in w.centre || continue
                    for l in 1:nk
                        h = _field_contract(W[:,l,k,g],rhs,V[:,:,l,j])
                        _field_distribute!(row,i,band,t,j,l,w,h,nk)
                    end
                end
            end
            if !isnothing(packed)
                target = isnothing(layout) ? i : layout.position[i]
                _field_save_row!(A,buffer,target,weight,add)
            end
        end
    end
    return (;A,den,mass=_field_mass(ctx,t),band)
end

# Обращение (A c; m' 0) без плотной полосы от граничной строки.
# Нормировка w действует на строки. Снимаем один нуль, прибавляя
# единицу к диагонали, а затем исключаем две неизвестные явно.
function _field_factor(ctx,model;storage=nothing)
    (;A,den,mass,band) = model
    n = length(den)
    _field_check_band(A,n,band)
    length(mass)==n && 0<band<n ||
        throw(DimensionMismatch("полоса кинетической производной"))
    B = if isnothing(storage)
        zeros(3band+1,n)
    else
        size(storage)==(3band+1,n) && storage!==A || throw(DimensionMismatch("повторная LU"))
        fill!(storage,0.)
    end
    w = abs.(den)
    for j in 1:n, i in max(1,j-band):min(n,j+band)
        w[i] = max(w[i],abs(_field_coefficient(A,i,j,band)))
    end
    # В пустом хвосте ширина может строго обнулиться. Уравнение
    # предиктора тогда вырождается в 0=0. Оставляем нулевую поправку,
    # невязку по-прежнему проверяем на полном исходном A.
    empty_rows = findall(iszero,w)
    w[empty_rows] .= 1.
    for j in 1:n, i in max(1,j-band):min(n,j+band)
        B[2band+1+i-j,j] = _field_coefficient(A,i,j,band)/w[i]
    end
    B[2band+1,empty_rows] .= 1.
    c = if hasproperty(model,:border_column)
        length(model.border_column)==n || throw(DimensionMismatch("столбец окаймления"))
        model.border_column
    else
        column = similar(den)
        for (q,e) in enumerate(ctx.w.centre), k in 1:ctx.p.nk
            i = k+(q-1)*ctx.p.nk
            column[i] = ctx.w.f[e]*ctx.w.fb[e]*den[i]
        end
        column
    end
    pivot = argmax(abs.(c).*mass)
    c[pivot]>0 && mass[pivot]>0 || throw(ArgumentError("нет заполненных состояний"))
    B[2band+1,pivot] += 1.
    B,ipiv = LAPACK.gbtrf!(band,band,n,B)
    rhs = zeros(n,2)
    rhs[pivot,1] = 1.
    rhs[:,2] .= c./w
    LAPACK.gbtrs!('N',band,band,n,B,ipiv,rhs)
    z,g = eachcol(rhs)
    border = [1-z[pivot] g[pivot]; dot(mass,z) -dot(mass,g)]
    return (;A,mass,c,w,B,ipiv,z,g,border,pivot,band,empty_rows)
end

function _field_solve(B,rhs,target=0.)
    (;A,mass,c,w,ipiv,z,g,border,pivot,band) = B
    n = length(w)
    length(rhs)==n || throw(DimensionMismatch("кинетический источник"))
    y = rhs./w
    y[B.empty_rows] .= 0.
    LAPACK.gbtrs!('N',band,band,n,B.B,ipiv,y)
    a,b = border\[y[pivot],target-dot(mass,y)]
    @. y += z*a-g*b
    r = c.*b .- rhs
    for j in 1:n, i in max(1,j-band):min(n,j+band)
        r[i] += _field_coefficient(A,i,j,band)*y[j]
    end
    error = norm(r)/max(norm(rhs),1e-32)
    return y,(;error,scale=b,mass=dot(mass,y)-target)
end

@views function _field_drive(ctx,state)
    (;used,fresh,data) = state
    (;p,w) = ctx
    nk,n = p.nk,length(w.centre)
    rhs,den = zeros(nk,n),zeros(nk,n)
    slots = _matsubara_resolvent_workers(ctx.workers,n*nk)
    N._production_worker_ranges!(n*nk,slots;nested=true) do _,lo,hi
        x,y = ntuple(_->Matrix{ComplexF64}(undef,p.r,p.r),2)
        for row in lo:hi
            k,q = cld(row,n),mod1(row,n)
            gn,gp = data.L[:,:,q,k],data.P[:,:,q,k]
            a,b = used.n[:,:,q,k],used.p[:,:,q,k]
            factor = p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
            x .= fresh.n[:,:,q,k].-a
            y .= fresh.p[:,:,q,k].-b
            rhs[k,q] = factor*real(dot(x,gp)-dot(y,gn))
            x .= a.+b
            y .= gn.+gp
            den[k,q] = factor*real(dot(x,y))
        end
    end
    return vec(rhs),vec(den)
end

function _field_kinetic_update!(Y,ctx,state,pre;joint=false)
    rhs,den = _field_drive(ctx,state)
    move,stats = try
        _field_solve(pre,rhs)
    catch err
        _field_singular(err) || rethrow()
        return (;skipped=:singular)
    end
    stats.error<1e-6 && abs(stats.mass)<1e-10 && isfinite(stats.scale) && all(isfinite,move) ||
        return (;skipped=:unresolved)
    # В Y уже есть один шаг. Вычитаем проекцию именно этого шага.
    # Иначе на обработанных энергиях зарядовый отклик учитывается дважды.
    taken = joint ? first(_field_drive(ctx,(;state...,fresh=Y))) : rhs
    for i in eachindex(move)
        if joint
            move[i] = den[i]>1e-47 ? move[i]-taken[i]/den[i] : 0.
        elseif den[i]>1e-50
            move[i] -= taken[i]/den[i]
        end
    end
    peak = maximum(abs,move)
    isfinite(peak) || return (;skipped=:unresolved)
    factor = joint ? 1. : min(1.,.15/max(peak,1e-31))
    n,nk = length(ctx.w.centre),ctx.p.nk
    slots = _matsubara_resolvent_workers(ctx.workers,n*nk)
    N._production_worker_ranges!(n*nk,slots;nested=true) do _,lo,hi
        for row in lo:hi
            k,q = cld(row,n),mod1(row,n)
            a = factor*move[k+(q-1)*nk]
            joint && (a = clamp(a,-.15,.15))
            x = state.used
            for j in 1:ctx.p.r, i in 1:ctx.p.r
                h = a*(x.n[i,j,q,k]+x.p[i,j,q,k])
                Y.n[i,j,q,k] += h
                Y.p[i,j,q,k] -= h
            end
        end
    end
    return (;stats...,peak,step=factor)
end
