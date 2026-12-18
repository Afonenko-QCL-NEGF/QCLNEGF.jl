# Дополнение к field_vertex.jl. Индексы по энергии относятся к внешней строке
# наблюдателя. При переносе свёртки на другой конец энергия остаётся у источника.
function _field_power_routed(ctx,banks,data)
    (;w,p) = ctx
    (;G,Y,L,P) = data
    I = w.centre
    E = (real.(w.lower).-w.voltage/2).*p.energy_scale_eV
    Z = (w.upper.-w.voltage/2).*p.energy_scale_eV
    f = E.*w.F
    fy = Z.*w.Fy
    # Единственная дополнительная рабочая матрица. Оператор на внешней
    # полосе получает энергию и в причинной части, и в прямой кинетике.
    src = similar(G)
    weight(v) = reshape(v[I],1,1,:,1)
    onall(kind) = _field_vertex_scatter(ctx,src,kind,eachindex(w.lower))
    src .= G.*weight(f) .+ .5im.*L.*weight(E)
    E0,O0 = onall(:even),onall(:odd)
    src .= Y.*weight(fy)
    Ey,Oy = onall(:even),onall(:odd)
    src .= G.*weight(E)
    Hp = _field_vertex_scatter(ctx,src,:p,I)
    src .= L.*weight(E)
    KnL = _field_vertex_scatter(ctx,src,:n,I)
    edge = (;ctx...,w=(;w...,F=f,Fy=fy))
    ML,MP = _field_vertex_outer(edge,banks,(;G,Y,L=src))
    src .= P.*weight(E)
    KpP = _field_vertex_scatter(ctx,src,:p,I)
    return (;E,Z,E0,O0,Ey,Oy,Hp,KnL,KpP,ML,MP)
end

# Прежний обращённый член в токе и его первый момент имеют одни приёмники.
# Веса F и Fy у приёмников принадлежат дисперсии W и остаются исходными.
@views function _field_vertex_response!(v,ctx,banks,M,rows,a,k)
    (;w,rule) = ctx
    (;low,high,g,t,gm) = rows
    Q = ctx.scatter.Q
    A,B = M.O0[:,:,:,k],-M.Oy[:,:,:,k]
    D = _field_vertex_dual(ctx,banks,A,B)
    for e in eachindex(w.lower)
        R,Ra = low.G[:,:,e],low.A[:,:,e]
        T,Ta = high.G[:,:,e],high.A[:,:,e]
        l,b = low.L[:,:,e],low.P[:,:,e]
        if e in w.centre
            _field_vertex_add!(v,Q*M.Hp[:,:,e-rule.pad,k],l,-2im*a)
        else
            u = e<first(w.centre) ? e : e-length(w.centre)
            _field_vertex_add!(v,Q*M.ML[:,:,u,k],l,2im*a)
            _field_vertex_add!(v,Q*M.MP[:,:,u,k],b,2im*a)
        end
        X = (w.F[e]-.5).*A[:,:,e].-M.E0[:,:,e,k]
        Y = (w.Fy[e]-.5).*B[:,:,e].+M.Ey[:,:,e,k].+D.t[:,:,e]
        _field_vertex_comm!(v,Q,X,R,Ra,2a)
        _field_vertex_comm!(v,Q,Y,T,Ta,2a)
        _field_vertex_comm!(v,Q,D.ref[:,:,e],g[:,:,e],conj.(g[:,:,e]),2a)
        _field_vertex_comm!(v,Q,D.top[:,:,e],t[:,:,e],conj.(t[:,:,e]),2a)
        _field_vertex_comm!(v,Q,D.d[:,:,e],l,l,2a*(w.fb[e]+w.B[e]))
        _field_vertex_comm!(v,Q,D.d[:,:,e],b,b,-2a*w.F[e])
    end
    for e in eachindex(ctx.thermal.omega)
        _field_vertex_comm!(v,Q,D.atpole[:,:,e],gm[:,:,e],conj.(gm[:,:,e]),2a)
    end
    return nothing
end

@views function _field_power_ring!(ends,ctx,state,SM,k,banks,M,H,references)
    (;w,p,thermal) = ctx
    (;used,fresh,data) = state
    j1,j2,q1,q2 = ends
    Q = ctx.scatter.Q
    low = _field_vertex_rows(ctx,used,k,w.lower,data.S,used.U,w.stride;pop=true)
    high = _field_vertex_rows(ctx,used,k,w.upper,used.h,used.U,w.stride)
    ref(z,S) = _field_vertex_rows(ctx,used,k,z,S,thermal.potential,0;reference=true).G
    g,t,gm = ref(w.lower,ctx.S0),ref(w.upper,ctx.H0),ref(thermal.mu .+im.*thermal.omega,SM)
    if !isnothing(references)
        for (x,r) in ((g,references.G),(t,references.T),(gm,references.M)), e in axes(x,3)
            r[e,k] = norm(x[:,:,e])
        end
    end
    a = p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
    residual = 0.
    function check(x,y)
        d = norm(transpose(Q)*x-y)/max(1.,norm(y))
        residual = max(residual,d)
    end
    for e in eachindex(w.lower)
        check(g[:,:,e],ctx.G[:,:,e,k])
        check(t[:,:,e],ctx.Y[:,:,e,k])
    end
    for e in eachindex(thermal.omega)
        check(gm[:,:,e],thermal.G[:,:,e,k])
    end
    for (j,e) in enumerate(w.centre)
        R,Ra = low.G[:,:,e],low.A[:,:,e]
        T,Ta = high.G[:,:,e],high.A[:,:,e]
        l,b = low.L[:,:,e],low.P[:,:,e]
        for (x,y) in ((R,data.G),(T,data.Y),(l,data.L),(b,data.P))
            check(x,y[:,:,j,k])
        end
        check(Ra,data.G[:,:,j,k]')
        check(Ta,data.Y[:,:,j,k]')
        n,pout = fresh.n[:,:,j,k],fresh.p[:,:,j,k]
        r,h = fresh.r[:,:,j,k],fresh.h[:,:,j,k]
        N,P = Q*n,Q*pout
        for (v,c) in ((j1,a),(j2,a),(q1,a*H.E[e]))
            _field_vertex_add!(v,N,b,c)
            _field_vertex_add!(v,P,l,-c)
        end
        _field_vertex_add!(q2,Q*H.KnL[:,:,j,k],b,a)
        _field_vertex_add!(q2,Q*H.KpP[:,:,j,k],l,-a)
        for (v,c,cy) in ((j1,a,a),(q1,a*H.E[e],a*H.Z[e]))
            _field_vertex_add!(v,Q*r,l,-2im*c)
            _field_vertex_add!(v,N,R.+Ra,-im*c)
            _field_vertex_comm!(v,Q,r.-.5im.*(n.+pout),R,Ra,-2c*w.F[e])
            _field_vertex_comm!(v,Q,h,T,Ta,2cy*w.Fy[e])
        end
    end
    rows = (;low,high,g,t,gm)
    _field_vertex_response!(j2,ctx,banks,M,rows,a,k)
    _field_vertex_response!(q2,ctx,banks,H,rows,a,k)
    return residual
end

function _field_power_work(ctx,U,bdd,correction)
    (;p,w,chain) = ctx
    x = chain.x
    length(x)==length(U)==p.nz && length(bdd)==length(correction)==p.nz+1 ||
        throw(DimensionMismatch("грани работы поля"))
    weights = diff([0.;x;1.])
    all(>(0),weights) || throw(ArgumentError("центры должны лежать строго внутри периода"))
    applied = p.energy_scale_eV*w.voltage
    seam = (first(U)+last(U))/2
    hartree = -p.energy_scale_eV.*diff([seam;U;seam])
    work_bdd,work_correction = applied*dot(weights,bdd),applied*dot(weights,correction)
    hartree_bdd,hartree_correction = dot(hartree,bdd),dot(hartree,correction)
    return (;work_bdd,work_correction,work_total=work_bdd+work_correction,
            hartree_bdd,hartree_correction,hartree_total=hartree_bdd+hartree_correction)
end

# Только парная граница. Ток в А/см², мощность в Вт/см². Для потока БДД
# верхняя линия должна быть уже измерена с комплексным весом в _field_moments.
function _field_vertex_power(ctx,state;references=nothing)
    (;p,thermal) = ctx
    iszero(ctx.w.stride) && throw(ArgumentError("для вершины нужна парная граница поля"))
    banks = _field_vertex_banks(ctx)
    M = _field_vertex_routed(ctx,banks,state.data)
    H = _field_power_routed(ctx,banks,state.data)
    SM = _matsubara_sum(thermal.used)
    ends = ntuple(_->zeros(p.nz),4)
    projection_error = 0.
    for k=1:p.nk
        err = _field_power_ring!(ends,ctx,state,SM,k,banks,M,H,references)
        projection_error = max(projection_error,err)
    end
    all(v->all(isfinite,v),ends) && projection_error<=1e-8 ||
        error("неверная проекция строк токовой вершины")
    j1,j2,q1,q2 = ends
    function face(first_end,second_end,bdd)
        cells = .5 .*(first_end.+second_end)
        correction = [reverse(cumsum(reverse(cells)));0.]
        return (;first_end,second_end,cells,bdd,correction,projection_error)
    end
    j = face(j1,j2,state.currents.current)
    current = j.bdd+j.correction
    vertex = (;j...,current,spread=maximum(current)-minimum(current))
    h = face(q1,q2,state.currents.flux)
    flux = h.bdd+h.correction
    bath = .5 .*(q1.-q2)
    continuity_L1 = norm(diff(flux)-bath,1)
    work = _field_power_work(ctx,state.used.U,j.bdd,j.correction)
    all(isfinite,current) && all(isfinite,flux) && all(isfinite,values(work)) && isfinite(continuity_L1) ||
        error("нечисловая работа поля")
    power = (;h...,flux,bath,continuity_L1,work...)
    return (;vertex,power)
end
