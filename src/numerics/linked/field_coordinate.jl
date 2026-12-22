export linked_coordinate_step

# Одна случайная высота на обеих ячейках каждого интерфейса.
# После свёртки остаются и внедиагональные коэффициенты DᵀD.
function _field_interface_covariance(sites,widths)
    sites isa AbstractMatrix{<:Real} && widths isa AbstractVector{<:Real} &&
        size(sites,2)==length(widths) && !isempty(sites) ||
        throw(DimensionMismatch("физические зонды и ширины ячеек IFR"))
    all(x->isfinite(x) && x>0,widths) && all(isfinite,sites) ||
        throw(ArgumentError("неверная мера ячеек IFR"))
    roots = sqrt.(widths)
    D = (sites*roots).*sites./transpose(roots)
    C = transpose(D)*D
    all(isfinite,C) || throw(ArgumentError("неконечная ковариация IFR"))
    return C
end

function _field_coordinate_plan(ctx,sites,widths,projection,interface)
    (;scatter,chain,op) = ctx
    Q = chain.frame
    nz = size(Q,1)
    projection in (:full,:projected) && interface in (:amplitude,:local_product) ||
        throw(ArgumentError("неверный выбор проекции или вершины IFR"))
    sites isa AbstractMatrix{<:Real} && size(sites)==(size(op.probes,1),nz) &&
        scatter.Q==Q==op.frame && scatter.P==op.probes && all(isfinite,sites) &&
        isapprox(sites*Q,op.probes;rtol=1e-11) ||
        throw(ArgumentError("зонды не соответствуют исходному оператору IFR"))
    Izz = Matrix{Float64}(I,nz,nz)
    A = projection===:full ? Izz : Q*transpose(Q)
    if interface===:local_product
        B = _field_interface_covariance(sites,widths)
        C = copy(scatter.C)
        ng = length(scatter.shifts)
        for (u,(i,j)) in enumerate(scatter.pairs)
            iszero(B[i,j]) && continue
            for ko in eachindex(op.wk), ki in eachindex(op.wk)
                C[1+ng*(ki-1),ko,u] += op.wk[ki]*op.interfaces[ki,ko]*B[i,j]
            end
        end
        P = zeros(ComplexF64,0,nz)
    else
        C,P = scatter.C,complex.(sites*A)
    end
    # Внешние переходы используют только ненулевые сдвиги. Оставляем
    # неизменными их веса и действительный шаг дисперсии.
    return (;scatter...,Q=complex.(A),P,C), (;chain...,frame=Izz)
end

@views function _field_coordinate_lift(M,X)
    nz = size(M,1)
    Y = Array{ComplexF64}(undef,nz,nz,size(X,3),size(X,4))
    tmp = similar(M)
    for k in axes(X,4), e in axes(X,3)
        mul!(tmp,M,X[:,:,e,k])
        mul!(Y[:,:,e,k],tmp,M')
    end
    return Y
end

@views function _field_coordinate_terms(p,w,x,G,L,P)
    source,collision = zeros(p.nz),zeros(p.nz)
    for k in 1:p.nk, j in eachindex(w.centre)
        a = p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
        for i in 1:p.nz
            l = L[i,:,j,k]
            b,c = x.n[i,:,j,k],x.p[i,:,j,k]
            source[i] += a*(2imag(dot(l,x.r[i,:,j,k])+dot(G[i,:,j,k],b))-
                real(dot(l,b)+dot(l,c)))
            collision[i] += a*real(dot(P[i,:,j,k],b)-dot(l,c))
        end
    end
    return (;source,collision)
end

"""
    linked_coordinate_step(ctx,X,electrostatics,sites;
        input_frame, projection, interface)

Диагностический свободный шаг с полной координатной кинетикой. Вход
`ctx` передаётся в измеритель [`linked_bdd_replay`](@ref). Используйте
`input_frame=:modes` для исходных r,n,p,h в раме Q и `:coordinates`
для следующего входа из `fresh`. Оба выхода хранятся в координатах.
`sites` — физические зонды `interface_sites` из [`linked_reference_kernels`](@ref)
до проекции. Вариант `interface=:amplitude` сохраняет амплитудную IFR,
`:local_product` меняет модель на диагональную вершину с общей высотой.
`projection=:projected` применяет QQᵀ к входу и выходу рассеяния.
При `:full` проекции нет.

На обеих линиях используется дисперсия по L с парной граничной
поправкой. Пуассон получает прямую плотность в долях листа без
перенормировки. `cells` содержит баланс каждой ячейки в А/см² для прямого
тока K. Это контроль модели и источников на одном входе, без решения
собственного нуля или допуска к физическому сравнению.
"""
function linked_coordinate_step(ctx,X,electrostatics,sites;input_frame,projection,interface)
    (;w,workers) = ctx
    g = electrostatics.grids
    _bdd_check_geometry(ctx.chain,g)
    ctx.p.wk==ctx.op.wk==g.wᵏ && !iszero(w.stride) ||
        throw(ArgumentError("ожидалось ненулевое поле и общая радиальная мера"))
    scatter,chain = _field_coordinate_plan(ctx,sites,g.wˣ,projection,interface)
    p = (;r=ctx.p.nz,ctx.p.nz,ctx.p.nk,ctx.p.wk,ctx.p.spin_degeneracy,
        ctx.p.target_dimless,ctx.p.current_scale,ctx.p.energy_scale_eV)
    coord = (;ctx...,scatter,chain,p,basis=_field_frame(chain))
    if input_frame===:modes
        _field_check_input(ctx,X)
        Q = complex.(ctx.chain.frame)
        lift(H) = _field_coordinate_lift(Q,H)
        used = (;r=lift(X.r),n=lift(X.n),p=lift(X.p),h=lift(X.h),U=X.U)
    elseif input_frame===:coordinates
        _field_check_input(coord,X)
        used = X
    else
        throw(ArgumentError("неизвестная рама входных матриц"))
    end
    lo = _field_chain(chain,coord.basis,w.lower,_field_full_sigma(used),used.U,
        w.step,w.stride,workers;sources=_field_sources(used,w))
    hi = _field_chain(chain,coord.basis,w.upper,used.h,used.U,w.step,w.stride,workers)
    data = _field_data(coord,used,lo,hi)
    contour = _field_density(p,w,lo,hi)
    profile = zeros(p.nz)
    for k in 1:p.nk, e in w.centre
        a = p.spin_degeneracy*p.wk[k]*w.step/(2π*p.target_dimless)
        @views profile .+= a .* lo.kinetics[1].density[:,e,k]
    end
    U,gauss = _field_poisson(electrostatics,used.U,p.target_dimless,profile)
    a = _field_dispersion(coord.disp,nothing,lo.kinetics[1].green,workers;zero_upper=true)
    a.real_axis .-= .5 .* lo.green
    a.upper .-= .5 .* hi.green
    new,jump_error,boundary = _field_fresh(coord,lo,hi,identity,a)
    fresh = (;new...,U)
    currents = _field_moments(p,w,chain,lo,hi,used,fresh)
    terms(x) = _field_coordinate_terms(p,w,x,data.G,data.L,data.P)
    u,v = terms(used),terms(fresh)
    cells = (;used=u,fresh=v,lag=u.source-v.source,
        equation=diff(currents.direct)-u.source)
    return (;used,fresh,profile,contour,gauss,currents,cells,data,jump_error,boundary,
        projection,interface,input_frame,dispersion=:occupied,physical_validation=:pending)
end
