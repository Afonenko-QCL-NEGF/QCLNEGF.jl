export linked_bdd_width_limits

"""
    linked_bdd_width_limits(kT,nz::Int)

Нижние пределы норм в совместной истории Γ для `:joint_floor` и
`:contour_floor`. Температурная энергия `kT` и поправка `dU` заданы
в E₀, профиль из `nz` физических ячеек и число уже делены на N₀.
В матрицу Грама входят квадраты возвращаемых масштабов.
"""
function linked_bdd_width_limits(kT,nz::Int)
    kT isa Real && !(kT isa Bool) && 0<kT<Inf && nz>0 ||
        throw(ArgumentError("неверные kT или число ячеек профиля"))
    dU=Float64(kT)*1.e-10
    0<dU^2<Inf || throw(ArgumentError("непредставимый масштаб поправки U"))
    return (;dU,profile=1.e-10/sqrt(nz),number=1.e-11)
end

# Ограничение норм не меняет меру заряда и условия повторного входа.
function _width_prepare_metric(metric)
    metric===:joint_floor && return :joint
    metric===:contour_floor && return :contour
    return metric
end

# При фиксированном корне каждого теплового отображения rₙ=f rΓ,
# rₚ=(1−f)rΓ. На свободном шаге это сокращение не применяется.
# Фаза уже входит в первую ось. Общий шаг h/q сокращается в каждой
# нормированной группе, а веса колец и внедиагональный множитель остаются.
function _width_factors(energy,mu,kT)
    return (n=_contour_fermi.((energy.-mu)./kT),p=_contour_fermi.((mu.-energy)./kT))
end

function _width_products(A,B,p,f,g)
    a₀=aₙ=aₚ=0.
    for k in 1:p.nk
        col=0
        for j in 1:p.r,i in 1:j
            col+=1
            s=t=u=0.
            @inbounds @simd for e in axes(A,1)
                v=Float64(A[e,col,k])*Float64(B[e,col,k])
                s+=v
                t+=v*f.n[e]*g.n[e]
                u+=v*f.p[e]*g.p[e]
            end
            w=p.wk[k]*(i==j ? 1 : 2)
            a₀+=w*s
            aₙ+=w*t
            aₚ+=w*u
        end
    end
    return (a₀,aₙ,aₚ)
end

# Невязка пространственного профиля при найденном корне относительно
# заряда, которому отвечает входной U. Сохраняем невязку числа до корня
# отдельно. Расхождение T+D−I проверяется в полном шаге на обеих линиях.
function _width_defects(ctx,state,out,held)
    (;profiles,grids,scales)=ctx.el
    L=RefOps.build_poisson_matrix(profiles,grids)
    input=(profiles.Nᴰ+(L*state.U)/scales.λ_P).*grids.wˣ/ctx.p.target_dimless
    return (;out.mu,dU=out.U-state.U,profile=out.profile-input,number=sum(held)-1)
end

function _width_joint_history(depth)
    return (;kinetic=zeros(depth,depth,3),defects=NamedTuple[])
end

# Окно общее со штатной историей. Каждой строке журнала принадлежат
# свои знаменатели и флаги, в том числе при отказе от экстраполяции.
_width_joint_floor(joint) =
    (;joint...,floor=(;denominators=zeros(6),limited=fill(false,3)))

# Максимум квадрата нормы берём заново после сдвига окна. Только
# последние три блока могут получить нижнюю границу знаменателя.
function _width_joint_gram!(joint,rows,m,d,energy,kT,p)
    (;kinetic,defects)=joint
    if length(defects)==size(kinetic,1)
        popfirst!(defects)
        kinetic[1:end-1,1:end-1,:].=kinetic[2:end,2:end,:]
    end
    push!(defects,d)
    length(defects)==m || error("не совпадают окна кинетик и заряда")
    f=_width_factors(energy,d.mu,kT)
    for i in 1:m
        g=i==m ? f : _width_factors(energy,defects[i].mu,kT)
        values=_width_products(rows[i].r,rows[m].r,p,g,f)
        for l in 1:3
            kinetic[i,m,l]=kinetic[m,i,l]=values[l]
        end
    end
    report=get(joint,:floor,nothing)
    limits=isnothing(report) ? nothing : linked_bdd_width_limits(kT,length(d.profile))
    G=zeros(m,m)
    function add!(block,index)
        s=maximum(diag(block))
        if !isnothing(report)
            0<=s<Inf || error("неверный квадрат нормы в совместной истории")
            if index>3
                lower=limits[index-3]^2
                report.limited[index-3]=s<lower
                s=max(s,lower)
            end
            report.denominators[index]=s
        end
        s>0 && (G .+= block./s)
    end
    for l in 1:3
        add!(view(kinetic,1:m,1:m,l),l)
    end
    for (i,key) in enumerate((:dU,:profile,:number))
        add!([dot(x[key],y[key]) for x in defects,y in defects],i+3)
    end
    return G
end

function _width_joint_diagnostics(W,trial,p,energy,kT,d)
    f=_width_factors(energy,d.mu,kT)
    # Относительные нормы считаем в Float64 на самом входе и выходе,
    # независимо от округления истории Андерсона в Float32.
    _,n₁,p₁=_width_products(W,W,p,f,f)
    _,n₂,p₂=_width_products(trial,trial,p,f,f)
    dn=dp=0.
    for k in 1:p.nk
        col=0
        for j in 1:p.r,i in 1:j
            col+=1
            a=b=0.
            @inbounds @simd for e in axes(W,1)
                v=trial[e,col,k]-W[e,col,k]
                a+=abs2(v*f.n[e])
                b+=abs2(v*f.p[e])
            end
            w=p.wk[k]*(i==j ? 1 : 2)
            dn+=w*a
            dp+=w*b
        end
    end
    return (;wn_thermal=sqrt(dn/max(n₁,n₂,floatmin(Float64))),
        wp_thermal=sqrt(dp/max(p₁,p₂,floatmin(Float64))),
        dU=norm(d.dU,Inf),profile_L1=norm(d.profile,1))
end
