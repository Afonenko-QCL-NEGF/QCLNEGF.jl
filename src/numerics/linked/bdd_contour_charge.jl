# При V=0 переносим на контур только F·A. На оси остаётся L−F(L+P).
# На входе подготовки эта разность равна B·A. На свободном шаге обе
# кинетики вычисляются без такого отождествления.
function _bdd_contour_control(enabled,metric,mode,rule,order,restart,thermal,refine,mix)
    metric=_width_prepare_metric(metric)
    enabled isa Bool || throw(ArgumentError("неверный выбор меры контурного заряда"))
    prior=restart isa NamedTuple ? get(restart,:contour_charge,false) : false
    prior isa Bool || throw(ArgumentError("неверная мера заряда при рестарте"))
    if !enabled
        !prior && metric!==:contour ||
            throw(ArgumentError("контурный заряд требует contour_charge=true"))
        return
    end
    ((mode===:neutral && metric===:contour) || (mode===:free && prior && metric===:width)) &&
        rule===:midpoint && order isa Int && order>0 && thermal===:direct &&
        refine===false && mix===1. && restart isa NamedTuple && hasproperty(restart,:get) ||
        throw(ArgumentError("нужна тепловая подготовка контура или свободный шаг с той же мерой"))
end

# Аргументы Коши в шагах δ=h/q. Узлы Γ имеют координаты j−1/2.
# Рабочая полоса кончается на гранях 0,n. Носитель крайних базисов
# Эрмита выступает ещё на полшага, обрезать его при вычислении Σ нельзя.
function _bdd_contour_sides(p,sub,q,kT)
    (;step,first,cut,tau,y)=sub
    height=y*step
    q isa Int && q>=2 && iseven(q) && sub.phase==.5 && sub.length>=2 &&
        all(isfinite,(height,step,cut,tau,kT)) && step>0 && 0<height<π*min(tau,kT) ||
        throw(ArgumentError("границы и полюса контура заряда"))
    n=Base.checked_mul(sub.length,q)
    edges=(first*step,Base.checked_add(first,sub.length)*step)
    order=8
    gl=gauss_rule(order)
    t=(gl.nodes .+ 1)/2
    z=[complex(x,height*v) for x in edges for v in t]
    dz=[s*im*height*w/2 for s in (1,-1) for w in gl.weights]
    K=Array{Float64}(undef,n,4order,3)
    table=_smooth_table(60)
    for (i,u) in enumerate(t), j in 1:n
        # Справа столбцы отражены. У производной первого порядка
        # нечётная чётность по z у самого базиса, у ядра она чётная.
        a=_smooth_kernel(complex(.5-j,y*q*u),table)
        for l in 1:3
            b=l==2 ? conj(a[l]) : -conj(a[l])
            K[j,i,l]=real(a[l])
            K[j,i+2order,l]=imag(a[l])
            K[n+1-j,i+order,l]=real(b)
            K[n+1-j,i+3order,l]=imag(b)
        end
    end
    S=Array{ComplexF64}(undef,p.r,p.r,2order,p.nk)
    return (;z,dz,edges,height,order,K,S)
end

# В подготовке W,D,F вещественные, по одному треугольнику каждого узла.
# На свободном шаге возможны комплексные недиагональные элементы.
function _bdd_contour_triangle!(sides,W,D,F,k)
    (;K,S)=sides
    r,m=size(S,1),size(S,3)
    T=Matrix{Float64}(undef,size(W,2),2m)
    for (l,A) in enumerate((W,D,F))
        mul!(T,transpose(A),view(K,:,:,l),1.,l==1 ? 0. : 1.)
    end
    for e in 1:m
        a=0
        for j in 1:r,i in 1:j
            a+=1
            S[i,j,e,k]=S[j,i,e,k]=complex(T[a,e],T[a,e+m])
        end
    end
    return nothing
end

function _bdd_contour_matrix!(sides,W,D,F,k)
    (;K,S)=sides
    r,m=size(S,1),size(S,3)
    T=Matrix{Float64}(undef,2r*r,2m)
    for (l,A) in enumerate((W,D,F))
        X=reshape(reinterpret(Float64,vec(A)),2r*r,:)
        mul!(T,X,view(K,:,:,l),1.,l==1 ? 0. : 1.)
    end
    for e in 1:m,j in 1:r,i in 1:r
        a=2*((j-1)*r+i)
        S[i,j,e,k]=complex(T[a-1,e]-T[a,e+m],T[a,e]+T[a-1,e+m])
    end
    return nothing
end

# Только при нулевом сдвиге торцы зависят от своего z. Внешних
# обращений нет. Поэтому допустимы и вертикальные панели с переменным
# шагом. Последняя точка имеет максимальную вещественную часть.
function _bdd_contour_diagonal(ctx,z,S,U,step,workers)
    (;p,basis)=ctx
    m=length(z)
    size(S)==(p.r,p.r,m,p.nk) && all(isfinite,S) && length(U)==p.nz && all(isfinite,U) &&
        issorted(real.(z)) && all(t->isfinite(t) && imag(t)>0,z) ||
        throw(ArgumentError("неверная линия интегрирования заряда"))
    output(n)=Array{ComplexF64}(undef,n,m,p.nk)
    out=(;green=similar(S),diagonal=output(p.nz),anti=output(p.nz-1),kinetics=(),tap=nothing)
    A=zeros(ComplexF64,p.nz,m,p.nk)
    for (chain,weight) in _area_radial_samples(ctx)
        _field_chain_ranges!(out,chain,basis,z,S,U,step,0,0,workers,nothing)
        for k in 1:p.nk
            coeff=-weight*p.spin_degeneracy*p.wk[k]/(π*p.target_dimless)
            @views A[:,:,k].+=coeff.*out.diagonal[:,:,k]
        end
    end
    all(isfinite,A) || error("нечисловая диагональ на контуре заряда")
    return A
end

_bdd_contour_F(z,mu,kT,sub)=_contour_fermi((z-mu)/kT)*_contour_fermi((sub.cut-z)/sub.tau)

# Для единичной спектральной меры ∫₀^η |Re G(a+it)|dt ≤ π/2,
# |G(a+it)| ≤ 1/t. Разность F(a+it)−F(a) ограничиваем по производной.
# |1+ρ exp(iθ)| ≥ (1+ρ)cos(θ/2) даёт равномерную оценку двух весов.
# Сумма границы точного интеграла и модуля квадратуры ограничивает
# ошибку только наружных сторон, не оси и не верхней линии.
function _bdd_contour_side_bound(p,sub,kT,mu,sides,left,right)
    η=sides.height
    a,b=sec(η/(2kT)),sec(η/(2sub.tau))
    bound=0.
    for x in sides.edges
        f=_contour_fermi((x-mu)/kT)
        g=_contour_fermi((sub.cut-x)/sub.tau)
        bound+=f*g*(π/2+η*a*b*(a/kT+b/sub.tau))
    end
    scale=p.nz*p.spin_degeneracy*sum(p.wk)/(π*p.target_dimless)
    return scale*bound+sum(abs,left)+sum(abs,right)
end

function _bdd_contour_vertical(p,sub,kT,mu,sides,A)
    (;z,dz,order)=sides
    f=dz.*_bdd_contour_F.(z,mu,kT,Ref(sub))
    left,right=ntuple(_->zeros(p.nz,p.nk),2)
    for k in 1:p.nk, e in eachindex(z), i in 1:p.nz
        dest=e<=order ? left : right
        dest[i,k]+=imag(A[i,e,k]*f[e])
    end
    side_bound=_bdd_contour_side_bound(p,sub,kT,mu,sides,left,right)
    isfinite(side_bound) || error("нечисловая оценка сторон контура")
    return (;left,right,side_bound,side_order=order)
end

# Фактический шаг. Все позиции входят в обе горизонтальные линии.
# Прямые I, T, D, FA, кинетики и невязки прежнего пути остаются в result.
function _bdd_contour_return(ctx,sub,kT,result,sides,workers)
    (;p,el)=ctx
    (;data,used,used_mu,fresh,metrics)=result
    A=_bdd_contour_diagonal(ctx,sides.z,sides.S,used.U,sub.step,workers)
    v=_bdd_contour_vertical(p,sub,kT,used_mu,sides,A)
    profile=vec(sum(data.T+data.D+v.left+v.right;dims=2))
    U,G=_field_poisson(el,used.U,p.target_dimless,profile)
    contour=(;Q=sum(profile),profile,v...,rP=G.r_P,G.mean,dU=G.delta_U,
        direct_U=fresh.U,direct_rP=metrics.rP,direct_mean=metrics.mean,direct_dU=metrics.dU)
    return (;result...,contour,contour_charge=true,fresh=(;fresh...,U,contour_charge=true))
end
