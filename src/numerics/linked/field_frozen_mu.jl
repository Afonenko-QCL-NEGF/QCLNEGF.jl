# При заданной причинной Γ и U все узлы вещественной оси доступны до
# поиска μ. Суммы по k и спину уже входят в A. Профиль без нормировки.
function _field_frozen_mu(A,energy,kT)
    size(A,2)==length(energy) && size(A,1)>0 && length(energy)>=2 ||
        throw(DimensionMismatch("физические диагонали Γ"))
    isfinite(kT) && kT>0 && all(isfinite,energy) && all(diff(energy).>0) &&
        all(isfinite,A) || throw(ArgumentError("неверная мера прямого числа"))
    mass=vec(sum(A;dims=1))
    minimum(mass)>=-1e-14 && sum(mass)>1 || throw(ArgumentError("неполная или отрицательная мера"))
    f(μ)=_contour_fermi.((energy.-μ)./kT)
    residual(μ)=dot(mass,f(μ))-1
    a,b=first(energy)-64kT,last(energy)+64kT
    residual(a)<0<residual(b) || throw(ArgumentError("нет теплового корня в пределах оси"))
    μ=find_zero(residual,(a,b),Bisection())
    profile=A*f(μ)
    abs(sum(profile)-1)<=1e-11 || error("не пройдена нейтральность")
    return (;mu=μ,profile)
end

function _field_frozen_root(p,chain,basis,w,kT,sigma,U0,el,workers;steps=20)
    iszero(w.stride) || throw(ArgumentError("нужен нулевой сдвиг"))
    U=copy(U0)
    history=NamedTuple[]
    energy=real.(w.lower[w.centre])
    for step in 1:steps
        lo=_field_chain(chain,basis,w.lower,sigma,U,w.step,0,workers)
        A=zeros(p.nz,length(energy))
        for k in 1:p.nk, (j,e) in enumerate(w.centre)
            factor=-p.spin_degeneracy*p.wk[k]*w.step/(π*p.target_dimless)
            @views A[:,j] .+= factor .* imag.(lo.diagonal[:,e,k])
        end
        (;mu,profile)=_field_frozen_mu(A,energy,kT)
        next,G=_field_poisson(el,U,p.target_dimless,profile)
        push!(history,(;step,mu,number=sum(profile),G...))
        if G.r_P<=1e-10 && abs(G.mean)<=1e-10 && G.delta_U<=1e-10
            return (;mu,profile,U,history)
        end
        U=next
    end
    error("при заданной Γ не сошёлся потенциал")
end
