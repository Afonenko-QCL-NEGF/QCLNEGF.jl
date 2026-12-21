"""Открытая задача БДД на конечной цепи и идентификация межмодульных пар."""
module StarkModules
using QCLNEGF, LinearAlgebra
const R = QCLNEGF.QCLReferenceOperators
const D = QCLNEGF.QCLDomain

"""Профиль одного периода. Энергии в мэВ, длины в нм, k = 0."""
function cell(p,n,s)
    g = R.build_grids(p,n,s)
    iszero(first(g.κ)) || error("нет k=0")
    a = R.build_profiles(p,n,s,g)
    nm, meV = 1e9s.L₀_m, 1e3s.E₀_eV
    z, w = g.x .* nm, g.wˣ .* nm
    faces = [z .- w/2; last(z)+last(w)/2]
    edges = [0.; cumsum(D.scaled_value(l.d,s,:length)*nm for l in p.layers)]
    required = [edges; [D.scaled_value(z,s,:length)*nm for z in p.interfaces]]
    defect = maximum(minimum(abs.(faces .- f)) for f in required)
    defect <= 32eps()*last(edges) || error("неверная грань")
    return (;z,w,edges,defect,L=last(edges),C=D._C̄(s)*nm^2*meV,
            V=a.Eᶜ .* meV, m=a.mᶻᵣ)
end

# На торцах добавляем материал инжекторного барьера. Слева в период уже
# входит первый барьер, справа он отсутствует. Все внутренние швы сохранены.
function chain(c,F,periods,guard; hartree=zeros(length(c.z)))
    isfinite(F) && guard >= 0 && !isempty(periods) && step(periods)==1 ||
        throw(ArgumentError("неверная цепь"))
    length(hartree)==length(c.z) && all(isfinite,hartree) || error("неверный Хартри")
    n = length(c.z)
    0 <= guard <= c.L || error("толщина внешнего барьера")
    l = count(>(c.L-max(0.,guard-c.edges[2])),c.z)
    r = count(<(guard),c.z)
    z = [c.z[end-l+1:end] .+ (first(periods)-1)*c.L;
         reduce(vcat,[c.z .+ j*c.L for j in periods]);
         c.z[1:r] .+ (last(periods)+1)*c.L]
    extend(v,x) = [fill(x,l);repeat(v,length(periods));fill(x,r)]
    w = [c.w[end-l+1:end]; repeat(c.w,length(periods)); c.w[1:r]]
    V = extend(c.V,first(c.V)) .+ extend(hartree,0.) .- (0.1*F).*z
    H = R._open_bdd_operator(V,extend(c.m,first(c.m)),w,c.C)
    (;H,z,w,V,l,r,n,periods)
end

"""Собственные моды в метрике √w. Нуль энергии на краю GaAs при z = 0."""
function levels(c,F,guard; rank=0)
    a = chain(c,F,0:0,guard)
    if iszero(rank)
        E,U = eigen(a.H,1:5)
    else
        ref = chain(c,0.,0:0,guard)
        W = eigvecs_first(ref.H,rank)
        x = QCLNEGF.projected_spectrum(a.H/1000,W,ones(length(a.w)))
        E,U = 1000x.energies_eV[1:5], x.amplitudes[:,1:5]
    end
    Z = U'*(a.z.*U)
    gap = diff(E)
    dip = abs(Z[2,3])
    f = 0.067*gap[2]*dip^2/c.C
    weights = [sum(abs2,U[left .< a.z .< right,j]) for
        (left,right) in zip(c.edges[2:2:end],c.edges[3:2:end]), j in 1:5]
    residual = maximum(norm(a.H*U[:,j] - E[j]*U[:,j]) for j in 1:5)
    (;a,E,U,Z,gap,dip,f,weights,residual)
end
eigvecs_first(H,k) = eigen(H,1:k).vectors

# Перенос в другую цепь не отбрасывает хвосты у границ модуля.
function embed(a,b,u,j)
    shift = b.l-a.l+(j-first(b.periods))*a.n
    rows = max(1,1-shift):min(length(u),length(b.z)-shift)
    out = zeros(length(b.z))
    out[rows .+ shift] .= u[rows]
    out
end

"""Выделить пару по перекрытию с изолированными состояниями, затем
перенести её в ближайший ортонормированный базис полярным разложением.
Значения energy и gap в мэВ. Возвращать потерю и при неудачном назначении."""
function pair(c,F,b,s,target;source=1)
    W = hcat(embed(s.a,b,s.U[:,source],0),embed(s.a,b,s.U[:,target],1))
    u,_,v=svd(W)
    W=u*v'
    e0,er=s.E[source],s.E[target]-.1*F*c.L
    E,X = eigen(b.H,min(e0,er)-9.,max(e0,er)+9.)
    length(E)>=2 || error("не найден дублет")
    M=X'*W
    ix=sort(partialsortperm(vec(sum(abs2,M;dims=2)),1:2,rev=true))
    l,sv,r=svd(M[ix,:])
    T=l*r'
    H=T'*Diagonal(E[ix])*T
    (;low=E[ix[1]],high=E[ix[2]],gap=E[ix[2]]-E[ix[1]],omega=abs(H[1,2]),
      det=H[2,2]-H[1,1],wmin=last(sv)^2,energy=H[1,1],other=H[2,2],
      X=X[:,ix],U=X[:,ix]*T)
end

function optical_pair(b,s)
    W=hcat([embed(s.a,b,s.U[:,j],0) for j in (2,3)]...)
    E,X=eigen(b.H,s.E[2]-20.,s.E[3]+20.)
    proj=X'*W
    # Совместное назначение, запрещающее один и тот же вектор для двух меток.
    # Число wmin остаётся критерием пригодности, в том числе при расщеплении.
    n=length(E)
    n >= 2 || error("слишком узкое окно поиска")
    ix=collect(argmax(ij -> abs2(proj[ij[1],1])+abs2(proj[ij[2],2]),
                       ((a,d) for a in 1:n for d in 1:n if a != d)))
    V=X[:,ix]
    (;gap=E[ix[2]]-E[ix[1]],dip=abs(dot(V[:,1],b.z.*V[:,2])),
      wmin=minimum(svdvals(proj[ix,:]))^2,E=E[ix],V)
end

"""Спектральный вес каждой локальной оптической моды в окне ±δ мэВ.
Среднее с весом перекрытия и диполь проекций не описывают населённости."""
function filtered(c,F,b,s,δ)
    0 < 2δ < s.gap[2] || throw(ArgumentError("оптические окна пересекаются"))
    states=map((2,3)) do j
        x=StarkModules.embed(s.a,b,s.U[:,j],0)
        E,X=eigen(b.H,s.E[j]-δ,s.E[j]+δ)
        isempty(E) && throw(ArgumentError("пустое спектральное окно"))
        u=X'*x
        w=sum(abs2,u)
        (;v=X*u/sqrt(w),e=dot(u,E.*u)/w,w,n=length(E),a=maximum(abs2,u))
    end
    one,two=states
    gap=two.e-one.e
    d=abs(dot(one.v,b.z.*two.v))
    high=eigen(s.a.H,5:6).values
    Δ=0.1*F*c.L
    return (gap,0.067*gap*d^2/c.C,one.w,two.w,one.n,two.n,one.a,two.a,
        high[1]-Δ-s.E[2],high[1]-Δ-s.E[3],high[2]-Δ-s.E[2],high[2]-Δ-s.E[3])
end
end
