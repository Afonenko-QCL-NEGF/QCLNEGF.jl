# Однородная цепь. Явно задаём E₀ и L₀, разрезы от левого до правого шва.
function field_chain(voltage=0.; target=0.05, sites=1, transformed=false,
        phonon=0.2, bose=inv(expm1(2.)), offset_sign=1, wrong_measure=false)
    E = collect(range(-1.,1.;length=81))
    pair = LT._thermal_transfers(E,phonon)
    q = Matrix{ComplexF64}(I,sites,sites)
    wk = [0.1]
    strength = Matrix{Float64}(I,sites,sites)
    kernel = LT.LocalCollisionKernels(q,wk,fill(0.02,sites),fill(0.005,sites),
        strength,fill(0.005,1,1),reshape(complex.(0.01strength),sites,sites,1,1),
        reshape(0.005strength,sites,sites,1,1),pair.plus,pair.minus,bose)
    m = 3sites
    modes = Matrix{ComplexF64}(I,m,m)
    if transformed
        # Невырожденное неортогональное W с комплексными хвостами в соседях.
        for j in 1:m-1
            modes[j,j+1] = 0.1im
            modes[j+1,j] = -0.07
        end
    end
    coordinate = (collect(1:m) .- (m+1)/2)./sites
    h0 = SymTridiagonal(0.1 .- voltage .* coordinate,fill(-0.07,m-1))
    h = reshape(modes'*h0*modes,m,m,1)
    s = ScaleSystem()
    weights = copy(pair.weights)
    wrong_measure && (weights .*= 0.975)
    return LT.LinkedProblem(E,weights,wk,modes,sites,[-1,0,1],offset_sign*voltage,
        transformed ? 2 : 1,h,fill(-0.07,sites+1,1),zeros(ComplexF64,sites,sites,1,5),kernel;
        spin_degeneracy=2,current_scale=ustrip(u"A/cm^2",s.J₀),density_scale=inv(1e4*s.L₀_m^2),
        target_dimless=target,energy_scale_eV=s.E₀_eV)
end

function field_input(p)
    src = zeros(p.r^2,2,p.ne,1,5)
    for (i,E) in enumerate(p.en), c in 1:5
        gamma = 0.012*(1+0.08c)*(1+0.15cos(3*E+c))
        f = 0.13+0.68/(1+exp(5*E-0.1c))
        src[1:p.r,1,i,1,c] .= f*gamma
        src[1:p.r,2,i,1,c] .= (1-f)*gamma
    end
    return src
end

# Независимый расчёт PV. Интегрируем производную кусочно-линейной
# ширины с весом log|x-E| без nodal_hat_pv и причинных строк.
function chain_pv(x,width,E)
    F(t) = iszero(t) ? 0. : t*(log(abs(t))-1)
    return sum((width[i+1]-width[i])/(x[i+1]-x[i])*(F(E-x[i])-F(E-x[i+1]))
        for i in 1:length(x)-1)/(2π)
end

function chain_reference(p,src,v;potential=zeros(p.nz))
    sites = p.nz
    periods = repeat([-1,0,1];inner=sites)
    rows = (sites+1):2sites
    z = ((1:3sites) .- (3sites+1)/2)./sites
    H = diagm(0=>0.1 .- v.*z .+ repeat(potential,3),
        1=>fill(-0.07,3sites-1),-1=>fill(-0.07,3sites-1))
    Sn = vec(sum(src[1,1,:,1,:];dims=2))
    Sp = vec(sum(src[1,2,:,1,:];dims=2))
    width = [0.;Sn+Sp;0.]
    x = [-1.025;p.en;1.025]
    # На эталоне 81 центр при шаге 1/40.
    n = round(Int,v*40)
    shifted(a,i) = 1≤i≤81 ? a[i] : 0.
    real_tail = Dict(i=>chain_pv(x,width,(i-41)/40) for i in 1-abs(n):81+abs(n))
    w = 2*0.1/(40*2π)
    current = zeros(sites+1)
    flux = zeros(sites+1)
    seam = zeros(81,2)
    profile = zeros(sites)
    modes = map(1:81) do e
        indices = e .+ periods.*n
        inn = [shifted(Sn,i) for i in indices]
        out = [shifted(Sp,i) for i in indices]
        E = (e-41)/40
        sigma = [real_tail[i] for i in indices] .- 0.5im.*(inn.+out)
        R = inv(Diagonal(E.-sigma)-H)
        L,U = R*Diagonal(inn)*R',R*Diagonal(out)*R'
        J = 0.14*w*p.current_scale.*imag.([L[i+1,i] for i in sites:2sites])
        current .+= J
        flux .+= (0.1*E).*J
        seam[e,:] .= (first(J),last(J))
        profile .+= w.*real.(diag(L)[rows])
        (;R,L,U,A=im*(R-R'))
    end
    return (;modes,profile,current,flux,seam)
end

# Прямой перебор каналов для скалярной цепи. При каждом знаке
# поля LO-перенос смещается на ±8 ячеек в локальной системе энергий.
function chain_scatter(ref)
    A = zeros(1,2,81,1,5)
    b = 1/expm1(2.)
    for (c,component) in enumerate((:L,:U)), i in 1:81
        f(j) = 1≤j≤81 ? real(getproperty(ref.modes[j],component)[2,2]) : 0.
        direction = c==1 ? 8 : -8
        lo = 0.01*((1+b)*f(i+direction)+b*f(i-direction))
        A[1,c,i,1,:] .= 0.1.*[lo,0.02*f(i),0.005*f(i),0.005*f(i),0.005*f(i)]
    end
    return A
end

function chain_component(src,c,energies)
    sn,sp = (src[1,i,:,1,c] for i in 1:2)
    width = [0.;sn+sp;0.]
    x = [-1.025;energies;1.025]
    ret = [chain_pv(x,width,e) for e in energies] .- 0.5im.*(sn.+sp)
    return (ret,sn,sp)
end
