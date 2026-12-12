# Отдельная синтетическая задача без параметров V843.
const CC = QCLNEGF.QCLDomain.CODATA
const ΔE = .01
const cap = 3.5u"meV"
const rings = 2
const sites = 3
const count_E = 81
const center = 4:6
const angle_count = 8

const Report = Dict{String,Any}()
metrics() = deepcopy(Report)

function physical_at(v; T=140., Tlo=140., thickness=10.)
    defaults = reference_parameters(;Tᴸ=T*u"K",Tᴸᴼ=Tlo*u"K")
    layer = Layer(;d=thickness*u"nm",material=:GaAs,x_Al=0.,Eᶜ=.01u"eV",mᶻᵣ=.067,
        m_parallelᵣ=.067,εᵣ=12.9,doped=true)
    overrides=(;layers=[layer],z₀=5u"nm",F_bias=v*1e7u"V/m",ħωᴸᴼ=.02u"eV",
        interfaces=empty(defaults.interfaces))
    return PhysicalParameters((get(overrides,k,getproperty(defaults,k))
        for k in fieldnames(PhysicalParameters))...)
end

function prepare(;bias=.02,Tlo=140.)
    phys=physical_at(bias;Tlo)
    s=ScaleSystem()
    n=NumericalParameters(;N_z=sites,N_b=sites,P_basis=1,N_E=count_E,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=rings,k_max=.2u"nm^-1",
        N_φ=angle_count,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g=build_grids(phys,n,s)
    @test maximum(abs,[g.x.-g.wˣ./2;last(g.x)+last(g.wˣ)/2] .- collect(0:3)./3)<16eps()
    profiles=build_profiles(phys,n,s,g)
    base,cert=LT.linked_reference_geometry(phys,n,s,g,profiles;
        local_rank=3,projection_tolerance=1e-12)
    @test cert.maximum_mode_loss<1e-12
    # Меняем Q и координаты конечного подпространства независимо.
    # Неортогональные комплексные хвосты затрагивают швы соседних периодов.
    Q=ComplexF64[cis(2π*i*j/3)/sqrt(3) for i in 0:2, j in 0:2]
    T=diagm(0=>ones(ComplexF64,9),-1=>fill(.09im,8),1=>fill(-.14,8))
    W=base.modes*T
    geom=merge(base,(;modes=W,local_frame=Q,
        hamiltonian=cat([T'*base.hamiltonian[:,:,k]*T for k in 1:rings]...;dims=3)))
    opt=ScatteringOptions(LO=true,acoustic=false,impurity=false,IFR=false,alloy=false)
    lo=LT.linked_reference_kernels(phys,s,g,profiles,Q,opt;lo_longitudinal=:continuum).kernel
    la=LT.linked_inelastic_la(phys,s,g,Q;max_bytes=2^23,cutoff=cap,order=20,
        phase_limit=6.,nangle=angle_count,workers=2)
    kTlo=ustrip(u"J",CC.kᴮ*phys.Tᴸᴼ)/s.E₀_J
    kernels=LT.with_inelastic_la(lo,la;lo_thermal_energy=kTlo)
    anchor=zeros(ComplexF64,3,3,2,5)
    field=LT.linked_field_problem(geom,phys,s,g,kernels,anchor)
    return (;phys,s,n,g,geom,lo,la,kernels,anchor,field,W,Q)
end

# Однородная сетка. Для сравнения не вызываем ни хэмильтонову сборку
# пакета, ни множители дисперсии из его системы единиц.
function hamiltonian(v,k)
    kinetic=ustrip(u"J*s",CC.ħ)^2/(2*.067*ustrip(u"kg",CC.m₀)*1e-16*ustrip(u"J",.1u"eV"))
    t=-9kinetic
    coord=collect(-4:4)./3
    onsite=.1-2t+kinetic*[0.,4.][k]
    H=diagm(0=>onsite .- v.*coord,1=>fill(t,8),-1=>fill(t,8))
    return H,t
end

function reversed_problem(x)
    p=x.field.problem
    # Внутренний знаковый эталон. Публикуемый вход PhysicalParameters
    # допускает только неотрицательное F_bias. Строим H− из H+ и 2F(z−z₀).
    mirror=2p.geo.voltage.*(x.W'*Diagonal(collect(-4:4)./3)*x.W)
    H=p.h .+ mirror
    return LT._linked_problem(Val(:centers),p.en,p.we,p.wk,p.geo.modes,p.nb,
        p.geo.offsets,-p.geo.voltage,p.geo.reach,H,p.hops,p.const_by_channel,p.v;
        p.spin_degeneracy,p.current_scale,p.density_scale,p.target_dimless,p.energy_scale_eV)
end

# Коэффициенты в СИ. Независимая квадратура в положительной половине
# оси qz с комплексной фазой и явным суммированием её сопряжения.
function material(phys)
    E=ustrip(u"J",.1u"eV")
    L=1e-8
    v=ustrip(u"m/s",phys.v_s)
    hv=ustrip(u"J*s",CC.ħ)*v/(E*L)
    kT=ustrip(u"J",CC.kᴮ*phys.Tᴸ)/E
    kTlo=ustrip(u"J",CC.kᴮ*phys.Tᴸᴼ)/E
    strength=ustrip(u"J",phys.Ξ)^2*kT/(ustrip(u"kg/m^3",phys.ρ_m)*v^2*L^3*E)
    return (;kT,kTlo,hv,strength)
end
function acoustic_integral(x)
    m=material(x.phys)
    # Узлы Гаусса из трёхдиагональной задачи ортогональных полиномов.
    rule=eigen(SymTridiagonal(zeros(48),[i/sqrt(4i^2-1) for i in 1:47]))
    C=zeros(3,3,5,2,2)
    for ko in 1:2, ki in 1:2, a in 1:angle_count
        k,l=x.g.κ[ki],x.g.κ[ko]
        q=sqrt(max(0.,k*k+l*l-2k*l*cos(π*(a-.5)/angle_count)))
        z(u)=sqrt(max(0.,(u/m.hv)^2-q^2))
        for j in 0:3
            lo,hi=z(j*ΔE),z(min(3.5,j+1)*ΔE)
            lo<hi || continue
            for b in 1:48
                t=(hi+lo)/2+(hi-lo)*rule.values[b]/2
                weight=(hi-lo)*rule.vectors[1,b]^2*m.strength/(2π*angle_count)
                α=m.hv*sqrt(t^2+q^2)/ΔE-j
                phase=cis.(t.*x.g.x).*sinc.(t.*x.g.wˣ./(2π))
                both=2 .* real.(phase*phase')
                C[:,:,j+1,ki,ko] .+= (weight*(1-α)).*both
                C[:,:,j+2,ki,ko] .+= (weight*α).*both
            end
        end
    end
    return C
end
function optical_integral(x)
    # Полная ось qz даёт exp(−λ|z−z'|)/(2λ).
    p=x.phys
    e=ustrip(u"C",CC.e)
    scale=e^2*ustrip(u"J",p.ħωᴸᴼ)*(1/p.ε_∞-1/p.ε_s)/
        (4*ustrip(u"F/m",CC.ε₀)*x.s.E₀_J^2*x.s.L₀_m)
    C=zeros(3,3,2,2)
    for ko in 1:2, ki in 1:2, θ in x.g.φ
        k,l=x.g.κ[ki],x.g.κ[ko]
        screening=ustrip(u"m^-1",p.qᴸᴼ_s)*x.s.L₀_m
        λ=sqrt(screening^2+k^2+l^2-2k*l*cos(θ))
        C[:,:,ki,ko] .+= (scale/(λ*length(x.g.φ))).*exp.(-λ.*abs.(x.g.x.-x.g.x'))
    end
    return C
end

# Комплексные невырожденные матрицы в реальных ячейках.
function injection(x;thermal=false)
    src=zeros(ComplexF64,3,3,2,count_E,2,2)
    kT=material(x.phys).kT
    for ch in 1:2, k in 1:2, (i,E) in enumerate(x.g.ε)
        z=ComplexF64[1,.51cis(3*E+.2*k),.7cis(.4ch-E)]
        A=(.019+.004ch+.003sin(k*E)).*(I + .23 .* (z*z'))
        arg=thermal ? E/kT : 4*E-.35*k+.1ch
        src[:,:,1,i,k,ch].=A./(1+exp(arg))
        src[:,:,2,i,k,ch].=A./(1+exp(-arg))
    end
    return src
end
function packed(x,data)
    result=zeros(9,2,count_E,2,5)
    for ch in 1:2, k in 1:2, i in 1:count_E, side in 1:2
        B=x.Q'*data[:,:,side,i,k,ch]*x.Q
        result[:,side,i,k,ch].=(real(B[1,1]),real(B[2,2]),real(B[3,3]),
            real(B[1,2]),imag(B[1,2]),real(B[1,3]),imag(B[1,3]),real(B[2,3]),imag(B[2,3]))
    end
    return result
end

# Первое и последнее продления на один шаг до нулевой ширины входят
# в ту же вторую разность первообразной log|E−ε| с целым индексом.
function pv(j)
    F(y)=iszero(y) ? 0. : y*(log(abs(y))-1)
    return (F(j-1)-2F(j)+F(j+1))/(2π)
end
function resolvents(x,S,v)
    stride=round(Int,v/ΔE)
    G=zeros(ComplexF64,9,9,4,count_E,2)
    old=dropdims(sum(S;dims=6);dims=6)
    for k in 1:2
        H,t=hamiltonian(v,k)

        ext=1-abs(stride):count_E+abs(stride)
        realpart=Dict(i=>sum(pv(i-l).*(old[:,:,1,l,k]+old[:,:,2,l,k]) for l in 1:count_E) for i in ext)
        for i in 1:count_E
            E=(i-41)*ΔE
            Sn=zeros(ComplexF64,9,9)
            Sp=similar(Sn)
            fill!(Sp,0.)
            Re=zeros(ComplexF64,9,9)
            for period in -1:1
                e=i+period*stride
                indices=(4+3period):(6+3period)
                Re[indices,indices].=realpart[e]
                if 1≤e≤count_E
                    Sn[indices,indices].=old[:,:,1,e,k]
                    Sp[indices,indices].=old[:,:,2,e,k]
                end
            end
            R=inv(E*I-H-Re+.5im.*(Sn+Sp))
            G[:,:,1,i,k].=R
            G[:,:,2,i,k].=R*Sn*R'
            G[:,:,3,i,k].=R*Sp*R'
            G[:,:,4,i,k].=im.*(R-R')
        end
    end
    return G
end

function phonon_pairs(x,G,C,Clo)
    m=material(x.phys)
    strength=1/expm1(.2/m.kTlo)
    # Никакой связи с ветвями, смещёнными за пределы представленных центров.
    S=zeros(ComplexF64,3,3,2,count_E,2,2)
    heat=zeros(2)
    action=zeros(2)
    for ko in 1:2, ki in 1:2, j in (0,1,2,3,4,20)
        ch=j==20 ? 1 : 2
        K=j==20 ? Clo[:,:,ki,ko] : C[:,:,j+1,ki,ko]
        y=j*ΔE/m.kT
        a,b = if j==20
            (1+strength,strength)
        elseif j==0
            (.5,.5)
        else
            (y/2*(1+1/expm1(y)),y/2/expm1(y))
        end
        wi,wo=x.g.wᵏ[ki],x.g.wᵏ[ko]
        for l in 1:count_E-j
            h=l+j
            Lh=G[center,center,2,h,ki]
            Uh=G[center,center,3,h,ki]
            Ll=G[center,center,2,l,ko]
            Ul=G[center,center,3,l,ko]
            S[:,:,1,l,ko,ch].+=wi*a.*K.*Lh
            S[:,:,2,h,ki,ch].+=wo*a.*K.*Ul
            S[:,:,1,h,ki,ch].+=wo*b.*K.*Ll
            S[:,:,2,l,ko,ch].+=wi*b.*K.*Uh
            em=a*real(tr((K.*Lh)*Ul))
            ab=b*real(tr((K.*Ll)*Uh))
            weight=wi*wo*ΔE*2/(2π)*j*ΔE
            heat[ch]-=weight*(em-ab)
            action[ch]+=weight*(em+ab)
        end
    end
    return S,heat,action
end

function observations(x,G,next,v)
    stride=round(Int,v/ΔE)
    J=zeros(4)
    flux=zeros(4)
    bins=zeros(count_E,2)
    profile=zeros(3)
    num=den=0.
    p=x.field.problem
    occ=zeros(ComplexF64,3,3,2,count_E,2,2)
    occ[:,:,:,:,:,1].=G[center,center,2:3,:,:]
    for k in 1:2, i in 1:count_E
        w=2ΔE*x.g.wᵏ[k]/(2π)
        L=G[:,:,2,i,k]
        t=last(hamiltonian(v,k))
        profile .+= w.*real.(diag(L)[center])
        j = [-2t*w*imag(L[z+1,z]) for z in 3:6]
        J .+= j
        bins[i,1]+=first(j)
        bins[i,2]+=last(j)
        flux .+= ((i-41)*ΔE).*j
        A=zeros(ComplexF64,9,9)
        for period in -1:1
            q=i+period*stride
            if 1≤q≤count_E
                rows=(4+3period):(6+3period)
                A[rows,rows].=next[:,:,1,q,k,1]+next[:,:,1,q,k,2]
            end
        end
        R=G[:,:,1,i,k]
        num+=w*norm((R*A*R')[center,center]-L[center,center])^2
        den+=w*norm(L[center,center])^2
    end
    return (;J,flux,bins,profile,rK=sqrt(num/den),occ=packed(x,occ)[:,:,:,:,1])
end

# Значения действительной части из интеграла шляпок по реальным матрицам,
# без упаковки и общей реализации packed_source_residual.
function reference_residual(x,S,next)
    numerator=zeros(3,2)
    denominator=zeros(3,2)
    for k in 1:2,c in 1:2
        function allfields(Y)
            out=zeros(ComplexF64,3,3,count_E,3)
            out[:,:,:,2].=Y[:,:,1,:,k,c]
            out[:,:,:,3].=Y[:,:,2,:,k,c]
            gamma=out[:,:,:,2]+out[:,:,:,3]
            for i in 1:count_E
                out[:,:,i,1].=sum(pv(i-l).*gamma[:,:,l] for l in 1:count_E)-.5im.*gamma[:,:,i]
            end
            return out
        end
        old=allfields(S)
        new=allfields(next)
        for comp in 1:3
            numerator[comp,c]+=x.g.wᵏ[k]*norm(old[:,:,:,comp]-new[:,:,:,comp])^2
            denominator[comp,c]+=x.g.wᵏ[k]*norm(new[:,:,:,comp])^2
        end
    end
    return sqrt.(numerator./denominator)
end
