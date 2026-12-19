module LinkedBDDTailTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_la_reference.jl")

function fixture(;nk=2,layers=nothing,rank=3)
    p,s = physical_at(0.),ScaleSystem()
    if !isnothing(layers)
        change = (;layers,interfaces=[0.,3.,7.].*u"nm",Δᴵᶠᴿ=.15u"nm",
            ΔV_alloy=1.0u"eV",Ω₀=.045u"nm^3")
        p = PhysicalParameters((get(change,k,getproperty(p,k)) for k in fieldnames(PhysicalParameters))...)
    end
    n = NumericalParameters(;N_z=3,N_b=rank,P_basis=1,N_E=count_E,N_k=nk,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",k_max=.2u"nm^-1",
        N_φ=angle_count,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(p,n,s)
    profiles = isnothing(layers) ? LT.linked_sheet_profiles(p,n,s,g,5u"nm") : build_profiles(p,n,s,g)
    geo,_ = LT.linked_reference_geometry(p,n,s,g,profiles;local_rank=rank,projection_tolerance=.99)
    chain = LT.linked_bdd_chain(p,n,s,g,profiles,geo;periods=3)
    return (;p,n,s,g,profiles,geo,chain)
end

function kernels(x,b)
    (;p,s,profiles,chain) = x
    g = b.source_grids
    Q = ComplexF64.(chain.frame)
    opt = ScatteringOptions(LO=true,acoustic=false,impurity=true,
        IFR=!isempty(p.interfaces),alloy=!isnothing(p.Ω₀))
    lo = LT.linked_reference_kernels(p,s,g,profiles,Q,opt;lo_longitudinal=:continuum).kernel
    la = LT.linked_inelastic_la(p,s,g,Q;max_bytes=2^23,cutoff=cap,order=20,
        phase_limit=6.,nangle=angle_count,workers=1)
    return LT.with_inelastic_la(lo,la)
end

function control(x,b,v;kw...)
    t = v.la.kT
    return LT.linked_bdd_tail_audit(x.chain,b,v;potential=zeros(3),mu=.1,thermal_energy=t,
        phonon_energy=.2,probes=[.1+π*t*im,.1+3π*t*im],max_bytes=2^24,kw...)
end

@testset "Отдельные меры E, k и k′ с сохранением старого края" begin
    x = fixture()
    g = x.g
    plan(;kw...) = LT.linked_bdd_panels(g;max_nodes=256,kw...)
    no = plan()
    @test no.energy.nodes == g.ε && no.energy.weights == g.wᴱ
    @test no.k.nodes == no.k_prime.nodes == g.κ
    @test no.k.weights == no.k_prime.weights == g.wᵏ
    @test no.indices == [1,2]
    @test no.k.weights !== g.wᵏ && no.energy.nodes !== g.ε
    b = plan(lower=((-1.,3),(-1.5,4)),upper=((.6,4),(1.2,5)),
        k=((3.,4),),k_prime=((2.15,3),(3.1,3)))
    for (a,orig) in ((b.energy,no.energy),(b.k,no.k),(b.k_prime,no.k_prime))
        @test a.nodes[a.inner] == orig.nodes
        @test a.weights[a.inner] == orig.weights
        @test all(>(0),a.weights) && all(>(0),diff(a.nodes))
    end
    @test sum(b.energy.weights) ≈ 2.7 rtol=2e-15
    @test sum(b.k.weights) ≈ 3^2/(4π) rtol=2e-15
    @test sum(b.k_prime.weights) ≈ 3.1^2/(4π) rtol=2e-15
    @test dot(b.k.weights[3:end],b.k.nodes[3:end].^4) ≈ (3^6-2^6)/(12π) rtol=1e-14
    @test b.k.weights[2] != fixture(nk=3).g.wᵏ[end]
    @test plan(k=((3.,4),)).k_prime == no.k_prime
    @test plan(k_prime=((3.,4),)).k == no.k
    @test plan(source=fixture(nk=5).g).indices == [1,5]
    axis = LT.linked_bdd_window(LT.linked_contour_grid(20,.2,.12),.2,.1;periods=3,stride=0).working
    line = plan(energy=axis,upper=((last(axis.edges)+.1,2),),max_nodes=4096).energy
    @test line.nodes[line.inner]==axis.nodes && line.weights[line.inner]==axis.weights
    @test line.bounds == (first(axis.edges),last(axis.edges))
    for bad in ((;lower=((0.,3),)),(;upper=((.8,1),)),(;k=((-1.,3),)),
            (;k_prime=((3.,3),(2.5,2))),(;max_nodes=80),(;upper=((.9,8),),max_nodes=85),
            (;energy=merge(axis,(;weights=2axis.weights)),max_nodes=4096))
        @test_throws ArgumentError plan(;bad...)
    end
end

@testset "Точные полюса открытой БДД и отдельные внешние вклады" begin
    x = fixture()
    plan(order) = LT.linked_bdd_panels(x.g;max_nodes=512,lower=((-1.,order),),
        upper=((1.2,order),),k=((3.,4),),k_prime=((2.15,3),(3.1,3)))
    b = plan(18)
    v = kernels(x,b)
    a = control(x,b,v)
    @test a.status == :conditional && a.physical_validation == :pending
    @test max(a.check.moments,a.check.dispersion,a.check.residual,a.check.reciprocity) < 1e-12
    @test a.check.sigma_moment < 1e-12
    @test a.check.min_psd >= -1e-12
    @test norm(a.rebuild.delta_real_sigma) > 1e-5
    @test norm(a.rebuild.delta_green) > 1e-5
    @test all(j->norm(a.terms[:,:,:,:,:,j])>0,1:5)
    @test sum(a.profile[:,:,2]) > 0
    @test sum(a.profile[:,3,:]) > 0
    # Аналитическая цепь без построителя БДД. Вычеты периодических
    # блоков получаем непосредственно из нормированных синусов.
    H,t = hamiltonian(0.,1)
    Q = x.chain.frame
    energies(u) = [H[1,1]+2t*cospi(j/10)-t*u^2/9 for j in 1:9]
    psi(j) = sqrt(2/10) .* sinpi.((4:6).*j./10)
    f(E) = inv(1+exp((E-.1)/v.la.kT))
    for (i,u) in pairs(b.k.nodes)
        s = a.target[i]
        e = energies(u)
        @test s.energy ≈ e rtol=1e-13
        @test sum(s.mass;dims=3)[:,:,1] ≈ I atol=1e-13
        @test s.moments[2] ≈ Q'*(H[4:6,4:6]-(t*u^2/9)*I)*Q rtol=1e-13
        @test vec(sum(s.occupied;dims=2)) ≈ sum(f(e[j])*abs2.(psi(j)) for j in 1:9) atol=1e-14
        outer = findall(x->.4<x<=1.2,e)
        reference = sum(psi(j)*psi(j)' for j in outer)
        @test s.mass[:,:,3] ≈ Q'*reference*Q atol=1e-13
    end
    # Точная дисперсионная связь LO на всех энергиях, оба знака Ω.
    # Проверяем все k′, включая полюса за пределами новых панелей.
    nb = inv(expm1(.2/v.la.kT))
    for k in 1:2, (i,z) in pairs(a.probes)
        direct = zeros(ComplexF64,3,3)
        for (l,u) in pairs(b.k_prime.nodes), (j,e) in pairs(energies(u))
            shift = (nb+f(e))/(z-e+.2)+(nb+1-f(e))/(z-e-.2)
            direct .+= b.k_prime.weights[l]*shift .* v.lo_covariance[:,:,l,k] .* (psi(j)*psi(j)')
        end
        @test dropdims(sum(a.terms[:,:,i,k,1,:];dims=3);dims=3) ≈ Q'*direct*Q rtol=1e-12
        for m in 1:3
            sigma = a.rebuild.sigma[:,:,i,k,m]
            free,_ = hamiltonian(0.,k)
            response = inv(z*I-free-kron(Matrix(I,3,3),Q*sigma*Q'))
            @test a.rebuild.green[:,:,i,k,m] ≈ Q'*response[4:6,4:6]*Q rtol=1e-12
        end
    end
    coarse = control(x,plan(2),v)
    outer_error(t) = norm(t.quadrature.sampled[:,:,3]-t.quadrature.exact[:,:,3])
    @test outer_error(a.target[1]) < 1e-6*outer_error(coarse.target[1])
    @test coarse.rebuild.sigma == a.rebuild.sigma
    no = LT.linked_bdd_panels(x.g;max_nodes=100)
    initial = control(x,no,kernels(x,no))
    @test initial.rebuild.sigma[:,:,:,:,1] ≈ a.rebuild.sigma[:,:,:,:,1] rtol=1e-13
    @test iszero(initial.rebuild.delta_green) && iszero(initial.rebuild.delta_real_sigma)
    @test norm(initial.terms[:,:,:,:,:,5]) > 0 # вне всякого покрытия
    @test iszero(initial.terms[:,:,:,:,:,2:4])
    @test iszero(initial.profile[:,:,2])
    @test initial.profile[:,1,1] == a.profile[:,1,1]

    limited = control(x,b,v;max_bytes=Int(a.budget.required_bytes)-1)
    @test limited.status == :budget && !hasproperty(limited,:target)
    @test control(x,b,v;max_bytes=Int(a.budget.required_bytes)).status == :conditional
    for bad in ((;probes=[.1]),(;probes=[.41+.1im]),(;mu=NaN),(;thermal_energy=.04),
            (;phonon_energy=.1),(;potential=fill(NaN,3)),(;max_bytes=-1))
        @test_throws ArgumentError control(x,b,v;bad...)
    end
    @test_throws DimensionMismatch control(x,b,v;potential=zeros(2))
    @test_throws ArgumentError control(x,no,v)
    for axis in (:energy,:k,:k_prime)
        changed = deepcopy(b)
        getproperty(changed,axis).weights[1] *= 2
        @test_throws ArgumentError control(x,changed,v)
    end
    corrupt = deepcopy(v)
    corrupt.la.covariance[:,:,1,1] .= -1.
    @test_throws ArgumentError control(x,b,corrupt)
end

@testset "Пять каналов на общей БДД при независимой густоте k′" begin
    layers = [Layer(d=d*u"nm",material=:AlGaAs,x_Al=x,Eᶜ=edge*u"meV",mᶻᵣ=m,
        m_parallelᵣ=m,εᵣ=12.9,doped=iszero(x)) for (d,x,edge,m) in
        ((3.,.25,210.,.085),(4.,0.,0.,.067),(3.,.1,80.,.075))]
    x = fixture(;layers,rank=2)
    (;p,n,s,g,profiles,chain) = x
    b = LT.linked_bdd_panels(g;max_nodes=128,source=fixture(;nk=3,layers).g,
        upper=((1.25,12),),k_prime=((2.6,2),))
    @test b.indices == [1,3]
    v = kernels(x,b)
    U = [.02,-.03,.01]
    a = control(x,b,v;potential=U)
    @test a.status == :conditional && a.check.sigma_moment < 1e-12
    @test all(j->norm(a.sigma_moment.coefficient[:,:,:,j])>0,1:5)
    # Полная тепловая подстановка штатной свёрткой на всех k′.
    # Здесь Грин получаем исключением соседей, без спектральных вычетов аудита.
    grid = b.source_grids
    nk = length(grid.κ)
    r = size(chain.frame,2)
    @test r < n.N_z
    geo,_ = LT.linked_reference_geometry(p,n,s,grid,profiles;local_rank=r,projection_tolerance=.99)
    eq = LT.linked_equilibrium_problem(geo,p,s,grid,v,zeros(ComplexF64,r,r,nk,5))
    op = LT._matsubara_scattering(eq.problem,eq.phonon_energy,eq.thermal_energy)
    diagonal = chain.diagonal[:,1] .+ (QCLNEGF._C̄(s) ./ profiles.m_parallelᵣ)*(grid.κ.^2)'
    ctx = LT._matsubara_chain(merge(chain,(;diagonal)),U)
    omega = op.transfer.omega
    bare = LT._matsubara_dyson(ctx,.1,omega,zeros(ComplexF64,r,r,length(omega),nk))
    fresh = LT._matsubara_scatter(op,bare.G;workers=1,direct=true)
    @test a.probes ≈ .1 .+ im.*omega[1:2] rtol=1e-14
    for j in 1:5
        all_poles = dropdims(sum(a.terms[:,:,:,:,j,:];dims=5);dims=5)
        @test all_poles ≈ fresh[:,:,1:2,b.indices,j] rtol=1e-10
    end
end
end
