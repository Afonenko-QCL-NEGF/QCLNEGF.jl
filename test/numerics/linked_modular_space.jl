module LinkedModularSpaceTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Разные массы в плоскости и вдоль z. Ни один слой не имеет того же
# шага, что соседний. Сетка и граничные добавки относятся к одному H.
function fixture()
    layers = [Layer(d=d*u"nm", material=:AlGaAs,x_Al=al,Eᶜ=edge*u"meV",mᶻᵣ=m,
        m_parallelᵣ=mp,εᵣ=12.9,doped=doped) for (d,al,edge,m,mp,doped) in
        ((3.7,.25,210.,.085,.102,false),(5.2,0.,0.,.067,.071,true),(4.1,.1,80.,.075,.084,false))]
    defaults = reference_parameters(;V_period=0u"mV",Tᴸ=140u"K",Tᴸᴼ=140u"K")
    changes = (;layers,z₀=0u"nm",E_ref=10u"meV",interfaces=[0.,3.7,8.9].*u"nm")
    p = PhysicalParameters((get(changes,k,getproperty(defaults,k)) for k in fieldnames(PhysicalParameters))...)
    s = ScaleSystem()
    n = NumericalParameters(;N_z=17,N_b=2,P_basis=1,N_k=3,N_E=41,N_φ=8,N_qz=13,
        spatial_layer_cells=[4,6,7],E_min=-0.3u"eV",E_max=0.5u"eV",M_E=0.04u"eV",
        k_max=0.5u"nm^-1",qz_max=4u"nm^-1",η_seed=0.5u"meV")
    g = build_grids(p,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,5,11,18]]-[0.,3.7,8.9,13.])<=16eps(Float64)*13
    @test maximum(abs,faces[[1,5,11]]-ustrip.(u"nm",p.interfaces))<=16eps(Float64)*13
    profiles = LT.linked_sheet_profiles(p,n,s,g,6.1u"nm")
    geo,_ = LT.linked_reference_geometry(p,n,s,g,profiles;
        local_rank=n.N_z,projection_tolerance=1e-12,coordinates=true)
    chain = LT.linked_bdd_chain(p,n,s,g,profiles,geo;periods=3)
    return (;p,s,n,g,profiles,chain)
end

# Независимая разностная форма в огибающих, с физическими торцами.
function exact_hamiltonian(a,offsets,k,U,V)
    (;s,g,profiles) = a
    periods = length(offsets)
    width = repeat(g.wˣ,periods)
    rm = width .* repeat(profiles.mᶻᵣ,periods)
    C = QCLNEGF._C̄(s)
    conductance = C ./ [first(rm);(rm[1:end-1]+rm[2:end])/2;last(rm)]
    base = Matrix(Diagonal(1 ./ sqrt.(width)))
    D = [base[1:1,:];diff(base;dims=1);-base[end:end,:]]
    x = [m-.5+z/sum(g.wˣ) for m in offsets for z in g.x]
    profile = profiles.Eᶜ .+ C*g.κ[k]^2 ./ profiles.m_parallelᵣ .+ U
    return D'*Diagonal(conductance)*D + Diagonal(repeat(profile,periods)-V*x)
end

fourier(n) = [cispi(2*(i-1)*(j-1)/n)/sqrt(n) for i in 1:n,j in 1:n]
function sources(r,count)
    n,p,σ = ntuple(_->zeros(ComplexF64,r,r,count),3)
    for j in 1:count
        # Ненулевая мнимая часть позволяет обнаружить потерю сопряжения.
        n[:,:,j] .= Hermitian(diagm(0=>fill(.031+.013j,r),1=>fill(.004im,r-1)))
        p[:,:,j] .= Hermitian(diagm(0=>fill(.087-.007j,r),1=>fill(.003,r-1)))
        σ[:,:,j] .= Diagonal(fill(.007j,r)) .- .5im .* (n[:,:,j]+p[:,:,j])
    end
    return (;σ,n,p)
end

function diagonal_blocks(A)
    r,_,periods = size(A)
    B = zeros(ComplexF64,r*periods,r*periods)
    for j in 1:periods
        rows = (j-1)*r+1:j*r
        B[rows,rows] .= A[:,:,j]
    end
    return B
end

@testset "Открытое окно, ограничение памяти и вложенные подпространства" begin
    a = fixture()
    c = a.chain
    config = (;periods=5,phases=15,tails=4)
    plan = LT.linked_modular_space_plan(c;modes=8,config...)
    @test plan.fits && plan.rank==40 && plan.width==8
    @test_throws ArgumentError LT.linked_modular_space(c;modes=8,config...,max_bytes=Int(plan.required_bytes)-1)
    @test_throws ArgumentError LT.linked_modular_space(c;modes=18)
    @test_throws ArgumentError LT.linked_modular_space(c;modes=5,tails=2,phases=4)
    @test_throws ArgumentError LT.linked_modular_space(c;periods=1)
    widths = copy(c.spatial.widths)
    widths[1] *= 1.01
    @test_throws ArgumentError LT.linked_modular_space((;c...,spatial=(;c.spatial...,widths)))
    @test_throws ArgumentError LT.linked_modular_space((;c...,x=reverse(c.x)))
    @test_throws ArgumentError LT.linked_modular_space((;c...,diagonal=2c.diagonal))
    w5 = LT.linked_modular_space(c;modes=5,config...)
    w8 = LT.linked_modular_space(c;modes=8,config...)
    @test w5.offsets == -2:2
    @test size(w5.W)==(85,25) && size(w8.W)==(85,40)
    @test w5.diagnostics.minimum_overlap>0 && w5.diagnostics.minimum_singular>0
    @test w8.diagnostics.orthogonality<=2e-12
    @test all(>(0),w8.diagnostics.bloch_gaps)
    @test norm(w5.W - w8.W*(w8.W'*w5.W))<5e-12
    # Младшие столбцы вложены и после ортонормировки открытой цепи.
    low = [8j+i for j in 0:4 for i in 1:5]
    B = w8.W[:,low]
    @test norm(w5.W-B*(B'*w5.W))<5e-12
    zero_tail = LT.linked_modular_space(c;modes=5,periods=5,phases=15,tails=0)
    @test zero_tail.diagnostics.discarded_tail>w5.diagnostics.discarded_tail
    @test norm(zero_tail.W*zero_tail.W'-w5.W*w5.W')>1e-6
    U = collect(range(-.02,.03;length=17))
    H = exact_hamiltonian(a,w5.offsets,2,U,.037)
    h5 = LT.linked_modular_hamiltonian(w5,2,U,.037)
    @test h5 ≈ w5.W'*H*w5.W rtol=2e-12
    # Ошибочная периодическая связь физических торцов обнаруживается.
    closed = copy(H)
    closed[1,end] = closed[end,1] = c.hop
    @test norm(h5-w5.W'*closed*w5.W)>1e-6
    v = LT.linked_modular_velocity(w5,2,U,.037)
    Q = I-w5.W*w5.W'
    Z = Diagonal([m+x for m in w5.offsets for x in c.x])
    @test v.difference ≈ im*w5.W'*(H*Q*Z-Z*Q*H)*w5.W atol=5e-11
    @test norm(v.difference)>1e-7
end

@testset "Обе кинетики, все срезы и смена рамы" begin
    a = fixture()
    c = a.chain
    z = LT.linked_modular_space(c)
    @test isone(z.W)
    U = collect(range(-.018,.027;length=17))
    @test norm(LT.linked_modular_velocity(z,2,U,.029).difference)<5e-12
    (;σ,n,p) = sources(17,z.periods)
    E = .813
    rotated = (;z...,W=z.W*fourier(size(z.W,2)))
    for V in (-.039,0.,.039)
        H = exact_hamiltonian(a,z.offsets,2,U,V)
        G = inv(E*I-H-diagonal_blocks(σ))
        L,P = map(X->G*diagonal_blocks(X)*G',(n,p))
        rows = 18:34
        hops = [c.hop;c.links;c.hop]
        current = 2hops .* imag.([L[i,i+1] for i in 17:34])
        for space in (z,rotated)
            point = LT.linked_modular_resolvent(space,2,E,U,V,σ,n,p;balance=true)
            @test point.G ≈ G[rows,rows] rtol=5e-11
            @test point.L ≈ L[rows,rows] rtol=5e-11
            @test point.P ≈ P[rows,rows] rtol=5e-11
            @test point.density ≈ real.(diag(L[rows,rows])) rtol=5e-11
            @test point.current ≈ current rtol=5e-10 atol=5e-12
            @test norm(point.balance.excluded) < 5e-11
            @test norm(point.balance.residual) < 5e-11
            @test point.balance.collision ≈ diff(current) rtol=1e-9 atol=5e-11
            @test point.jump < 2e-11 && point.residual < 1e-12
            @test point.A ≈ point.L+point.P rtol=2e-11
            @test point.anti ≈ diag(point.G,1)-diag(point.G,-1)
            upper = LT.linked_modular_resolvent(space,2,E+.04im,U,V,σ)
            @test upper.G ≈ inv((E+.04im)*I-H-diagonal_blocks(σ))[rows,rows] rtol=5e-11
            @test isnothing(upper.L) && isnothing(upper.P) && isnothing(upper.jump)
        end
    end
    broken = LT.linked_modular_resolvent(z,2,E,U,.039,σ,n,zero(p))
    @test broken.jump>.05
    @test_throws ArgumentError LT.linked_modular_resolvent(z,2,E+.1im,U,.039,σ,n,p)
    @test_throws ArgumentError LT.linked_modular_resolvent(z,2,E-.1im,U,.039,σ)
    @test_throws ArgumentError LT.linked_modular_resolvent(z,2,E,U,.039,σ,n)
    @test_throws ArgumentError LT.linked_modular_resolvent(z,2,E,U,.039,σ;balance=true)
    @test_throws ArgumentError LT.linked_modular_resolvent(z,2,Inf,U,.039,σ)
    @test_throws ArgumentError LT.linked_modular_resolvent(z,2,E,U,.039,σ;centres=[1,1])
    @test_throws ArgumentError LT.linked_modular_resolvent(z,2,E,U,.039,σ;centres=[2])
    @test_throws ArgumentError LT.linked_modular_hamiltonian(z,0,U,.039)
    @test_throws ArgumentError LT.linked_modular_hamiltonian(z,2,U,NaN)
    @test_throws DimensionMismatch LT.linked_modular_hamiltonian(z,2,U[1:15],.039)
    @test_throws DimensionMismatch LT.linked_modular_resolvent(z,2,E,U,.039,σ[:,:,1:2])
    @test_throws DimensionMismatch LT.linked_modular_resolvent(z,2,E,U,.039,σ,n,p[1:16,:,:])
    p[1,2,1] += .2im
    @test_throws ArgumentError LT.linked_modular_resolvent(z,2,E,U,.039,σ,n,p)
end

@testset "Проекция локальной вершины и срезы общей цепи" begin
    a = fixture()
    c = a.chain
    U = collect(range(-.023,.019;length=17))
    w = LT.linked_modular_space(c;modes=5,periods=4,phases=13)
    @test w.offsets == -2:1
    frame = fourier(17)[:,1:11]
    (;σ,n,p) = sources(11,w.periods)
    lift(X) = cat((frame*b*frame' for b in eachslice(X;dims=3))...;dims=3)
    B = LT.linked_modular_project(w,n;frame)
    @test B ≈ w.W'*diagonal_blocks(lift(n))*w.W rtol=2e-12
    @test norm(B[1:5,6:10])>1e-9
    @test_throws ArgumentError LT.linked_modular_project(w,n;frame=2frame)
    @test_throws DimensionMismatch LT.linked_modular_project(w,n)
    centred = LT.linked_modular_resolvent(w,2,.613,U,-.031,σ,n,p;frame,centres=[0,-1],balance=true)
    @test centred[1].energy == .613
    @test centred[2].energy ≈ .613+.031
    @test centred[2].current[end] ≈ centred[1].current[1] atol=2e-12
    @test centred[1].jump < 2e-11
    @test norm(centred[1].balance.residual) < 5e-11
    @test norm(centred[1].balance.excluded) > 1e-9
    # Ковариантность относительно комплексного поворота всех мод.
    v = (;w...,W=w.W*fourier(size(w.W,2)))
    other = LT.linked_modular_resolvent(v,2,.613,U,-.031,lift(σ),lift(n),lift(p))
    @test centred[1].L ≈ other.L rtol=5e-11
    @test centred[1].P ≈ other.P rtol=5e-11
    @test centred[1].current ≈ other.current rtol=5e-10 atol=5e-11
    # Вклад отдельной вершины до проекции либо после развёртки L.
    V = diagonal_blocks(lift(σ))
    D = Diagonal(collect(1.:size(B,1)))
    C = LT.linked_modular_project(w,σ;frame)
    @test C*D*C' ≈ w.W'*(V*(w.W*D*w.W')*V')*w.W rtol=5e-11
end

@testset "Общие физические торцы и существующая рекурсия БДД" begin
    a = fixture()
    c = a.chain
    U = zeros(17)
    z = LT.linked_modular_space(c;periods=5)
    (;σ,n,p) = sources(17,3)
    rings = size(c.diagonal,2)
    expand(X) = repeat(reshape(X,17,17,3,1),1,1,1,rings)
    src = (;n=expand(n),p=expand(p),f=fill(.5,3),fb=fill(.5,3))
    energies = complex.([.565,.594,.623])
    for stride in (-1,1)
        out = LT._field_chain(c,LT._field_frame(c),energies,expand(σ),U,.029,stride,1;
            sources=src,shared_contacts=true)
        q = collect(2 .+ stride .* (-1:1))
        pad(X) = cat(zeros(17,17,1),X[:,:,q],zeros(17,17,1);dims=3)
        points = LT.linked_modular_resolvent(z,2,energies[2],U,.029stride,
            pad(σ),pad(n),pad(p);centres=-1:1)
        for (f,e) in zip(points,q)
            @test out.green[:,:,e,2] ≈ f.G rtol=5e-10
            @test out.kinetics[1].green[:,:,e,2] ≈ f.L rtol=5e-10
            @test out.kinetics[2].green[:,:,e,2] ≈ f.P rtol=5e-10
            @test out.kinetics[1].flow[:,e,2] ≈ f.flow rtol=5e-10 atol=5e-11
            @test out.kinetics[2].flow[:,e,2] ≈ f.flow_p rtol=5e-10 atol=5e-11
        end
    end
end
end
