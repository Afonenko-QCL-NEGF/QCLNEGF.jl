module LinkedBDDGeometryTests
using LinearAlgebra, Test, Unitful, QCLNEGF
import QCLNEGF.LinkedTransport as LT

function device(; voltage=0u"mV", interfaces=[0.,3.7,8.9], height=0.15u"nm")
    layers = [Layer(d=d*u"nm", material=:AlGaAs, x_Al=al, Eᶜ=edge*u"meV", mᶻᵣ=m,
        m_parallelᵣ=mp, εᵣ=12.9, doped=doped) for (d,al,edge,m,mp,doped) in
        ((3.7,.25,210.,.085,.102,false), (5.2,0.,0.,.067,.071,true), (4.1,.1,80.,.075,.084,false))]
    defaults = reference_parameters(;V_period=voltage,Δᴵᶠᴿ=height)
    changes = (;layers,z₀=1.5u"nm",E_ref=10u"meV",interfaces=interfaces .* u"nm")
    return PhysicalParameters((get(changes,k,getproperty(defaults,k)) for k in fieldnames(PhysicalParameters))...)
end

function fixture()
    p, s = device(), ScaleSystem()
    n = NumericalParameters(;N_z=17,N_b=2,P_basis=1,N_k=4,N_E=41,N_φ=8,N_qz=13,
        spatial_layer_cells=[4,6,7],E_min=-0.3u"eV",E_max=0.5u"eV",M_E=0.04u"eV",
        k_max=0.5u"nm^-1",qz_max=4u"nm^-1",η_seed=0.5u"meV")
    g = build_grids(p,n,s)
    # Независимый паспорт асимметричной структуры до сборки гамильтониана.
    faces = [g.x .- g.wˣ/2; last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs, faces[[1,5,11,18]]-[0.,3.7,8.9,13.]) <= 16eps(Float64)*13
    @test maximum(abs, faces[[1,5,11]]-ustrip.(u"nm",p.interfaces)) <= 16eps(Float64)*13
    profiles = LT.linked_sheet_profiles(p,n,s,g,6.1u"nm")
    geo,_ = LT.linked_reference_geometry(p,n,s,g,profiles;local_rank=7,projection_tolerance=.9)
    return (;p,n,s,g,profiles,geo)
end

function chain(a; periods=5, interface_count=3)
    return LT.linked_bdd_chain(a.p,a.n,a.s,a.g,a.profiles,a.geo;periods,interface_count)
end

# Прямой контроль через квадратичную форму разностей огибающих.
# Граничные строки D задают ноль в центре внешней фиктивной ячейки.
function complete(a, periods, k)
    (;s,g,profiles) = a
    widths = repeat(g.wˣ,periods)
    resist = widths .* repeat(profiles.mᶻᵣ,periods)
    C = QCLNEGF._C̄(s)
    conductance = C ./ [first(resist); (resist[1:end-1]+resist[2:end])/2; last(resist)]
    envelope = Matrix(Diagonal(1 ./ sqrt.(widths)))
    D = [envelope[1:1,:]; diff(envelope;dims=1); -envelope[end:end,:]]
    potential = repeat(profiles.Eᶜ .+ C*g.κ[k]^2 ./ profiles.m_parallelᵣ,periods)
    return D' * Diagonal(conductance) * D + Diagonal(potential)
end

function assemble(c, k)
    d = repeat(c.diagonal[:,k], c.periods)
    d[1] += c.left
    d[end] += c.right
    links = repeat([c.links; c.hop], c.periods)[1:end-1]
    return Matrix(SymTridiagonal(d,links))
end

@testset "Открытая БДД, два разных торца и поперечная масса" begin
    a = fixture()
    ordinary = chain(a;interface_count=0)
    @test ordinary.frame == a.geo.local_frame
    @test ordinary.frame isa Matrix{Float64}
    @test ordinary.x ≈ ((1e9a.s.L₀_m) .* a.g.x .- 1.5)/13
    for periods in (1,3,5)
        c = chain(a;periods)
        @test c.periods == periods
        @test c.left != c.right && c.hop < 0 && all(<(0), c.links)
        for k in eachindex(a.g.κ)
            H = complete(a,periods,k)
            @test assemble(c,k) ≈ H rtol=128eps(Float64)
            if periods == 3
                @test a.geo.modes' * H * a.geo.modes ≈ a.geo.hamiltonian[:,:,k] rtol=1e-11
                @test norm(assemble(merge(c,(;left=c.right,right=c.left)),k)-H) > 1e-3
                @test norm(assemble(merge(c,(;hop=-c.hop)),k)-H) > 1e-3
            end
        end
    end
    g = LT.linked_gauss_radial(a.g,[0.,.21,1.],[2,2])
    geo,_ = LT.linked_reference_geometry(a.p,a.n,a.s,g,a.profiles;local_rank=7,projection_tolerance=.9)
    gauss = merge(a,(;g,geo))
    @test assemble(chain(gauss),2) ≈ complete(gauss,5,2) rtol=128eps(Float64)
    g.wᵏ[2] += 1e-6
    g.wᵏ[3] -= 1e-6
    @test_throws ArgumentError chain(gauss)
end

@testset "Проектор по полным модам и физическим граням" begin
    a = fixture()
    c = chain(a)
    W = eigen(Symmetric(complete(a,3,1))).vectors[:,1:6]
    base = svd(reshape(W,17,:)).U[:,1:4]
    sites = zeros(17,3)
    sites[1,1] = 1.
    for (j,i) in ((2,4),(3,10))
        wl,wr = a.g.wˣ[i:i+1]
        sites[i:i+1,j] = [wr/sqrt(wl), wl/sqrt(wr)]/(wl+wr)
    end
    sites ./= sqrt.(sum(abs2,sites;dims=1))
    P = c.frame*c.frame'
    @test norm(c.frame' * c.frame - I) <= 1e-12
    @test norm(c.frame[:,1:4]*c.frame[:,1:4]' - base*base') <= 1e-10
    @test norm(P*sites-sites) <= 1e-10
    @test norm(P[:,1]-sites[:,1]) <= 1e-10
    @test norm((I-P)[:,end]) > .01
    full = kron(Matrix{Float64}(I,3,3), P)
    residual = a.geo.modes-full*a.geo.modes
    @test c.projection_loss ≈ norm(residual)/norm(a.geo.modes) atol=1e-14
    @test c.maximum_mode_loss ≈ maximum(norm,eachcol(residual)) atol=1e-14
    rotated = merge(a,(;geo=merge(a.geo,(;local_frame=reverse(a.geo.local_frame;dims=2)))))
    @test chain(rotated;interface_count=0).frame == rotated.geo.local_frame
    @test chain(rotated).frame ≈ c.frame
end

@testset "Равномерная цепь и другая система единиц" begin
    a = fixture()
    layer = Layer(;d=13u"nm",material=:GaAs,x_Al=0.,Eᶜ=30u"meV",mᶻᵣ=.067,
                  m_parallelᵣ=.073,εᵣ=12.9,doped=true)
    changes = (;layers=[layer],interfaces=empty(a.p.interfaces))
    p = PhysicalParameters((get(changes,k,getproperty(a.p,k)) for k in fieldnames(PhysicalParameters))...)
    options = (;N_z=11,N_b=1,spatial_layer_cells=nothing)
    n = NumericalParameters(; (k=>get(options,k,getproperty(a.n,k)) for k in fieldnames(NumericalParameters))...)
    s = ScaleSystem(;E₀=.07u"eV",L₀=3u"nm")
    g = build_grids(p,n,s)
    profiles = build_profiles(p,n,s,g)
    geo,_ = LT.linked_reference_geometry(p,n,s,g,profiles;local_rank=n.N_z,projection_tolerance=1e-10)
    c = chain((;p,n,s,g,profiles,geo);periods=3,interface_count=0)
    t = QCLNEGF._C̄(s)/(.067*first(g.wˣ)^2)
    @test max(abs(c.left),abs(c.right)) <= 128eps(Float64)*t
    @test c.hop ≈ -t rtol=8eps(Float64)
    @test c.links ≈ fill(-t,n.N_z-1) rtol=8eps(Float64)
    @test c.diagonal[:,1] ≈ fill(2t+20/70,n.N_z) rtol=8eps(Float64)
    @test c.maximum_mode_loss < 1e-12
end

@testset "Подмена сетки, БДД, зондов или мод останавливает сборку" begin
    a = fixture()
    for periods in (-1,0,2), n in (0,3)
        @test_throws ArgumentError chain(a;periods,interface_count=n)
    end
    for i in (-1,1,2,4,8)
        @test_throws ArgumentError chain(a;interface_count=i)
    end
    for p in (device(voltage=1u"mV"),device(interfaces=[0.,3.71,8.9]),
              device(interfaces=[0.,3.7,3.7]),device(height=0u"nm"))
        @test_throws ArgumentError chain(merge(a,(;p)))
    end
    @test_throws ArgumentError chain(merge(a,(;p=device(interfaces=[3.7,8.9])));interface_count=2)
    for key in (:wˣ,:x,:wᵏ,:κ)
        g = deepcopy(a.g)
        getproperty(g,key)[2] *= 1.001
        @test_throws ArgumentError chain(merge(a,(;g)))
    end
    # Граница слоя на месте, но первые две ячейки подменены.
    g = deepcopy(a.g)
    g.wˣ[1:2] .+= [.001,-.001]
    g.x[1:2] .+= .0005
    @test_throws ArgumentError chain(merge(a,(;g)))
    for key in (:mᶻᵣ,:m_parallelᵣ,:Eᶜ,:Nᴰ)
        profiles = deepcopy(a.profiles)
        getproperty(profiles,key)[1] += .01
        @test_throws ArgumentError chain(merge(a,(;profiles)))
    end
    for change in ((;voltage=1.),(;hops=-a.geo.hops),(;modes=reverse(a.geo.modes;dims=1)),
                   (;local_frame=im*a.geo.local_frame),(;hamiltonian=-a.geo.hamiltonian),
                   (;local_frame=Matrix{ComplexF64}(I,17,7)),(;offsets=reverse(a.geo.offsets)))
        @test_throws ArgumentError chain(merge(a,(;geo=merge(a.geo,change))))
    end
    geo = merge(a.geo,(;hops=a.geo.hops[2:end,:]))
    @test_throws DimensionMismatch chain(merge(a,(;geo)))
end

@testset "Одна физическая цепь на исходных узлах и внутри колец" begin
    a = fixture()
    c = chain(a)
    g = a.g
    t = c.radial.faces
    @test c.radial.base==c.diagonal[:,1]
    @test c.radial.slope≈QCLNEGF._C̄(a.s) ./ a.profiles.m_parallelᵣ
    for orders in ([1,1,1,1],[2,2],[1,2,1])
        edges = range(0.,1.;length=length(orders)+1)
        grid = LT.linked_gauss_radial(g,edges,orders)
        geo,_ = LT.linked_reference_geometry(a.p,a.n,a.s,grid,a.profiles;
            local_rank=7,projection_tolerance=.9)
        sampled = chain((;a...,g=grid,geo))
        @test sampled.radial.base==c.radial.base && sampled.radial.slope==c.radial.slope
        @test first(grid.κ)>0
        q = LT._field_annular_rule(sampled,grid.κ,grid.wᵏ,2)
        @test q.err<128eps()*maximum(abs,sampled.diagonal)
        for k in eachindex(grid.κ)
            @test assemble(sampled,k)≈complete((;a...,g=grid),5,k) rtol=128eps()
        end
        back = LT.linked_bdd_resample(sampled,grid.κ,grid.wᵏ;nodes=g.κ,faces=t)
        @test back.diagonal≈c.diagonal rtol=128eps()
    end
    nodes = sqrt.((t[1:end-1]+t[2:end])/2)
    mid = LT.linked_bdd_resample(c,g.κ,g.wᵏ;nodes,faces=t)
    wk = mid.radial.weights
    old = LT._field_annular_rule(c,g.κ,g.wᵏ,3)
    new = LT._field_annular_rule(mid,nodes,wk,3)
    @test old.nodes==new.nodes && old.blocks==new.blocks
    @test mid.diagonal[:,1]!=mid.radial.base
    for f in (x->x.diagonal, x->x.radial.slope, x->x.radial.weights, x->x.radial.faces)
        bad = deepcopy(mid)
        f(bad)[2] += 1.e-5
        @test_throws ArgumentError LT._field_annular_rule(bad,nodes,wk,2)
    end
    @test_throws ArgumentError LT._field_annular_rule((;mid.diagonal),nodes,wk,0)
    @test_throws ArgumentError LT.linked_bdd_resample(c,g.κ,g.wᵏ;nodes,faces=2t)
    @test_throws ArgumentError LT._bdd_check_geometry(c,(;g.κ,g.wᵏ,g.x,wˣ=reverse(g.wˣ)))
end
end
