module LinkedBDDBasisTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_la_reference.jl")

function numerical(;cells=[3,6,4],nz=sum(cells),modes=2,window=3)
    return NumericalParameters(;N_z=nz,N_b=modes,P_basis=window÷2,N_k=2,N_E=41,N_φ=8,N_qz=13,
        spatial_layer_cells=cells,E_min=-0.3u"eV",E_max=0.5u"eV",M_E=0.04u"eV",
        k_max=0.2u"nm^-1",qz_max=4u"nm^-1",η_seed=0.5u"meV")
end

function device(;interfaces=[0.,3.75,9.])
    layers = [Layer(d=d*u"nm",material=:AlGaAs,x_Al=x,Eᶜ=edge*u"meV",mᶻᵣ=m,
        m_parallelᵣ=m,εᵣ=12.9,doped=iszero(x)) for (d,x,edge,m) in
        ((3.75,.25,210.,.085),(5.25,0.,0.,.067),(4.,.1,80.,.075))]
    defaults = reference_parameters(;V_period=0u"mV",Δᴵᶠᴿ=.15u"nm")
    changes = (;layers,interfaces=interfaces .* u"nm",z₀=1.5u"nm")
    return PhysicalParameters((get(changes,k,getproperty(defaults,k)) for k in fieldnames(PhysicalParameters))...)
end

@testset "Вложенные грани, донорный лист и повторная сборка" begin
    p,s,coarse = device(),ScaleSystem(;L₀=3u"nm"),numerical()
    base = build_grids(p,coarse,s)
    tol = 16eps(Float64)*13
    donor_center = 6.375u"nm" # общая грань ячеек 6 и 7
    refine(;kw...) = LT.linked_bdd_refinement(p,coarse,s; max_cells=80,
        interface_levels=1,donor_levels=1,donor_center,kw...)
    r = refine()
    (;n,g,refinement,faces_nm,parent) = r
    @test n.spatial_layer_cells == [5,10,6]
    @test parent == [1,1,2,3,3,4,4,5,6,6,7,7,8,9,9,10,10,11,12,13,13]
    @test maximum(abs,faces_nm[[1,6,11,16,22]]-[0.,3.75,6.375,9.,13.]) <= tol
    @test maximum(abs,faces_nm-[g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2].*3) <= tol
    @test all(k->getproperty(g,k)==getproperty(base,k),(:κ,:wᵏ,:φ,:ε,:wᴱ,:qᶻ,:wᑫᶻ))
    @test all(i->abs(sum(g.wˣ[parent.==i])-base.wˣ[i]) <= tol/3,1:coarse.N_z)
    @test coarse.spatial_layer_cells == [3,6,4]
    for next in (refine(interface_levels=2),refine(donor_levels=3),refine(uniform_levels=1))
        @test all(z->count(y->abs(z-y)<=tol,next.faces_nm)==1,faces_nm)
    end
    @test refine(interface_levels=0,donor_levels=0).g.x == base.x
    @test refine(interface_levels=0,donor_levels=0,uniform_levels=2).n.N_z == 4coarse.N_z
    @test refine(donor_center=4.1u"nm").n.N_z == 19 # две цели в одной ячейке
    # Дополнительный интерфейс проходит внутри первого слоя.
    inner = LT.linked_bdd_refinement(device(interfaces=[0.,1.15,3.75,9.]),coarse,s;
        max_cells=40,interface_levels=2)
    @test minimum(abs,inner.faces_nm .- 1.15) <= tol

    profiles = LT.linked_sheet_profiles(p,n,s,g,donor_center)
    mass = g.wˣ .* profiles.Nᴰ
    @test sum(mass) ≈ dot(base.wˣ,build_profiles(p,coarse,s,base).Nᴰ) rtol=64eps(Float64)
    @test abs(3dot(mass,g.x)/sum(mass)-6.375) <= tol
    gl = LT.linked_gauss_radial(g,[0.,1.],[2])
    geo,_ = LT.linked_reference_geometry(p,n,s,gl,profiles;local_rank=7,projection_tolerance=.9)
    build(;grid=gl,recipe=refinement,prof=profiles) =
        LT.linked_bdd_chain(p,n,s,grid,prof,geo;periods=5,interface_count=3,refinement=recipe)
    c = build()
    @test size(c.frame) == (21,7)
    @test LT._field_centres(c,gl).x ≈ g.x ./ sum(g.wˣ)
    @test build(recipe=deepcopy(refinement)).diagonal == c.diagonal
    @test_throws ArgumentError build(recipe=nothing) # квот слоя недостаточно
    @test_throws ArgumentError build(recipe=merge(refinement,(;donor_levels=0)))
    @test_throws ArgumentError build(prof=LT.linked_sheet_profiles(p,n,s,g,6.45u"nm"))
    @testset "Слой сохраняет дозу по пересечению каждой ячейки" begin
        volume = refine(donor_profile=:layer)
        @test !haskey(refinement,:donor_profile)
        @test volume.refinement.donor_profile===:layer
        @test volume.faces_nm == faces_nm
        layer = build_profiles(p,n,s,g)
        fraction = max.(0.,min.(faces_nm[2:end],9.) .- max.(faces_nm[1:end-1],3.75)) ./ 5.25
        @test g.wˣ .* layer.Nᴰ ./ sum(mass) ≈ fraction rtol=64eps(Float64)
        @test count(>(0),layer.Nᴰ)==10
        @test build(recipe=volume.refinement,prof=layer).diagonal == c.diagonal
        @test_throws ArgumentError build(recipe=volume.refinement)
        @test_throws ArgumentError build(prof=layer)
        @test_throws ArgumentError refine(donor_profile=:layer,donor_center=6.38u"nm")
        @test_throws ArgumentError refine(donor_profile=:other)
    end
    altered = deepcopy(gl)
    altered.x[1:2] .+= .001
    altered.wˣ[1:2] .+= [.002,-.002]
    @test_throws ArgumentError build(grid=altered)
    for bad in ((;donor_center=nothing),(;donor_center=2u"nm"),(;interface_levels=-1),
            (;donor_levels=-1),(;uniform_levels=-1),(;max_cells=20),(;max_cells=12))
        @test_throws ArgumentError refine(;bad...)
    end

    # Две независимые реализации полной цепи при фиксированной Σ.
    σ = -.005im .* ones(7,7)
    U = .1sin.(g.x)
    z = .45+.07im
    a = LT.linked_bdd_basis_audit(c,geo;ring=2,energy=z,potential=U,
        self_energy=σ,max_bytes=2^23)
    S = zeros(ComplexF64,7,7,1,2)
    S[:,:,1,2] .= σ
    check = LT._matsubara_dyson(LT._matsubara_chain(c,U),real(z),[imag(z)],S)
    @test a.status == :ok
    @test diag(a.blocks.full_chain) ≈ check.diagonal[:,1,2] rtol=1e-11
    @test c.frame'*a.blocks.full_chain*c.frame ≈ check.G[:,:,1,2] rtol=1e-11
    @test a.total.profile ≈ a.length_effect.profile+a.discarded.profile+a.projection.profile atol=1e-14
end

function uniform_case(;modes=1,rank=2,window=3,periods=3)
    p,s = physical_at(0.),ScaleSystem()
    n = numerical(;cells=nothing,nz=3,modes,window)
    g = build_grids(p,n,s)
    profiles = build_profiles(p,n,s,g)
    geo,_ = LT.linked_reference_geometry(p,n,s,g,profiles;local_rank=rank,projection_tolerance=.99)
    c = LT.linked_bdd_chain(p,n,s,g,profiles,geo;periods)
    return c,geo
end

@testset "Разделение длины цепи, отброшенных состояний и локальной проекции" begin
    z = .7+.09im
    run(c,geo;kw...) = LT.linked_bdd_basis_audit(c,geo; ring=2,energy=z,
        potential=zeros(3),max_bytes=2^22,kw...)
    c,geo = uniform_case()
    a = run(c,geo)
    @test a.status == :ok && a.residual < 1e-12 && a.closure < 1e-14
    @test iszero(a.length_effect.relative)
    @test min(a.projection.relative,a.discarded.relative) > 1e-4
    # Контрольный оператор в СИ. Сумма по синусам открытой цепи
    # даёт вклады оставленных трёх и отброшенных шести уровней отдельно.
    H,t = hamiltonian(0.,2)
    spectrum(j) = H[1,1]+2t*cospi(j/10)
    psi(j) = sqrt(2/10) .* sinpi.((4:6).*j./10)
    block(js) = sum(psi(j)*psi(j)'/(z-spectrum(j)) for j in js)
    @test a.blocks.full_chain ≈ inv(z*I-H)[4:6,4:6] rtol=1e-12
    @test a.blocks.retained ≈ block(1:3) rtol=1e-12
    @test a.discarded.profile ≈ -imag.(diag(block(4:9)))./π atol=1e-13
    @test a.discarded.signed ≈ a.discarded.L1
    @test a.total.signed ≈ a.discarded.signed+a.projection.signed atol=1e-13

    # Меняем ровно один параметр за раз.
    full_rank = run(uniform_case(rank=3)...)
    @test full_rank.projection.relative < 1e-13
    @test full_rank.maximum_mode_loss < 1e-13
    @test full_rank.discarded.relative ≈ a.discarded.relative rtol=1e-13
    full_modes = run(uniform_case(rank=3,modes=3)...)
    @test full_modes.discarded.relative < 1e-12
    @test full_modes.total.relative < 1e-12
    longer = run(uniform_case(periods=5)...)
    wider = run(uniform_case(window=5)...)
    @test longer.length_effect.relative > 1e-4
    @test longer.blocks.full_window == a.blocks.full_window
    @test longer.blocks.full_chain == wider.blocks.full_window
    @test longer.length_effect.profile ≈ -wider.length_effect.profile
    @test longer.blocks.retained == a.blocks.retained
    budget = run(c,geo;max_bytes=Int(a.plan.required_bytes)-1)
    @test budget.status == :budget && !hasproperty(budget,:blocks)
    @test run(c,geo;max_bytes=Int(a.plan.required_bytes)).status == :ok
    for bad in ((;ring=0),(;energy=.3),(;energy=NaN+.1im),(;potential=fill(NaN,3)),
            (;self_energy=im.*ones(2,2)),(;max_bytes=-1))
        @test_throws ArgumentError run(c,geo;bad...)
    end
    @test_throws DimensionMismatch run(c,geo;potential=zeros(4))
    @test_throws DimensionMismatch run(c,geo;self_energy=zeros(3,3))
    @test_throws ArgumentError run(c,merge(geo,(;hamiltonian=-geo.hamiltonian)))
    # У того же гамильтониана другое окно, потери прежней рамы устарели.
    _,other = uniform_case(window=5)
    @test_throws ArgumentError run(c,other)
end
end
