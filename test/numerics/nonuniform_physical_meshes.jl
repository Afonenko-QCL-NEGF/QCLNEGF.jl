module NonuniformPhysicalMeshes
include("../support/common.jl")

function numerical(; kwargs...)
    preset = tutorial_numerics()
    choices = (;kwargs...)
    return NumericalParameters(; (k=>get(choices,k,getproperty(preset,k))
        for k in fieldnames(NumericalParameters))...)
end

function mesh_device(widths, interfaces)
    p = reference_parameters()
    layers = [Layer(d=width*u"nm", material=:well, x_Al=0., Eᶜ=0u"eV",
        mᶻᵣ=0.07, m_parallelᵣ=0.07, εᵣ=12.9, doped=true) for width in widths]
    overrides = (;layers, interfaces=interfaces .* u"nm")
    return PhysicalParameters((get(overrides, k, getproperty(p, k)) for k in fieldnames(PhysicalParameters))...)
end

@testset "Default spatial mesh includes every layer and declared interface" begin
    s = ScaleSystem()
    n = numerical(N_z=10)
    # All three layers share one material. The first is thinner than a nominal cell.
    p = mesh_device([0.2, 2.1, 3.7], [6., 1.4, 0., 0.2, 1.4])
    g = build_grids(p, n, s)
    nm = QCLNEGF.scaled_value(1u"nm", s, :length)
    @test spatial_layer_counts(p, n, s) == [1, 3, 6]
    @test g.wˣ ./ nm ≈ [0.2, 1.2, 0.45, 0.45, fill(3.7/6, 6)...] rtol=2e-14
    @test build_profiles(p, n, s, g).layer_index == [1; fill(2, 3); fill(3, 6)]
    edges = [0., 0.2, 1.4, 2.3, 6.]
    actual = [(g.x .- g.wˣ./2); last(g.x)+last(g.wˣ)/2] ./ nm
    @test all(z -> count(x -> abs(x-z)<=16eps(Float64)*6, actual)==1, edges)
    @test maximum(abs.(g.x ./ nm .- ((cumsum(g.wˣ) .- g.wˣ./2) ./ nm))) < 1e-14
    explicit = numerical(N_z=10, spatial_layer_cells=[3, 2, 5])
    @test spatial_layer_counts(p, explicit, s) == [3, 2, 5]
    f = [0.; cumsum(build_grids(p, explicit, s).wˣ)] ./ nm
    @test f[[1,4,5,6,11]] ≈ [0., 0.2, 1.4, 2.3, 6.] atol=1e-14
    @test_throws ArgumentError build_grids(p, numerical(N_z=3), s)
    @test_throws ArgumentError build_grids(p, numerical(N_z=10, spatial_layer_cells=[3, 1, 6]), s)
    @test_throws ArgumentError build_grids(mesh_device(fill(1., 4), Float64[]), numerical(N_z=3), s)
    @test_throws ArgumentError build_grids(mesh_device([1., 2., 3.], [-0.01]), n, s)
    @test_throws ArgumentError build_grids(mesh_device([1., 2., 3.], [6.01]), n, s)
    @test_throws ArgumentError build_grids(mesh_device([nextfloat(1.)-1., 1.], Float64[]), n, s)
    # Bitwise legacy geometry if all mandatory positions occur at uniform faces.
    aligned = mesh_device([1., 2., 3.], [2.5, nextfloat(3.)])
    na = numerical(N_z=12)
    ga = build_grids(aligned, na, s)
    step = QCLNEGF.scaled_value(QCLNEGF.period_length(aligned), s, :length)/12
    @test ga.wˣ == fill(step, 12)
    @test ga.x == [(i-0.5)*step for i in 1:12]
    explicit_aligned = mesh_device([1., 2., 3.], [2.5, 3.])
    gq = build_grids(explicit_aligned, numerical(N_z=12,spatial_layer_cells=[3,4,5]), s)
    layer_faces = [0.; cumsum(QCLNEGF.scaled_value(layer.d,s,:length) for layer in explicit_aligned.layers)]
    legacy = [0.; reduce(vcat, [range(layer_faces[i],layer_faces[i+1];length=q+1)[2:end]
                              for (i,q) in enumerate([3,4,5])])]
    @test gq.wˣ == diff(legacy)
    @test gq.x == legacy[1:end-1] .+ diff(legacy)./2
end

@testset "Radial rings keep the disk measure at fixed cutoff" begin
    p, s = reference_parameters(), ScaleSystem()
    n = numerical(N_k=5,radial_fractions=[0.,0.03,0.11,0.55,1.])
    grids = build_grids(p,n,s)
    K = last(grids.κ)
    edges = K.*[0.,0.015,0.07,0.33,0.775,1.]
    @test grids.κ == K.*n.radial_fractions
    @test all(>(0),grids.wᵏ)
    @test grids.wᵏ ≈ diff(edges.^2)/(4π) rtol=1e-14
    @test sum(grids.wᵏ) ≈ K^2/(4π) rtol=1e-14
    @test minimum(diff(grids.κ)) < K/(n.N_k-1)
    @test_throws ArgumentError numerical(N_k=4,radial_fractions=[0.,0.1,0.1,1.])
end

@testset "Interface-fitted BDD and electrostatic face flux" begin
    p, s = reference_parameters(), ScaleSystem()
    layer_cells = [isodd(i) ? 3 : 5 for i in eachindex(p.layers)]
    n = numerical(N_z=sum(layer_cells),N_b=2,spatial_layer_cells=layer_cells)
    grids = build_grids(p,n,s)
    profiles = build_profiles(p,n,s,grids)
    faces = [0.;cumsum(grids.wˣ)]
    target = cumsum(QCLNEGF.scaled_value(layer.d,s,:length) for layer in p.layers)
    @test faces[cumsum(layer_cells).+1] ≈ target atol=2e-14
    @test length(unique(round.(grids.wˣ;digits=12))) > 1
    @test dot(grids.wˣ,profiles.Nᴰ) ≈
        QCLNEGF.scaled_value(QCLNEGF.ionized_sheet_density(p),s,:sheet_density)

    H = QCLNEGF.build_bdd_hamiltonian(profiles,grids,s;boundary=:periodic)
    C = QCLNEGF._C̄(s)
    u = [complex(sin(x),cos(2x)) for x in grids.x]
    Φu = sqrt.(grids.wˣ).*u
    kinetic = H-Diagonal(profiles.Eᶜ)
    direct = 0.0
    for left in eachindex(u)
        right = mod1(left+1,length(u))
        resistance = (profiles.mᶻᵣ[left]*grids.wˣ[left]+profiles.mᶻᵣ[right]*grids.wˣ[right])/2
        direct += C*abs2(u[right]-u[left])/resistance
    end
    @test real(dot(Φu,kinetic*Φu)) ≈ direct rtol=1e-13 atol=1e-13
    @test norm(kinetic*sqrt.(grids.wˣ),Inf) <= 1e-12
    @test -H[end,1] ≈ QCLNEGF._boundary_hopping(profiles,grids,s)

    b = QCLNEGF.build_basis(p,n,s,grids,profiles;localization=:none)
    @test b.χ'*Diagonal(grids.wˣ)*b.χ ≈ I atol=1e-13
    reference = QCLNEGF.build_multiperiod_reference_basis(p,n,s,grids,profiles;
        localization=:bloch_wannier)
    Hwin = reference.real_space_hamiltonian
    @test Hwin[n.N_z,n.N_z+1] ≈ H[end,1]
    @test Hwin[2n.N_z,2n.N_z+1] ≈ H[end,1]
    @test reference.envelopes'*Diagonal(reference.weights)*reference.envelopes ≈ I atol=1e-12

    poisson = QCLNEGF.build_poisson_matrix(profiles,grids)
    @test Diagonal(grids.wˣ)*poisson ≈ poisson'*Diagonal(grids.wˣ) atol=1e-12
    potential = sin.(2π.*grids.x/last(faces))
    potential .-= dot(grids.wˣ,potential)/last(faces)
    density = profiles.Nᴰ + (poisson*potential)./s.λ_P
    recovered,_,residual,_ = QCLNEGF.solve_periodic_poisson(profiles,grids,s,density)
    @test recovered ≈ potential atol=1e-11
    @test residual < 1e-11
end
end
