module NonuniformPhysicalMeshes
include("../support/common.jl")

function numerical(; kwargs...)
    preset = tutorial_numerics()
    choices = (;kwargs...)
    return NumericalParameters(; (k=>get(choices,k,getproperty(preset,k))
        for k in fieldnames(NumericalParameters))...)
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
