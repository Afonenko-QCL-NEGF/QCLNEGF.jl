module TestPeriodicSurface
include("../support/common.jl")

function centre(E, H, R, L, G, surfaces)
    plus, minus = surfaces.plus, surfaces.minus
    g = inv(E*I - H - R - plus.retarded - minus.retarded)
    return (g, g * (L + plus.lesser + minus.lesser) * g',
               g * (G + plus.greater + minus.greater) * g')
end

@testset "Periodic surfaces, analytic bulk chain" begin
    # In-band scalar solves, away from branch points. O(10³ eps) includes
    # generalized Schur and the two boundary products. Test the narrow limit
    # explicitly: naive summation of |P|² loses O(eps/η) relative accuracy.
    for t in (0.7, 0.63im), η in (0.2, 1e-4, 1e-10), E in (-2., 0., 0.3, 1.8)
        f = 0.37
        H, T = zeros(1, 1), fill(t, 1, 1)
        R, L = fill(-im*η, 1, 1), fill(2im*η*f, 1, 1)
        S = periodic_surface_embedding(E, H, T; sigma_retarded = R, sigma_lesser = L)
        G = R - R' + L
        gr, gl, gg = centre(E, H, R, L, G, S)
        z = E + im*η
        exact = inv(sqrt(z - 2abs(t))*sqrt(z + 2abs(t)))
        @test only(gr) ≈ exact rtol=3e-13
        @test only(gl) ≈ -2im*f*imag(exact) rtol=3e-13
        @test only(gg) ≈ 2im*(1-f)*imag(exact) rtol=3e-13
    end
    Z, T = zeros(1, 1), ones(1, 1)
    for E in (0., 2.)
        @test_throws ArgumentError periodic_surface_embedding(
            E, Z, T; sigma_retarded = Z, sigma_lesser = Z,
        )
    end
    evanescent = periodic_surface_embedding(
        2.01, Z, T; sigma_retarded = Z, sigma_lesser = Z,
    )
    @test only(evanescent.plus.retarded) ≈ (2.01 - sqrt(2.01^2 - 4))/2 rtol=3e-13
    @test iszero(evanescent.plus.lesser) && iszero(evanescent.minus.greater)
    @test_throws ArgumentError periodic_surface_embedding(
        0., Z, T; sigma_retarded = im*T, sigma_lesser = Z,
    )
    @test_throws DimensionMismatch periodic_surface_embedding(
        0., Z, ones(2, 2); sigma_retarded = Z, sigma_lesser = Z,
    )
end

@testset "Non-thermal matrix injections and singular couplings" begin
    E = 0.1
    H = ComplexF64[0.3 0.12im; -0.12im -0.13]
    R = ComplexF64[-0.13im 0.015; 0.015 -0.11im]
    L = im*ComplexF64[0.06 0.015im; -0.015im 0.125]
    G = R - R' + L
    for T in (ComplexF64[-0.28 0.08im; 0.14 -0.19], ComplexF64[0 0; -0.29im 0])
        S = periodic_surface_embedding(
            E, H, T; sigma_retarded = R, sigma_lesser = L, sigma_greater = G,
        )
        actual = centre(E, H, R, L, G, S)
        # Compare with the Brillouin-zone average. Check quadrature separately
        # before comparing it with the semi-infinite cavity equations.
        function bloch(count)
            blocks = [zeros(ComplexF64, 2, 2) for _ = 1:3]
            for j = 0:count-1
                phase = cispi(2j/count)
                g = inv(E*I - H - R - T*phase - T'*conj(phase))
                blocks[1] .+= g/count
                blocks[2] .+= g * L * g'/count
                blocks[3] .+= g * G * g'/count
            end
            return blocks
        end
        a, b = bloch(256), bloch(512)
        for i = 1:3
            @test a[i] ≈ b[i] rtol=2e-13
            @test actual[i] ≈ b[i] rtol=2e-12
        end
        # An independently perturbed greater source must not be overwritten
        # by a Fermi factor or reconstructed from the lesser component.
        altered = periodic_surface_embedding(
            E, H, T; sigma_retarded = R, sigma_lesser = L, sigma_greater = 2G,
        )
        for (old, new) in ((S.plus, altered.plus), (S.minus, altered.minus))
            @test new.greater ≈ 2old.greater rtol=2e-13
            @test new.lesser ≈ old.lesser rtol=2e-13
            @test old.greater - old.lesser ≈ old.retarded - old.retarded' rtol=2e-12
        end
    end
end

@testset "Production surfaces, actual solver dispatch and field gate" begin
    algorithms = AlgorithmOptions(embedding = :periodic_surface)
    @test algorithm_impact(algorithms) == :physical_model
    @test_throws ArgumentError algorithm_impact(AlgorithmOptions(
        embedding = :periodic_surface, solver_backend = :educational,
    ))
    options = ProductionOptions(; algorithms, worker_count = 2)
    physical = reference_parameters(V_period = 0u"mV")
    numerical, scales = tutorial_numerics(), ScaleSystem()
    grid = build_grids(physical, numerical, scales)
    edges = [0.; cumsum(ustrip.(u"m", getproperty.(physical.layers, :d)) ./ scales.L₀_m)]
    interfaces = ustrip.(u"m", physical.interfaces) ./ scales.L₀_m
    tol = 16eps(Float64)*last(edges)
    @test interfaces ≈ edges[1:4] atol=tol
    faces = [grid.x .- grid.wˣ/2; last(grid.x)+last(grid.wˣ)/2]
    all(diff(faces) .> 0) && all(abs.(faces[2:end] - (grid.x + grid.wˣ/2)) .<= tol) &&
        all(z -> count(abs.(faces .- z) .<= tol) == 1, [edges; interfaces]) ||
        error("layer/grid face check failed")
    scattering = ScatteringOptions(
        LO = false, acoustic = true, impurity = false, IFR = false, alloy = false,
    )
    problem = build_problem(; physical, numerical, scales, scattering)
    @test_throws ArgumentError build_production_cache(
        retarget_problem(problem; V_period = 1u"mV"); options,
    )
    @test isnothing(model_capabilities(problem, algorithms)["embedding_neighbours_per_side"])
    @test estimate_production_memory(problem; options).breakdown[:cavity_workspace] > 0
    U = zeros(numerical.N_z)
    result = solve_scba_production(
        problem, U; options = SolverOptions(max_scba = 1), production_options = options,
    )
    @test result.restart_contract["algorithms"]["embedding"] == "periodic_surface"
    H = project_hamiltonians(problem, U)
    family = result.scattering[:acoustic]
    e, m = 17, 1
    expected = periodic_surface_embedding(
        grid.ε[e], H[m, :, :], problem.basis.T₊;
        sigma_retarded = family.Σᴿ[e, m, :, :],
        sigma_lesser = family.Σˡ[e, m, :, :],
        sigma_greater = family.Σᵍ[e, m, :, :],
    )
    for (saved, computed) in ((result.embedding_plus, expected.plus),
                              (result.embedding_minus, expected.minus))
        @test saved.Σᴿ[e, m, :, :] ≈ computed.retarded rtol=2e-12
        @test saved.Σˡ[e, m, :, :] ≈ computed.lesser rtol=2e-12
        @test saved.Σᵍ[e, m, :, :] ≈ computed.greater rtol=2e-12
    end
end
end
