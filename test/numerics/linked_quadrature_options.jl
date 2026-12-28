using LinearAlgebra
using Test
import QCLNEGF
using QCLNEGF.LinkedTransport: LinkedProblem, LocalCollisionKernels, linked_fresh_map, project_linked_economical

@testset "Linked distance projector uses its own defaults" begin
    energy = collect(-4.0:4.0)
    weights_e = [0.5; ones(7); 0.5]
    weights_k = [1.0]
    coordinate_frame = reshape(ComplexF64[1,0],2,1)
    modes = zeros(ComplexF64,6,3)
    for (period, row) in enumerate(1:2:5)
        modes[row,period] = 1
    end
    nk, ne = length(weights_k), length(energy)
    h = reshape(Matrix{ComplexF64}(Diagonal([0.2,0.3,0.4])),3,3,nk)
    lo_transfer = Matrix{Float64}(I,ne,ne)
    kernels = LocalCollisionKernels(coordinate_frame,weights_k,[0.05,0.0],zeros(2),
        zeros(1,2),zeros(nk,nk),zeros(ComplexF64,2,2,nk,nk),zeros(2,2,nk,nk),
        lo_transfer,lo_transfer,0.0)
    p = LinkedProblem(energy,weights_e,weights_k,modes,1,[-1,0,1],1.0,1,
        h,zeros(3,nk),zeros(ComplexF64,1,1,nk,5),kernels;
        spin_degeneracy=2,current_scale=1,density_scale=1,target_dimless=0.1)
    seed = zeros(1,2,ne,nk,5)
    seed[1,1,:,:,1] .= 0.1
    seed[1,2,:,:,1] .= 0.2

    projector = project_linked_economical
    implicit = linked_fresh_map(p,seed;projector,workers=1)
    explicit = linked_fresh_map(p,seed;projector,order=18,subdivisions=2,workers=1)
    @test implicit.source == explicit.source
    @test implicit.projected.occupation == explicit.projected.occupation
    @test implicit.summary["projected_fresh"]["sample_count_by_ring"] ==
        explicit.summary["projected_fresh"]["sample_count_by_ring"]
    started = Ref(false)
    @test_throws ArgumentError linked_fresh_map(p,seed;projector,order=12,
        observe=_->(started[]=true))
    @test !started[]
    uniform = QCLNEGF.LinkedTransport.project_linked_uniform
    fixed = linked_fresh_map(p,seed;projector=uniform,workers=1,order=3)
    plain = linked_fresh_map(p,seed;projector=uniform,workers=1,order=3,grading=false)
    graded = linked_fresh_map(p,seed;projector=uniform,workers=1,order=3,grading=true)
    @test fixed.source==plain.source
    @test fixed.projected.occupation==plain.projected.occupation
    @test graded.projected.occupation!=plain.projected.occupation
end

@testset "Linked projectors resolve the knots of the storage hats" begin
    linked = QCLNEGF.LinkedTransport
    energy = collect(-4.0:4.0)
    modes = zeros(ComplexF64, 6, 3)
    for (period, row) in enumerate(1:2:5)
        modes[row, period] = 1
    end
    coordinates = reshape(ComplexF64[1, 0], 2, 1)
    tail = linked.TailGeometry(modes, coordinates, 1, [-1, 0, 1], 0.13, 1)
    geometry = linked.CausalGeometry(energy, linked.tapered_support(energy),
        zeros(ComplexF64, 1, 1), tail.voltage, 1)
    blank = zeros(ComplexF64, length(energy), 1, 1, 1)
    ring = linked.CausalRing(geometry, linked.SelfEnergyFamily(blank, blank, blank))
    # Keep the poles outside the band to isolate the storage hats from pole grading.
    hamiltonian = Matrix(Diagonal([8.0, 9.0, 10.0]))
    hops = zeros(3)
    calls = Ref(0)
    function sampler(_, _, points, _, _, _, _)
        calls[] += 1
        field = reshape(im .* (1 .+ 0.075 .* points), :, 1, 1)
        return (; gr=field, gl=field, gg=-field, seams=zeros(3, 2, length(points)),
            seam_lesser=zeros(2, length(points)))
    end

    storage = sort!([energy; -2.63; -0.39; 0.37; 1.22])
    widths = [0.0; diff(storage); 0.0]
    # Each affine hat averages the field at the centroid of its support.
    expected = 1 .+ 0.075 .* (storage .+ diff(widths) ./ 3)
    signed_storage = [iszero(e) ? -0.0 : e for e in storage]
    near_zero = eps(Float64)
    scan = (;points=[-1.0, -near_zero, 0.0, near_zero, 1.0], poles=[(;energy=-0.0)])
    @test linked.resonance_panels(scan) == scan.points
    @test_throws ArgumentError linked.include_storage_knots(scan, energy, sort([storage; -0.0]))
    quadrature = linked.LinkedEnergyQuadrature(relative_tolerance=1e-8, kinetic_atol=1e-10,
        seam_atol=1e-10, max_depth=4)
    for (name, project, options) in (
            ("resonance", linked.project_linked, (;)),
            ("uniform", linked.project_linked_uniform, (;)),
            ("economical", linked.project_linked_economical, (;)),
            ("adaptive", linked.project_linked, (;quadrature)))
        @testset "$name" begin
            run(axis, h=hamiltonian) = project(ring, tail, h, hops, 1.0;
                storage=axis, order=18, sampler, grading=false, options...)
            ordinary, copied = run(energy), run(copy(energy))
            @test ordinary.rule == copied.rule
            @test ordinary.result.moments == copied.result.moments
            refined, signed = run(storage), run(signed_storage)
            if project === linked.project_linked_uniform
                fixed = project(ring,tail,hamiltonian,hops,1.;storage,order=18,sampler)
                graded = project(ring,tail,hamiltonian,hops,1.;storage,order=18,sampler,grading=true)
                @test fixed.rule==refined.rule
                @test isempty(graded.poles.poles)
                @test graded.rule.points!=fixed.rule.points
                @test first(graded.rule.points)<first(fixed.rule.points)
                @test all(>(0),graded.rule.weights) && sum(graded.rule.weights)≈8
                @test graded.result.moments≈fixed.result.moments atol=1e-12
            end
            @test signed.rule == refined.rule
            @test signed.result.moments == refined.result.moments
            @test all(>(0), refined.rule.weights)
            @test sum(refined.rule.weights) ≈ 8 atol=1e-12 rtol=0
            for (lo, hi) in zip(storage[1:end-1], storage[2:end])
                mass = sum(w for (x, w) in zip(refined.rule.points, refined.rule.weights) if lo < x < hi)
                @test mass ≈ hi-lo atol=1e-12 rtol=0
            end
            for (component, sign) in ((1, 1), (2, 1), (3, -1))
                actual = sign .* imag.(refined.result.moments[1, 1, component, :])
                @test maximum(abs, actual .- expected) < 1e-12
            end
            # The old rule preserves total measure while missing the slope changes of
            # the new storage hats. A global measure check cannot catch this error.
            unresolved = linked.integrate_linked(ring, tail, hamiltonian, hops, ordinary.rule, 1.0;
                project=true, storage, sampler)
            @test sum(unresolved.occupied) ≈ 8 atol=1e-12 rtol=0
            @test maximum(abs, imag.(unresolved.moments[1, 1, 2, :]) .- expected) > 1e-4
            for invalid in ([-5.0; storage], [storage; 5.0], sort([storage; 0.0]),
                    sort([storage; -0.0]), [first(storage); NaN; storage[2:end]])
                calls[] = 0
                @test_throws ArgumentError run(invalid)
                @test calls[] == 0
            end
            if project !== linked.project_linked_uniform
                # A dimension error in the inverse pencil proves when the pole scan
                # runs, independently of calls to the sampler after the scan.
                wrong_h = zeros(2, 2)
                @test_throws DimensionMismatch run(storage, wrong_h)
                @test_throws ArgumentError("energy cells must have finite positive widths") run(
                    sort([storage; -0.0]), wrong_h)
            end
        end
    end
end
