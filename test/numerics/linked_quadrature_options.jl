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
    for project in (linked.project_linked, linked.project_linked_uniform, linked.project_linked_economical)
        run(axis) = project(ring, tail, hamiltonian, hops, 1.0;
            storage=axis, order=18, sampler, grading=false)
        ordinary, copied = run(energy), run(copy(energy))
        @test ordinary.rule == copied.rule
        @test ordinary.result.moments == copied.result.moments
        refined = run(storage)
        for (component, sign) in ((1, 1), (2, 1), (3, -1))
            actual = sign .* imag.(refined.result.moments[1, 1, component, :])
            @test maximum(abs, actual .- expected) < 1e-12
        end
        for invalid in ([-5.0; storage], [storage; 5.0], sort([storage; 0.0]),
                [first(storage); NaN; storage[2:end]])
            calls[] = 0
            @test_throws ArgumentError run(invalid)
            @test calls[] == 0
        end
    end
end
