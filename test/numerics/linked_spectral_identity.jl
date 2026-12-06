using LinearAlgebra
using Test
using QCLNEGF.LinkedTransport: TailGeometry, linked_spectral_identity

@testset "Spectral width includes the regulator in mode metric" begin
    coordinate_scales = [0.8, 1.4, 2.0]
    modes = Matrix(Diagonal(complex.(coordinate_scales)))
    geometry = TailGeometry(modes, ones(1, 1), 1, [-1, 0, 1], 0.1, 1)
    centers = [-0.5, 0.4, 0.8]
    halfwidths = [0.01, 0.03, 0.09]
    metric_diagonal = coordinate_scales .^ 2
    h = Diagonal(centers .* metric_diagonal)
    triplets = zeros(ComplexF64, 1, 1, 3, 3)
    triplets[1, 1, 1, :] .= -im .* halfwidths
    energy, eta = 0.41, 0.02

    sample = linked_spectral_identity(geometry, energy, h, triplets; eta)
    denominator = ((energy .- centers) .^ 2 .+ (halfwidths .+ eta) .^ 2) .* metric_diagonal
    exact = Diagonal(2 .* (halfwidths .+ eta) ./ denominator)
    @test sample.jump ≈ exact rtol=1e-13
    @test sample.full ≈ exact rtol=1e-13
    @test sample.omitted ≈ Diagonal(2 .* halfwidths ./ denominator) rtol=1e-13
    @test norm(sample.omitted - exact) / norm(exact) > 0.1
    @test_throws ArgumentError linked_spectral_identity(geometry, energy, h, triplets; eta=-eta)
end
