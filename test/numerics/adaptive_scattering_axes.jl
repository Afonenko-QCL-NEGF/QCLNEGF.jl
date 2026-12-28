module AdaptiveScatteringAxes
include("../support/common.jl")

function discretization(; kwargs...)
    preset = tutorial_numerics()
    choices = merge((;N_z=36,N_b=1,N_k=3), (;kwargs...))
    return NumericalParameters(; (k=>get(choices,k,getproperty(preset,k))
        for k in fieldnames(NumericalParameters))...)
end

function build(n, scattering; backend=:direct, kernels=ProductionKernelOptions(), educational=false,
        physical=reference_parameters())
    return build_configured_scattering_problem(;
        physical, numerical=n, scales=ScaleSystem(), scattering,
        algorithms=AlgorithmOptions(kernel_build=backend,localization=:none,
            solver_backend=educational ? :educational : :production),
        kernel_options=kernels,validate_static=false)
end

effective(problem,channel) = problem.kernels.K[channel] .* problem.kernels.qᴷ[channel]

@testset "Fixed radial pair and independent continuum angle controls" begin
    k, kp = 1.0, 1.00003
    c = 4e-4
    a, b = k^2+kp^2+c, 2k*kp
    result = QCLNEGF.adaptive_angular_average(q->[1/(q^2+c)],k,kp;
        relative_tolerance=1e-7)
    @test result.accepted
    @test only(result.value) ≈ inv(sqrt((a-b)*(a+b))) rtol=2e-7
    @test result.evaluations > 16
    origin = QCLNEGF.adaptive_angular_average(q->[1/(q^2+c)],0.,kp)
    @test origin.accepted
    @test only(origin.value) ≈ inv(kp^2+c) rtol=1e-13

    scattering = ScatteringOptions(LO=true,IFR=true,acoustic=false,impurity=false,alloy=false)
    compact = build(discretization(N_φ=8),scattering;backend=:adaptive_all_angles)
    dense = build(discretization(N_φ=2048),scattering;educational=true)
    fixed = build(discretization(N_φ=8),scattering)
    @test compact.problem.grids.κ == dense.problem.grids.κ == fixed.problem.grids.κ
    for channel in (:LO,:IFR)
        diagnostic = compact.kernel_diagnostics.mechanisms[channel]
        @test diagnostic.angular_quadrature_checked
        @test diagnostic.angular_quadrature_relative_error <= 1e-5
        record = compact.problem.kernels.assembly_checks["channels"][String(channel)]
        @test record["angular_validation_pairs_checked"] == compact.problem.numerical.N_k^2
        @test record["angular_quadrature_relative_error"] == diagnostic.angular_quadrature_relative_error
        @test record["angular_quadrature_tolerance"] == 1e-5
        @test isnothing(record["sampled_angular_relative_residual"])
        reference = effective(dense.problem,channel)
        candidate = effective(compact.problem,channel)
        @test norm(candidate-reference) <= 3e-5*norm(reference)
        @test !fixed.kernel_diagnostics.mechanisms[channel].angular_quadrature_checked
    end
end

@testset "Local qz refinement keeps the physical cutoff and reaches LO" begin
    scattering = ScatteringOptions(LO=true,IFR=false,acoustic=false,impurity=false,alloy=false)
    n = discretization(N_qz=129)
    opts = ProductionKernelOptions(longitudinal_relative_tolerance=0.04)
    physical = reference_parameters(qᴸᴼ_s=0.012u"nm^-1")
    adaptive = build(n,scattering;kernels=opts,physical)
    baseline = build(n,scattering;physical)
    dense = build(discretization(N_qz=8193),scattering;educational=true,physical)
    axes, old = adaptive.problem.grids, baseline.problem.grids
    @test axes.qᶻ != old.qᶻ
    @test axes.qᶻ == -reverse(axes.qᶻ)
    @test extrema(axes.qᶻ) == extrema(old.qᶻ)
    @test minimum(diff(axes.qᶻ)) < minimum(diff(old.qᶻ))
    @test minimum(axes.wᑫᶻ) > 0
    @test sum(axes.wᑫᶻ) ≈ sum(old.wᑫᶻ)
    @test axes.κ == old.κ
    @test adaptive.kernel_diagnostics.longitudinal.seed_panels < (n.N_qz-1)÷2
    evidence = adaptive.problem.kernels.assembly_checks["longitudinal"]
    @test evidence["axis_scaled"] == axes.qᶻ
    @test evidence["weights_scaled"] == axes.wᑫᶻ
    @test evidence["tolerance"] == opts.longitudinal_relative_tolerance
    @test length(evidence["qbar_probes"]) == length(evidence["relative_indicators"]) == 3
    reference = effective(dense.problem,:LO)
    candidate = effective(adaptive.problem,:LO)
    base = effective(baseline.problem,:LO)
    @test norm(candidate-reference) <= 0.04norm(reference)
    @test norm(candidate-reference) < norm(base-reference)
    @test_throws ErrorException build(discretization(N_qz=5),scattering;
        kernels=ProductionKernelOptions(longitudinal_relative_tolerance=1e-8),physical)
end
end
