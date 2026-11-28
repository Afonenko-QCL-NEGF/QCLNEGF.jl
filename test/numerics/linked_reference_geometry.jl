module LinkedReferenceGeometryTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Full-window linked input preserves operators and charge" begin
    p,s = reference_parameters(),ScaleSystem()
    cells = [3,4,3,4,3,4]
    defaults = tutorial_numerics()
    overrides = (;N_z=sum(cells),N_b=2,P_basis=1,N_E=81,N_k=3,
        E_min=-0.7u"eV",E_max=1.1u"eV",spatial_layer_cells=cells,N_φ=8,N_qz=33)
    n = NumericalParameters(; (name=>get(overrides,name,getproperty(defaults,name))
        for name in fieldnames(NumericalParameters))...)
    g = build_grids(p,n,s)
    profiles = build_profiles(p,n,s,g)
    geometry, certificate = LT.linked_reference_geometry(p,n,s,g,profiles;
        local_rank=n.N_z,projection_tolerance=1e-12)
    w = geometry.modes
    @test certificate.loss < 1e-12
    @test certificate.orthogonality < 1e-12
    @test geometry.offsets == [-1,0,1]
    @test geometry.reach == 2

    # Assemble the bent coordinate Hamiltonian before projection.
    period = sum(g.wˣ)
    x = [d*period+z for d in -1:1 for z in g.x]
    field = QCLNEGF.scaled_value(p.F_bias,s,:field)
    origin = QCLNEGF.scaled_value(p.z₀,s,:length)
    bdd = QCLNEGF.build_bdd_hamiltonian(repeat(profiles.Eᶜ,3),repeat(profiles.mᶻᵣ,3),
        repeat(g.wˣ,3),QCLNEGF._C̄(s))
    open_bdd = QCLNEGF.QCLReferenceOperators._open_bdd_operator(
        repeat(profiles.Eᶜ,3),repeat(profiles.mᶻᵣ,3),repeat(g.wˣ,3),QCLNEGF._C̄(s))
    @test open_bdd isa SymTridiagonal
    @test Matrix(open_bdd) == bdd
    for k in eachindex(g.κ)
        coordinate = bdd + Diagonal(QCLNEGF._C̄(s)*g.κ[k]^2 .* repeat(1 ./ profiles.m_parallelᵣ,3)
            .- field.*(x.-origin))
        @test geometry.hamiltonian[:,:,k] ≈ w' * coordinate * w atol=1e-11
    end
    expected_seam = -2QCLNEGF._C̄(s) /
        ((profiles.mᶻᵣ[end]*g.wˣ[end]+profiles.mᶻᵣ[1]*g.wˣ[1])*sqrt(g.wˣ[end]*g.wˣ[1]))
    @test geometry.hops[[1,end],:] ≈ fill(expected_seam,2,n.N_k) rtol=1e-13
    @test_throws ArgumentError LT.linked_reference_geometry(p,n,s,g,profiles;
        local_rank=n.N_b,projection_tolerance=1e-14)

    lo = LT.linked_energy_transfers(g.ε,QCLNEGF.scaled_value(p.ħωᴸᴼ,s,:energy))
    active = LT.linked_reference_kernels(p,s,g,profiles,geometry.local_frame,
        ScatteringOptions(LO=true,impurity=true,acoustic=true,IFR=true,alloy=false))
    @test all(>(0),active.kernel.acoustic)
    @test all(iszero,active.kernel.alloy)
    @test active.kernel.lo_covariance[:,:,1,1] ≈ active.kernel.lo_covariance[:,:,1,1]'
    @test active.kernel.impurity_covariance[:,:,1,1] ≈
        fill(active.kernel.impurity_covariance[1,1,1,1],size(geometry.local_frame,1),size(geometry.local_frame,1))
    @test active.kernel.lo_plus == lo.plus && active.kernel.lo_minus == lo.minus
    choices = merge(overrides,(;N_qz=129))
    longer = NumericalParameters(; (name=>get(choices,name,getproperty(defaults,name))
        for name in fieldnames(NumericalParameters))...)
    g_long = build_grids(p,longer,s)
    nudged = LT.linked_reference_kernels(p,s,g_long,profiles,geometry.local_frame,
        ScatteringOptions(LO=true,acoustic=false,impurity=false,IFR=false,alloy=false);
        longitudinal_tolerance=0.8)
    @test first(nudged.longitudinal.axis) == first(g.qᶻ)
    @test last(nudged.longitudinal.axis) == last(g.qᶻ)
    @test nudged.longitudinal.axis == -reverse(nudged.longitudinal.axis)
    @test all(>(0),nudged.longitudinal.weights)
    @test sum(nudged.longitudinal.weights) ≈ sum(g.wᑫᶻ)
    @test_throws ErrorException LT.linked_reference_kernels(p,s,g,profiles,geometry.local_frame,
        ScatteringOptions(LO=true,acoustic=false,impurity=false,IFR=false,alloy=false);
        longitudinal_tolerance=1e-12)
    radius = size(geometry.local_frame,2)
    cov = zeros(n.N_z,n.N_z,n.N_k,n.N_k)
    kernel = LT.LocalCollisionKernels(geometry.local_frame,g.wᵏ,fill(0.02,n.N_z),zeros(n.N_z),
        zeros(0,n.N_z),zeros(n.N_k,n.N_k),complex.(cov),cov,lo.plus,lo.minus,0.1)
    anchor = zeros(ComplexF64,radius,radius,n.N_k,length(LT.COLLISION_CHANNELS))
    problem = LT.linked_reference_problem(geometry,p,s,g,kernel,anchor)
    cold = LT.linked_fermi_seed(problem;broadening=0.02,thermal_energy=0.05)
    @test cold.sheet_density_cm2 ≈ problem.target_dimless*problem.density_scale rtol=1e-12
    @test cold.hole_density_cm2 > 0
    @test all(isfinite,cold.seed)
    @test any(!iszero,selectdim(cold.seed,5,2))
    @test all(iszero,selectdim(cold.seed,5,1))
end
end
