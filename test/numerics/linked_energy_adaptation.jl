using LinearAlgebra
using Test
import QCLNEGF.LinkedTransport as LT

@testset "Linked nonuniform LO transfer" begin
    axis = [0.,0.5,2.,3.]
    delta = 0.6
    op = LT.linked_energy_transfers(axis,delta)
    @test op.weights == [0.25,1.,1.25,0.5]
    @test minimum(op.plus) >= 0 && minimum(op.minus) >= 0
    @test Diagonal(op.weights)*op.plus ≈ op.minus'*Diagonal(op.weights) atol=1e-15
    @test dot(op.weights,op.loss_plus) ≈ delta atol=1e-15
    @test dot(op.weights,op.loss_minus) ≈ delta atol=1e-15
    @test LT.linked_energy_transfers(axis,0.).plus == I
    adjacent = [1.0, nextfloat(1.0), nextfloat(1.0, 2), 2.0]
    widths = diff(adjacent)
    trapezoids = [widths[1], widths[1]+widths[2], widths[2]+widths[3], widths[3]] ./ 2
    field = [2., 3., 5., 7.]
    for zero in (0.0, -0.0)
        identity = LT.linked_energy_transfers(adjacent,zero)
        @test identity.weights == trapezoids
        @test identity.plus == identity.minus == I
        @test identity.plus*field == identity.minus*field == field
        @test iszero(identity.loss_plus) && iszero(identity.loss_minus)
        @test iszero(identity.weighted_adjoint_residual)
    end
    # Unit input in the last source volume, [2.5,3]. After translation it
    # has support [1.9,2.4], entirely within output volume [1.25,2.5].
    @test op.plus[:,end] ≈ [0,0,0.5/1.25,0] atol=1e-15
    @test op.plus[end,:] == zeros(4)
end

@testset "Refined E is used by the next linked image" begin
    energy = [-2.,-1.,0.,1.,2.]
    radial = [1.]
    transfers = LT.linked_energy_transfers(energy,0.35)
    q = ComplexF64[1 0; 0 1; 0 0]
    modes = zeros(ComplexF64,9,6)
    for (period,row) in enumerate(1:3:7)
        modes[row:row+1,2period-1:2period] .= q[1:2,:]
    end
    h = reshape(Matrix{ComplexF64}(Diagonal([0.17,0.63,0.22,0.72,0.29,0.81])),6,6,1)
    cov = reshape(Matrix{Float64}(I,3,3),3,3,1,1)
    kernels = LT.LocalCollisionKernels(q,radial,[0.03,0.05,0.],zeros(3),
        zeros(1,3),zeros(1,1),complex.(cov).*0.1,cov.*0.02,transfers.plus,transfers.minus,0.1)
    p = LT.LinkedProblem(energy,transfers.weights,radial,modes,2,[-1,0,1],0.21,1,
        h,ones(4,1),zeros(ComplexF64,2,2,1,5),kernels;
        spin_degeneracy=2,current_scale=1,density_scale=1,target_dimless=0.05)
    @test p.shift_error==LT._checked_lo_adjoint(p.we,p.v.lo_plus,p.v.lo_minus)
    broken = LT._kernels_with_lo_transfers(p.v,p.v.lo_plus,p.v.lo_minus*1.001)
    @test_throws ArgumentError LT.LinkedProblem(energy,transfers.weights,radial,modes,2,[-1,0,1],
        0.21,1,h,ones(4,1),zeros(ComplexF64,2,2,1,5),broken;
        spin_degeneracy=2,current_scale=1,density_scale=1,target_dimless=0.05)
    seed = zeros(4,2,length(energy),1,5)
    seed[1:2,1,:,:,1] .= 0.005
    seed[1:2,2,:,:,1] .= 0.009
    # Independently computed pointwise LO reduces at zero displacement to
    # the nodal map. This uses nonzero Bose occupation and both components.
    zero_shift = LT.regrid_linked_energy(p,p.en,0.)
    @test isnothing(zero_shift.v.la)
    @test zero_shift.v.interface_probes === p.v.interface_probes
    direct_count = LT.LinkedDysonCounter()
    reference = LT.linked_fresh_map(zero_shift,seed;projector=nothing,
        workers=1,direct_lo_displacement=0.,counter=direct_count)
    nodal_count = LT.LinkedDysonCounter()
    nodal = LT.linked_fresh_map(zero_shift,seed;projector=nothing,workers=1,counter=nodal_count)
    @test LT.linked_dyson_count(nodal_count) == 2*p.ne*p.nk
    @test LT.linked_dyson_count(direct_count) == 6*p.ne*p.nk
    @test reference.source[:,:,:,:,1] ≈ nodal.source[:,:,:,:,1] rtol=1e-12
    @test reference.source[:,:,:,:,2:end] == nodal.source[:,:,:,:,2:end]
    shifted = LT.linked_fresh_map(p,seed;projector=nothing,workers=1,
        direct_lo_displacement=1.)
    b = p.v.bose
    # At each edge only the inward shifted energy exists. The zero-shift
    # reference at that source node contains both Bose weights.
    for (target, source, factors) in ((1,2,(1+b,b)),(p.ne,p.ne-1,(b,1+b)))
        for component in 1:2
            @test shifted.source[:,component,target,1,1] ≈
                (factors[component]/(1+2b)) .* nodal.source[:,component,source,1,1] rtol=1e-12
        end
    end
    edge = LT.linked_fresh_map(p,seed;projector=nothing,workers=1,
        direct_lo_displacement=last(p.en)-first(p.en)+1)
    @test all(iszero, edge.source[:,:,:,:,1])

    uniform = LT.advance_linked(p,seed;mixing=0.4,projector=LT.project_linked_uniform,
        subdivisions=2,uniform_storage=(subdivisions=2,lo_displacement=0.35),workers=1)
    @test uniform.problem.en == collect(-2.:0.5:2.)
    @test uniform.result.summary["collision_input_quadrature_source_nodes"] == p.ne
    @test sum(uniform.problem.we) ≈ last(p.en)-first(p.en) rtol=1e-14

    # A stale order can pass all shape, total-mass and positivity checks.
    # Identity LO leaves its weighted adjoint unchanged, isolating projection.
    wrong = copy(zero_shift.we)
    wrong[1],wrong[2] = wrong[2],wrong[1]
    stale = LT.LinkedProblem(p.en,wrong,p.wk,p.geo.modes,p.nb,p.geo.offsets,
        p.geo.voltage,p.geo.reach,p.h,p.hops,p.const_by_channel,zero_shift.v;
        p.spin_degeneracy,p.current_scale,p.density_scale,p.target_dimless)
    @test_throws ArgumentError LT.linked_fresh_map(stale,seed;
        projector=LT.project_linked_uniform,workers=1)
    refine = LT.LinkedEnergyRefinement(0.35;relative_tolerance=0.2,absolute_tolerance=1e-5,max_nodes=36)
    @test_throws ArgumentError LT.advance_linked(p,seed;mixing=0.4,energy_refinement=refine,
        projection_for_collision=false)
    serial = LT.advance_linked(p,seed;mixing=0.4,energy_refinement=refine,workers=1,subdivisions=3)
    pp = serial.problem
    @test pp.ne > p.ne
    @test count(x->0<x<1,pp.en) > 1
    @test pp.support[[1,end]] == p.support[[1,end]]
    @test sum(pp.we) ≈ sum(p.we)
    @test pp.shift_error < 1e-12
    @test serial.adaptation.violating_probes > 0
    @test size(serial.next,3) == pp.ne
    @test size(serial.result.source,3) == pp.ne
    fixed = LT.advance_linked(p,seed;mixing=0.4,workers=1,subdivisions=3)
    @test serial.result.summary["collision_input_quadrature_source_nodes"] == p.ne
    adaptive_input = serial.result.summary["projected_input"]
    fixed_input = fixed.result.summary["projected_input"]
    @test adaptive_input["pole_count_by_ring"] == fixed_input["pole_count_by_ring"]
    @test only(adaptive_input["sample_count_by_ring"]) > only(fixed_input["sample_count_by_ring"])

    # The center modes decouple in this diagonal fixture. The input width is
    # constant on [-2, 2] and tapers linearly to zero at -3 and 3. Integrate
    # the exact scalar resolvent with independent composite Simpson quadrature.
    # Energy is in units of 100 meV. The ring measure is spin*wk/(2π).
    lesser = seed[1,1,1,1,1]
    greater = seed[1,2,1,1,1]
    width = lesser+greater
    levels = [real(h[m,m,1]) for m in p.geo.center_modes]
    xlogx(x) = iszero(x) ? 0.0 : x*log(x)
    function trace_norm(e)
        pv = (xlogx(e+3)-xlogx(e+2)+xlogx(2-e)-xlogx(3-e))/(2π)
        return sum(inv((e-level-width*pv)^2+(width/2)^2) for level in levels)
    end
    function simpson_trace(panels)
        lo, hi = first(energy), last(energy)
        step = (hi-lo)/panels
        interior = sum((isodd(i) ? 4 : 2)*trace_norm(lo+i*step) for i in 1:panels-1)
        return step*(trace_norm(lo)+interior+trace_norm(hi))/3
    end
    fine_reference = simpson_trace(16384)
    @test simpson_trace(8192) ≈ fine_reference rtol=1e-12
    density_weight = p.spin_degeneracy*only(p.wk)*p.density_scale/(2π)
    for (diagnostic, height) in (("raw_sheet_cm2",lesser),("raw_holes_cm2",greater))
        expected = fine_reference*density_weight*height
        # The two configured GL12 rules each resolve this fixture within 9e-9
        # relative error. Allow 2e-8 for fixed-order integration error.
        @test fixed_input[diagnostic] ≈ expected rtol=2e-8
        @test adaptive_input[diagnostic] ≈ expected rtol=2e-8
    end
    losses = serial.result.summary["LO_band_loss_raw"]
    @test all(>=(0),losses.plus_lesser_greater_cm2)
    @test all(>=(0),losses.minus_lesser_greater_cm2)

    # The raw affine prolongation preserves the energy integral. For a
    # linear, E-independent elastic operator it also preserves the integral
    # of the output, separately for lesser and greater before normalization.
    old_g = dropdims(sum(seed;dims=5);dims=5)
    refined_input = LT.prolong_linked_source(seed,p.en,pp.en)
    new_g = dropdims(sum(refined_input;dims=5);dims=5)
    old_action, new_action = similar(seed),similar(refined_input)
    LT.scatter_packed!(old_action,old_g,p.v)
    LT.scatter_packed!(new_action,new_g,pp.v)
    for c in 1:2, channel in 2:5
        @test old_action[:,c,:,1,channel]*p.we ≈ new_action[:,c,:,1,channel]*pp.we rtol=1e-10 atol=1e-15
    end
    @test minimum(serial.result.summary["projected_input"]["kinetic_PSD_min_relative"]) >= -1e-9

    reference = dropdims(sum(p.const_by_channel;dims=(3,4));dims=(3,4))
    queries = reshape(collect(range(-3.5,3.5;length=247)),:,1)
    old_plan = LT.CausalRows(p.en,queries;support=p.support)
    new_plan = LT.CausalRows(pp.en,queries;support=pp.support)
    old_fields = LT.sample_packed_ring(old_plan,seed[:,:,:,1,1],reference)
    new_fields = LT.sample_packed_ring(new_plan,refined_input[:,:,:,1,1],reference)
    for comp in 1:3
        @test old_fields[:,:,comp,:,:] ≈ new_fields[:,:,comp,:,:] rtol=1e-11 atol=1e-14
    end

    next_serial = LT.advance_linked(pp,serial.next;mixing=0.4,workers=1,selected_rows=true)
    next_pooled = LT.advance_linked(pp,serial.next;mixing=0.4,workers=1,chunk_workers=2,selected_rows=true)
    @test next_serial.result.source == next_pooled.result.source
    @test next_serial.next == next_pooled.next
    @test next_serial.result.summary["projected_fresh"]["raw_profile_A_cm2"] ==
        next_pooled.result.summary["projected_fresh"]["raw_profile_A_cm2"]
end

@testset "Two narrow peaks on one physical quadrature sample" begin
    energy = [-1.,1.]
    q = reshape(ComplexF64[1,0],2,1)
    modes = zeros(ComplexF64,6,3)
    modes[1,1] = modes[3,2] = modes[5,3] = 1
    tail = LT.TailGeometry(modes,q,1,[-1,0,1],0.13,1)
    blank = zeros(ComplexF64,2,1,1,1)
    ring = LT.CausalRing(LT.CausalGeometry(energy,LT.tapered_support(energy),
        zeros(ComplexF64,1,1),tail.voltage,1),LT.SelfEnergyFamily(blank,blank,blank))
    first_peak, second_peak = -0.22,0.32
    first_width, second_width = 0.003,0.008
    lorentz(x,center,width) = width/(π*((x-center)^2+width^2))
    integral(center,width) =
        (atan((1-center)/width)-atan((-1-center)/width))/π
    lesser(x) = 0.8lorentz(x,first_peak,first_width)+0.2lorentz(x,second_peak,second_width)
    greater(x) = 0.3lorentz(x,first_peak,first_width)+0.7lorentz(x,second_peak,second_width)
    function sampler(_,_,points,_,_,_,_)
        gl = reshape(im.*lesser.(points),:,1,1)
        gg = reshape(-im.*greater.(points),:,1,1)
        return (;gr=(gg-gl)/2,gl,gg,seams=zeros(3,2,length(points)),seam_lesser=zeros(2,length(points)))
    end
    # Exact pole coordinates are deliberately supplied to isolate integration
    # and representation from errors in Dyson pole location.
    scan = (;points=energy,poles=[(;energy=first_peak,width=first_width),
        (;energy=second_peak,width=second_width)])
    options = LT.LinkedEnergyQuadrature(relative_tolerance=2e-5,kinetic_atol=1e-10,
        seam_atol=1e-10,max_depth=9)
    rule = LT.adaptive_linked_rule(ring,tail,zeros(3,3),zeros(3),scan,6,options;grading=true,sampler)
    @test rule.estimator.splits > 0
    @test maximum(rule.estimator.maxima) <= 1
    @test sum(rule.weights) ≈ 2 atol=2e-14
    coarse = LT.integrate_linked(ring,tail,zeros(3,3),zeros(3),rule,1.;project=true,sampler)
    storage = sort!(unique!([energy; collect(range(first_peak-0.012,first_peak+0.012;length=25));
        collect(range(second_peak-0.032,second_peak+0.032;length=25))]))
    refined = LT.integrate_linked(ring,tail,zeros(3,3),zeros(3),rule,1.;project=true,sampler,storage)
    analytic = [0.8 0.2; 0.3 0.7]*[integral(first_peak,first_width),integral(second_peak,second_width)]
    @test [sum(coarse.occupied),sum(coarse.holes)] ≈ analytic rtol=5e-5
    @test coarse.occupied == refined.occupied
    @test coarse.holes == refined.holes
    for (component,sign,oracle) in ((2,1,lesser),(3,-1,greater)), x in (first_peak,second_peak)
        coarse_error = abs(oracle(x) - sign*imag(sum(coarse.moments[1,1,component,:])/2))
        fine_error = abs(oracle(x) - sign*imag(refined.moments[1,1,component,findfirst(==(x),storage)]))
        @test fine_error < 0.15coarse_error
    end
end
