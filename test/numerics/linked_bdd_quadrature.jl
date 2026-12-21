module LinkedBDDQuadratureTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function trial(nk;angles=16,rank=8)
    p = reference_parameters(;V_period=0u"mV",Ω₀=.045u"nm^3",ΔV_alloy=.6u"eV",q_s=.02u"nm^-1")
    s = ScaleSystem()
    cells = [3,4,3,4,3,4]
    n = NumericalParameters(;N_z=sum(cells),N_b=2,P_basis=1,N_E=65,N_k=nk,
        E_min=-4p.ħωᴸᴼ,E_max=4p.ħωᴸᴼ,spatial_layer_cells=cells,N_φ=angles,N_qz=129,
        M_E=p.ħωᴸᴼ,k_max=.6u"nm^-1",qz_max=2u"nm^-1",η_seed=.5u"meV")
    g = build_grids(p,n,s)
    faces = [0.;cumsum(g.wˣ)]
    target = cumsum([ustrip(u"m",v.d)/s.L₀_m for v in p.layers])
    @test maximum(abs,faces[cumsum(cells).+1]-target)<2.e-14
    @test all(u->minimum(abs,faces .- ustrip(u"m",u)/s.L₀_m)<2.e-14,p.interfaces)
    profiles = build_profiles(p,n,s,g)
    geometry,_=LT.linked_reference_geometry(p,n,s,g,profiles;
        local_rank=rank,projection_tolerance=.001)
    chain=LT.linked_bdd_chain(p,n,s,g,profiles,geometry;periods=3)
    geo=(;geometry...,local_frame=ComplexF64.(chain.frame))
    base=ScatteringOptions(;LO=true,acoustic=false,impurity=true,IFR=true,alloy=true)
    return (;p,s,g,profiles,geo,base)
end

@testset "Малый переданный импульс и две разные радиальные меры" begin
    for order in (24,32)
        rule = LT._linked_gl_angle(order)
        @test all(>(0),rule.weights)
        @test sum(rule.weights)≈1 atol=5.e-14
        for (k,l) in ((0.,0.),(0.,3.),(2.,2.),(5.9,6.))
            f(q) = [1.,q^2,q^4]
            actual = LT._linked_angular_average(f,k,l,rule)
            @test actual==LT._linked_angular_average(f,l,k,rule)
            @test actual≈[1.,k^2+l^2,k^4+4k^2*l^2+l^4] rtol=2.e-13
            iszero(k) && @test actual==f(l)
        end
    end
    (;p,s,g,profiles,geo,base) = trial(11)
    build(;kw...) = LT.linked_reference_kernels(p,s,g,profiles,geo.local_frame,base;kw...).kernel
    a = build()
    u = build(impurity_angular_order=24)
    v = build(impurity_angular_order=32)
    w = build(impurity_angular_order=56)
    @test norm(a.impurity_covariance-w.impurity_covariance)>1.e-3*norm(w.impurity_covariance)
    for k in keys((;a.lo_covariance,a.alloy,a.interface_pair,a.weights_k,a.lo_plus,a.lo_minus))
        @test getproperty(a,k)==getproperty(u,k)==getproperty(v,k)==getproperty(w,k)
    end
    for j in eachindex(g.κ),i in 1:j
        @test v.impurity_covariance[:,:,i,j]==v.impurity_covariance[:,:,j,i]
        @test v.impurity_covariance[:,:,i,j]≈w.impurity_covariance[:,:,i,j] rtol=1.e-6
    end
    @test_throws ArgumentError build(impurity_angular_order=24,impurity_radial=:cell_pair)
    @test_throws ArgumentError build(impurity_angular_order=24,angular_tolerance=1.e-6)
    @test_throws ArgumentError build(impurity_pair_order=32)
    @test_throws ArgumentError build(channel_angles=(;IFR=(;nodes=[.1],weights=[.5])))
    # Проверка всей сборки на 66 неупорядоченных парах без решения состояния.
    out = LT.linked_bdd_quadrature(p,s,g,profiles,geo,base;lo_longitudinal=:continuum,
        cutoff=9u"meV",nangle=16,order=16,phase_limit=6.,rtol=1.e-5,max_depth=2)
    @test out.accepted && out.reason===:tolerance
    @test out.report.applied.lo_qz==0 && isempty(out.longitudinal.axis)
    @test isnothing(out.report.lo_continuum_difference)
    @test out.report.applied.impurity==24 && out.report.impurity.comparison_order==32
    @test out.report.impurity.order_check.relative>0
    @test out.report.impurity.alternate.passed
    @test out.kernel.impurity_covariance==u.impurity_covariance
end
@testset "План и независимая проверка пяти каналов на общей раме" begin
    (;p,s,g,profiles,geo,base) = trial(3)
    rank = size(geo.local_frame,2)
    options = (;nangle=8,order=8,phase_limit=6.,rtol=1.e-4,atol=1.e-12,
        max_depth=2,cutoff=9u"meV")
    plan(;kw...) = LT.linked_bdd_quadrature_plan(p,s,g,base;rank,options...,kw...)
    assemble(q) = LT.linked_bdd_quadrature(p,s,g,profiles,geo,base,q)
    a = plan()
    @test a.fits && a.required_bytes>0
    @test a.controls.impurity.initial==24
    @test a.controls.lo_angle.initial==length(g.φ)
    @test a.controls.lo_qz.initial==length(g.qᶻ)
    @test a.controls.la_qz.initial==options.order
    @test a.controls.la_angle.initial==options.nangle
    @test a.controls.la_angle.method!==a.controls.lo_angle.method
    for extra in ((;controls=(;invalid=(;initial=2,))), (;max_depth=-1),
            (;controls=(;la_qz=(;initial=7,))), (;controls=(;ifr=(;other=1,))),
            (;controls=(;lo_angle=(;maximum=3,))), (;phase_limit=0.),
            (;lo_longitudinal=:continuum,controls=(;lo_qz=(;initial=9,))),
            (;controls=(;impurity=(;rtol=-1.,))))
        @test_throws ArgumentError plan(;extra...)
    end
    @test_throws ArgumentError assemble((;a...,required_bytes=0))
    missing = assemble(plan(max_bytes=a.required_bytes-1))
    @test !missing.accepted && missing.reason===:memory
    @test isnothing(missing.thermal) && isnothing(missing.kernel)
    @test !missing.report.plan.fits
    @test missing.report.plan.required_bytes == a.required_bytes

    @test plan(ifr_vertex=:amplitude)==a
    @test_throws ArgumentError plan(ifr_vertex=:unknown)
    localplan = plan(ifr_vertex=:local_product)
    @test localplan.options.ifr_vertex===:local_product
    @test localplan.required_bytes>a.required_bytes
    corrected = assemble(localplan)
    @test corrected.accepted && corrected.report.matsubara.passed
    @test corrected.report.matsubara.relative.IFR<1.e-12
    @test corrected.report.matsubara.ifr_moment.closure<1.e-12
    @test corrected.kernel.interface_products !== nothing
    @test isempty(corrected.thermal.problem.v.interface_probes)
    out = assemble(a)
    @test out.kernel.interface_products===nothing
    @test corrected.kernel.interface_pair==out.kernel.interface_pair
    report = out.report
    @test out.kernel===out.thermal.problem.v
    @test out.kernel.la.weights_k==out.kernel.weights_k==g.wᵏ
    @test out.kernel.lo_plus==transpose(out.kernel.lo_minus)
    @test report.matsubara.passed && report.matsubara.lo_reciprocal
    @test maximum(report.matsubara.relative)<1.e-12
    @test report.matsubara.acoustic_balance<1.e-12
    @test maximum(q->q.closure,(report.matsubara.ifr_moment,report.matsubara.alloy_moment))<1.e-12
    @test report.matsubara.alloy_moment.discarded>0
    @test report.matsubara.ifr_moment.discarded>0
    @test report.axes.alloy.weights==g.wˣ
    @test out.accepted && report.applied.lo_qz>length(g.qᶻ)
    @test 0<=report.matsubara.alloy_discarded<=1
    @test length(report.matsubara.interface_discarded)==length(p.interfaces)
    @test report.axes.la.phase_limit==out.kernel.la.phase_limit
    @test report.applied.la_angle==out.kernel.la.nangle
    @test report.applied.la_qz==out.kernel.la.order
    @test report.axes.lo_longitudinal.axis==out.longitudinal.axis
    @test report.applied.lo_qz==length(out.longitudinal.axis)
    @test report.lo_continuum_difference.absolute>0
    @test all(q->q.absolute>=0 && q.relative>=0 && q.weighted_sum>=0,report.errors)
    @test report.accepted==all(q->q.passed,report.errors)

    # В одной модели нельзя оценивать ошибку относительно другой.
    pair = assemble(plan(impurity_radial=:cell_pair))
    @test pair.report.axes.impurity.method===:cell_pair
    @test isnothing(pair.report.impurity.alternate)
    @test pair.kernel.impurity_covariance!=out.kernel.impurity_covariance
    @test pair.kernel.lo_covariance==out.kernel.lo_covariance
    @test pair.kernel.la.covariance==out.kernel.la.covariance

    tight = assemble(plan(max_depth=0,rtol=0.,atol=1.e-28))
    @test !tight.accepted && tight.reason===:budget
    @test !isempty(tight.report.failed)
    @test length(tight.report.static)==length(tight.report.acoustic)==1
    @test tight.report.applied.la_angle==options.nangle
    @test !isnothing(tight.kernel) && tight.report.errors.lo_angle.absolute>0
end
end
