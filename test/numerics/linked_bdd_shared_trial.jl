module LinkedBDDSharedTrialTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")
include("../support/field_shared.jl")

function check_area(sign)
    ctx,X = fixture(sign)
    (;profiles,g,s) = joint_grid()
    el = (;profiles,grids=g,scales=s)
    root = (;mu=.086,U=X.U.-dot(el.grids.wˣ,X.U),roots=0)
    kT,op,sub = .055,ctx.op,ctx.rule
    nodes = LT.linked_bdd_causal_nodes(2;area_rule=:gauss)
    store = (;get=(name,j,ring)->copy(X[name]))
    # Искусственная проверка по двум позициям, исходное прямое
    # число для неё задано равным 0,983. Грани и мера кольца общие.
    ctx = (;ctx...,drive_shift=sign,el,verify_transfer=false,p=(;ctx.p...,energy_scale_eV=.1))
    firstI = sum(nodes[j].weight*sum(direct((;ctx...,rule=(;sub...,phase=sub.phase+nodes[j].phase),
        w=LT._field_split_weights((;sub...,phase=sub.phase+nodes[j].phase),root.mu,kT,sign)),
        (;X...,root.U)).I) for j in eachindex(nodes))
    sheet = firstI*ctx.p.target_dimless/.983
    el.profiles.Nᴰ .*= sheet/dot(el.grids.wˣ,el.profiles.Nᴰ)
    ctx = (;ctx...,p=(;ctx.p...,target_dimless=sheet))
    args = (store,ctx,op,sub,kT,root,nodes,1)
    @test_throws ArgumentError LT._area_shared_plan(args...;band_budget=1)
    @test_throws ArgumentError LT._area_shared_context((;ctx...,drive_boundary=:window),
        op,sub,root,kT,1,nodes[1],1)
    plan = LT._area_shared_plan(args...;band_budget=2^20)
    @test plan.before.metrics.I≈.983
    @test plan.answer.ok
    trial = LT._area_shared_trial(args...,plan)
    @test trial.ok
    @test trial.after.metrics.I≈1 atol=1e-12
    @test trial.delta_width<1e-14
    @test abs(dot(el.grids.wˣ,trial.after.U))<1e-12
    @test norm(trial.after.currents.equation,Inf)<1e-12
    @test abs(trial.after.metrics.signed)<1e-12
    @test trial.after.metrics.rhs<plan.before.metrics.rhs
    @test LT._thermal_gauss(el,trial.after.U,sheet*trial.after.profile).r_P<1e-10
    @test !iszero(trial.after.metrics.rP)
    @test trial.after.metrics.rP≈LT._thermal_gauss(el,root.U,sheet*trial.after.profile).r_P
    @test LT._area_shared_trial(args...,plan)==trial
    wrong = (;plan...,weights=plan.weights./2)
    @test_throws ArgumentError LT._area_shared_trial(args...,wrong)
    @test_throws ArgumentError LT._area_shared_trial(args...,plan;fraction=0.)
    @test LT._area_shared_trial(args...,plan;fraction=.5).after.metrics.I≈.9915
    @test all(q->abs(q.number_error)<1e-12,trial.rows)
    @test abs(trial.after.metrics.H-trial.after.metrics.I)>1e-8
    saved = Dict{Tuple{Symbol,Int},Array{ComplexF64,4}}()
    capture = (;get=(name,j,ring)->copy(get(saved,(name,j),X[name])),
        put=(name,j,ring,a)->(saved[(name,j)] = copy(a)))
    args = (capture,ctx,op,sub,kT,root,nodes,1)
    @test_throws ArgumentError LT._area_kinetic!(args...,1)
    @test isempty(saved)
    kinetic = LT._area_kinetic!(args...,2^20)
    @test kinetic.before≈-.017
    @test kinetic.target≈kinetic.direct atol=1e-12
    @test kinetic.wn≈plan.before.metrics.wn
    @test kinetic.wp≈plan.before.metrics.wp
    @test kinetic.rhs≈plan.before.metrics.rhs
    @test length(kinetic.positions)==length(nodes)
    for (j,m) in enumerate(kinetic.positions)
        @test m.j==j
        @test m.delta_width<1e-14
        @test m.lambda<=1e-10
        @test m.original<=1e-6
        @test m.x≈trial.bound.result[j].x
        d = reshape(m.x,ctx.p.nk,:)' .* (X.n[1,2,:,:]+X.p[1,2,:,:])
        @test saved[(:n,j)][1,2,:,:]≈X.n[1,2,:,:]+d
        @test saved[(:p,j)][1,2,:,:]≈X.p[1,2,:,:]-d
        @test_throws ErrorException LT._area_kinetic_check((;I=m.before+m.direct+.001,psd=0.),kinetic,j)
    end
    measured = LT._area_return!(args...;kinetic)
    @test measured.metrics.I≈1 atol=1e-12
    @test measured.fresh.U≈trial.after.U
    @test measured.metrics.wn≈trial.after.metrics.wn
    @test measured.metrics.wp≈trial.after.metrics.wp
    @test measured.metrics.width≈trial.after.metrics.width
    @test measured.currents.current≈trial.after.currents.current
end

@testset "Полевой предиктор, профиль и повторный Пуассон" begin
    check_area(2)
    check_area(-2)
    control = LT._area_kinetic_control
    @test isnothing(control(true,100,true,true,:shared_paired,false))
    @test isnothing(control(false,nothing,false,false,:window,false))
    for bad in ((true,100,true,false,:shared_paired,false),
        (true,100,true,true,:shared_paired,true),(true,100,false,true,:shared_paired,false),
        (true,100,true,true,:shared,false),(true,nothing,true,true,:shared_paired,false),
        (false,100,true,true,:shared_paired,false),(true,0,true,true,:shared_paired,false),
        (true,true,true,true,:shared_paired,false))
        @test_throws ArgumentError control(bad...)
    end
end
end
