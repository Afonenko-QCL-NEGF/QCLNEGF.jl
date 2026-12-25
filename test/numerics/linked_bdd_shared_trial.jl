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
end

@testset "Полевой предиктор, профиль и повторный Пуассон" begin
    check_area(2)
    check_area(-2)
end
end
