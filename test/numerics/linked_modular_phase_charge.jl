module LinkedModularPhaseChargeTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")
include("../support/bdd_phase_charge.jl")

@testset "Андерсон с одной строкой нейтральности" begin
    solve = LT._modular_phase_constraint
    # Независимая опора — полная система с двумя множителями Лагранжа.
    R = [1. 0. 1.; 1. 2. 1.; 1. 1. 3.; 0. 1. 2.]
    G = R'*R
    Q = [-2.,.5,1.7]
    A = [ones(3) Q]'
    direct = [G A'; A zeros(2,2)]\[0.,0.,0.,1.,0.]
    for scale in (1.,1.e-10)
        t = solve(scale^2 .* G,scale .* Q)
        @test t.rank==2 && t.bracketed && t.reason===:candidate
        @test sum(t.coeff)≈1 atol=1.e-13
        @test abs(t.prediction)<=1.e-13*scale
        @test t.coeff≈direct[1:3] atol=1.e-13
    end
    @test solve(G,zeros(3)).reason===:charge_rank
    @test solve(G,ones(3)).reason===:charge_rank
    @test solve(G,[1.,1.,1. + 1.e-10]).reason===:charge_rank
    @test solve(G,abs.(Q)).reason===:same_sign
    @test solve(ones(3,3),Q).reason===:history_rank
    @test solve(G[1:2,1:2],[-1.,3.]).coeff≈[.75,.25]
    @test_throws ArgumentError solve(G,[Inf,1.,2.])
    @test_throws DimensionMismatch solve(G,[1.,2.])
    m = (;I=1.,wn=0.,wp=0.,width=0.,dU=0.,rP=0.)
    a = (;Q=.1,D=.2,residual=.3,m)
    b = (;Q=0.,D=0.,residual=0.,m)
    judge = LT._modular_phase_constraint_verdict
    @test judge(a,b)===:accepted
    @test judge(a,a)===:no_progress
    @test judge(a,(;b...,residual=.4))===:residual_growth
    @test judge(a,(;b...,D=.25))===:drift_growth
    @test judge(a,(;b...,Q=-.11))===:charge_growth
    @test judge(a,(;b...,m=(;m...,dU=1.e-8)))===:lost_tolerance
    @test judge((;a...,m=(;m...,wp=5.e-9)),(;b...,m=(;m...,wp=2.e-8)))===:lost_tolerance
    @test LT._modular_phase_charge_ready(b)
    @test !LT._modular_phase_charge_ready((;b...,D=-1.01e-11))
    @test !LT._modular_phase_charge_ready((;b...,Q=1.01e-11))
    @test !LT._modular_phase_charge_ready((;b...,m=(;m...,wp=1.01e-11)))

    # Даже с точным линейным прогнозом отсечение запрещает замену A.
    x = (;n=ones(1,1,1,1),p=ones(1,1,1,1),U=[0.])
    q = (;workers=1,op=(;nz=1))
    h = (;trial=[[-2.,1.,0.],[1.,1.,0.]],gram=G[1:2,1:2])
    mix = (;coeff=[0.,1.])
    denied = LT._modular_phase_constrained(q,x,h,mix,[-1.,1.],nothing,nothing)
    @test denied.state===x && denied.mixing===mix && isnothing(denied.raw)
    @test denied.info.reason===:clipped && denied.info.clipped==1
    @test !denied.info.accepted && denied.info.raw_calls==0
end

@testset "Сырой контроль перед свободным шагом" begin
    q0 = problem()
    seed = LT.linked_modular_seed(q0;width=.1,mu=.031,potential=[.017,0.,-.017])
    x = LT.linked_modular_phase_state(q0,seed,[-1/3,0.,1/3],fill(1/3,3);degree=7)
    fill!(x.n,.04)
    fill!(x.p,.06)
    saved = deepcopy(x)
    initial = LT.linked_modular_phase_step(q0,x)
    q = problem(q0.units.target_dimless*initial.metrics.I/(1+1.e-6))
    prepare = LT.linked_modular_phase_prepare
    opts = (;prepare=:transfer,steps=2,depth=3,real_history=true,blend=.005)
    control = prepare(q,x;opts...)
    previous = prepare(q,x;opts...,number_metric=true)
    @test !any(r->hasproperty(r,:charge),control.records)
    for method in (:anderson,:metric,:constrained,:filling,:krylov,:drift_krylov)
        rows = NamedTuple[]
        t = prepare(q,x;opts...,charge_method=method,observe=r->push!(rows,r))
        @test rows==t.records
        final = last(rows).charge
        @test final.method===method && final.checked && !final.ready && final.exhausted
        @test final.attempts==2 && final.applied+final.rejected==final.attempts
        @test all(r->r.charge.attempted,rows)
        first_free = LT.linked_modular_phase_step(q,t.state)
        second_free = LT.linked_modular_phase_step(q,first_free.fresh)
        @test final.Q≈first_free.metrics.I-1. atol=2.e-11
        @test final.D≈second_free.metrics.I-first_free.metrics.I atol=2.e-11
        @test final.residual≈first_free.phase_audit.residual rtol=2.e-10
        if method===:anderson
            @test t.state==control.state && final.applied==2
            @test all(j->rows[j].mixing==control.records[j].mixing,eachindex(rows))
        elseif method===:metric
            @test t.state==previous.state && final.applied==2
            @test t.anderson_metric===:unweighted_with_number
            @test first(rows).mixing.number_prediction≈1.e-6 atol=1.e-11
            @test final.previous_prediction_error==(last(rows).metrics.before-1.)-first(rows).mixing.number_prediction
            @test final.prediction≈dot(last(rows).mixing.coeff,[r.metrics.before-1. for r in rows]) atol=1.e-13
            @test final.prediction_error==final.Q-final.prediction
        elseif method===:constrained
            @test first(rows).charge.reason===:charge_rank
            @test final.detail.numbers==[r.metrics.before-1. for r in rows]
            @test final.accepted || t.state==control.state
        else
            @test final.detail.accepted==final.accepted
            limit = method===:drift_krylov ? 10 : 6
            @test final.raw_calls in 1:2 && final.tangent_calls in 0:limit
        end
    end
    @test isequal(x,saved)
    @test_throws ArgumentError prepare(q,x;opts...,charge_method=:unknown)
    @test_throws ArgumentError prepare(q,x;opts...,charge_method=:metric,real_history=false)
    @test_throws ArgumentError prepare(q,x;opts...,charge_method=:constrained,number_metric=true)
    @test_throws ArgumentError prepare(q,x;opts...,charge_method=:anderson,prepare=:damped)
    cost(method) = LT.linked_modular_phase_budget(q.op.nz,q.op.ne,q.op.nk,q.pad,
        q.workers,length(x.nodes);degree=x.degree,history=3,real_history=true,charge_method=method)
    @test cost(:legacy).extra_bytes<cost(:anderson).extra_bytes<
        cost(:constrained).extra_bytes<cost(:krylov).extra_bytes
    @test cost(:drift_krylov).extra_bytes==cost(:krylov).extra_bytes+2cost(:krylov).state_bytes
    @test_throws ArgumentError prepare(q,x;opts...,charge_method=:drift_krylov,overlap=(;))
    short = (;q...,max_bytes=q.storage.required_bytes+cost(:krylov).extra_bytes-1)
    @test_throws ArgumentError prepare(short,x;opts...,charge_method=:krylov)
    short = (;q...,max_bytes=q.storage.required_bytes+cost(:drift_krylov).extra_bytes-1)
    @test_throws ArgumentError prepare(short,x;opts...,charge_method=:drift_krylov)
end
end
