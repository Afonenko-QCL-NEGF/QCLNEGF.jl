module LinkedModularPhaseKrylovTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

@testset "Одна строка числа, все строки невязки" begin
    # Вторая координата не влияет на число, но её остаток входит в цель.
    # Сравнение с плотной задачей в явном ядре ограничения.
    A = Diagonal([1.,2.,-3.,4.])
    r = [1.,2.,.5,-1.]
    u = [2.,0.,0.,0.]
    DI = [.5,0.,0.,0.]
    Q = .2
    act(z) = (A*(z-u*dot(DI,z)),dot(DI,z))
    v,m = LT._modular_charge_arnoldi(act,r-Q*A*u)
    @test m.rank==m.columns==3
    delta = v.step-(Q+v.a)*u
    @test dot(DI,delta)≈-Q
    @test delta≈[-2Q; A[2:end,2:end] \ (-r[2:end])]
    @test norm(r+A*delta)≈m.linear_minimum≈.6
    bad,why = LT._modular_charge_arnoldi(z->(zero(z),0.),r)
    @test isnothing(bad) && why.rank==0 && why.reason===:rank_deficient
    closed,why = LT._modular_charge_arnoldi(z->(2z,0.),r)
    @test why.rank==why.columns==1 && closed.step≈-.5r
    x = (;n=[0.,.04,.1],p=[0.,.06,0.],U=[0.])
    h = LT._modular_phase_filling(x)
    @test h.n≈[0.,.024,0.] && h.n==-h.p && iszero(h.U)
    @test LT._modular_charge_fraction(x,h,2.,h,.01,.01)<1
    @test LT._modular_charge_fraction(x,h,4.,h,.01,.01)==0
    @test LT._modular_charge_fraction(x,h,0.,h,.01,.18)≈.5
    # Одно попадание в число не даёт приёма шага.
    row = (;wn=1.,wp=1.,width=1.,rP=1.,dU=0.)
    a = (;Q=.1,D=.2,residual=1.,m=row)
    b = (;Q=0.,D=.1,residual=.8,m=row)
    pred = (;predicted_Q=0.,predicted_D=.1,predicted_residual=.8,
        DD=-.1,trial_frozen=.8,vector_error=0.)
    verdict(trial,metric=pred) = LT._modular_charge_verdict(a,trial,metric)
    @test verdict(b)===:accepted
    @test verdict((;b...,residual=1.1))===:residual_growth
    @test verdict((;b...,D=.3),(;pred...,predicted_D=.3))===:drift_growth
    @test verdict(b,(;pred...,vector_error=.2))===:prediction_mismatch
    @test verdict((;b...,m=(;row...,dU=1.)))===:lost_tolerance
end

include("../support/bdd_phase_charge.jl")

@testset "Отклик с фиксированной Γ, полный шаг и производная дрейфа" begin
    q0 = problem()
    seed = LT.linked_modular_seed(q0;width=.1,mu=.031,potential=[.017,0.,-.017])
    x = LT.linked_modular_phase_state(q0,seed,[-1/3,0.,1/3],fill(1/3,3);degree=7)
    fill!(x.n,.04)
    fill!(x.p,.06)
    saved = deepcopy(x)
    # У M5 ядра не зависят от донорной дозы. На этой малой задаче
    # задаём известное отклонение и конечный запас положительности.
    full = LT.linked_modular_phase_step(q0,x;check_pairs=true)
    q = problem(q0.units.target_dimless*full.metrics.I/(1+1.e-6))
    fft = LT._modular_phase_fft(q,x)
    raw = LT._modular_phase_raw(q,x,fft)
    @test raw.Q≈1.e-6 atol=1.e-11
    first = LT.linked_modular_phase_step(q,x;check_pairs=true)
    second = LT.linked_modular_phase_step(q,first.fresh;check_pairs=true)
    @test raw.D≈second.metrics.I-first.metrics.I rtol=2.e-9 atol=1.e-11
    @test raw.residual≈first.phase_audit.residual rtol=2.e-10
    for key in (:n,:p,:U)
        @test raw.y[key]≈first.fresh[key] rtol=2.e-10 atol=1.e-13
    end
    u = LT._modular_phase_filling(x)
    sample(t) = LT._modular_phase_raw(q,(;x...,n=x.n+t*u.n,p=x.p+t*u.p),fft)
    h = 1.e-5
    plus,minus = sample(h),sample(-h)
    probe = LT._modular_phase_charge_trial(q,x,:filling,fft)
    t = probe.info
    @test t.reason!==:numerical_failure
    @test t.DIu≈.6raw.m.I rtol=1.e-10
    @test t.DIu≈(plus.Q-minus.Q)/(2h) rtol=1.e-7
    @test t.DD/t.alpha≈(plus.D-minus.D)/(2h) rtol=1.e-6 atol=1.e-7
    @test abs(t.predicted_Q)<=1.e-12 && abs(t.trial_Q)<=1.e-11
    @test t.raw_calls==2 && t.tangent_calls==3
    @test probe.state.n+probe.state.p≈x.n+x.p
    # При переменной Γ и U нельзя заменить DI(F(x)) действием DI(x).
    v = (;n=.11x.n,p=.03x.p,U=[.002,0.,-.002])
    metric = LT._modular_newton_metric(q,x,raw.y)
    _,d = LT._modular_charge_prediction(x,raw,v,metric,
        w->LT.linked_modular_phase_tangent(q,x,w),(y,w)->LT._modular_phase_response_tangent(q,y,w))
    mixed(t) = LT._modular_phase_raw(q,(;x...,n=x.n+t*v.n,p=x.p+t*v.p,U=x.U+t*v.U),fft)
    upper,lower = mixed(h),mixed(-h)
    @test d.DI≈(upper.Q-lower.Q)/(2h) rtol=1.e-6 atol=1.e-7
    @test d.DD≈(upper.D-lower.D)/(2h) rtol=1.e-6 atol=1.e-7
    newton = LT._modular_phase_charge_trial(q,x,:krylov,fft)
    @test newton.info.reason!==:numerical_failure
    @test 1<=newton.info.rank<=newton.info.columns<=3
    @test newton.info.tangent_calls<=6
    for response in (probe,newton)
        @test response.info.accepted==(response.info.reason===:accepted)
        if response.info.accepted
            @test minimum(response.state.n)>=0 && minimum(response.state.p)>=0
            @test abs(dot(q.op.widths,response.state.U))<1.e-11*sum(q.op.widths)
            @test abs(response.raw.Q)<=abs(raw.Q)
            @test response.raw.residual<=raw.residual
        else
            @test response.state===x && response.raw.Q==raw.Q
        end
    end
    shifted = (;x...,U=x.U.+.1)
    @test LT._modular_phase_charge_trial(q,shifted,:krylov,fft).info.reason===:gauge
    @test_throws ArgumentError LT._modular_phase_charge_trial(q,x,:unknown,fft)
    @test_throws ArgumentError LT._modular_phase_charge_trial((;q...,max_bytes=1),x,:krylov,fft)
    @test isequal(x,saved)
end
end
