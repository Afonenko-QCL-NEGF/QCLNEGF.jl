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

@testset "Полная невязка и цена ограничения дрейфа на тех же столбцах" begin
    # В координатах 2…4 нейтральная задача диагональна. После
    # компенсации числа первый компонент невязки неизбежно равен 0,6.
    A = Diagonal([1.,2.,-3.,4.])
    r = [1.,2.,.5,-1.]
    u = [2.,0.,0.,0.]
    DI = [.5,0.,0.,0.]
    Q = .2
    b = r-Q*A*u
    project(z) = (A*(z-u*dot(DI,z)),dot(DI,z))
    old,previous = LT._modular_charge_arnoldi(project,b)
    function choose(offset;R0=norm(r),scale=1.)
        d = Float64[]
        function act(z)
            push!(d,scale*z[2])
            return project(z)
        end
        drift = (;Au=A*u,Wu=u,gauge=Float64[],DIu=1.,DDu=.3,drift_columns=d,drift_offset=offset,
            column_seconds=zeros(4),R0)
        LT._modular_charge_arnoldi(act,b;drift)
    end
    fit,m = choose(.25)
    @test m.rank==m.basis_rank==m.columns==3
    @test m.basis_singular_values≈svdvals(reshape(m.basis_R,3,3))
    @test m.linear_minimum≈previous.linear_minimum≈.6
    @test m.minimum_D≈.25+old.step[2]≈-.75
    @test m.drift_mode===:band && m.drift_target==-1.e-11
    @test m.drift_gain≈.5 && iszero(m.drift_lost)
    @test m.drift_radius≈.5sqrt(norm(r)^2-.6^2)
    @test m.drift_low≈m.minimum_D-m.drift_radius
    @test m.drift_high≈m.minimum_D+m.drift_radius
    @test m.drift_slack_low<=m.drift_low<m.drift_high<=m.drift_slack_high
    @test length(m.slack_column)==5 && norm(m.slack_column)≈norm(A*u)
    @test svdvals(reshape(m.hessenberg,4,3))≈m.singular_values
    delta = fit.step-(Q+fit.a)*u
    @test dot(DI,delta)≈-Q
    @test .25+delta[2]≈m.drift_target atol=2.e-15
    @test norm(r+A*delta)≈m.drift_residual≈hypot(.6,2*(.75-1.e-11))
    c,center = choose(1.)
    @test center.drift_mode===:minimum && c.step≈old.step
    c,edge = choose(1.75;R0=1.)
    @test edge.drift_mode===:reserve && edge.drift_radius≈.4
    @test edge.drift_target≈.75-.95*.4
    @test norm(b+first(project(c.step)))≈edge.drift_residual≈hypot(.6,.95*.8)
    @test edge.drift_residual<1.
    c,bad = choose(.25;R0=.5)
    @test isnothing(c) && bad.reason===:residual_infeasible && !bad.drift_slack_feasible
    c,bad = choose(.25;scale=0.)
    @test isnothing(c) && bad.reason===:drift_rank && bad.drift_gain<=bad.drift_floor
    # При потере столбца нельзя объявлять доступным дрейф вдоль него.
    data = (;Au=A*u,Wu=u,gauge=Float64[],DIu=1.,DDu=0.,drift_columns=[.125],drift_offset=.1,
        column_seconds=zeros(2),R0=norm(r))
    c,bad = LT._modular_charge_arnoldi(z->(zero(z),0.),b;drift=data)
    @test isnothing(c) && bad.reason===:rank_deficient && bad.drift_lost≈.125
    # Мода одного числа и постоянный U сменяют представление, а не
    # физическое состояние. При полном исключении остаётся один столбец.
    gauge = normalize([1.,2.])
    V = [[1.,0.,0.,0.],[0.,0.,gauge...],[0.,1.,0.,0.]]
    basis = LT._modular_drift_basis!(V,[.5,0.,0.],u,gauge)
    @test basis.basis_rank==1 && first(basis.basis_singular_values)≈1.
    c,bad = LT._modular_charge_arnoldi(z->(copy(z),.5),u;drift=(;data...,drift_offset=.25))
    @test isnothing(c) && bad.rank==1 && bad.basis_rank==0 && bad.reason===:basis_rank
    # Внутренний экстремум, касание границы и случай, когда с точным
    # числом область пуста, но с разрешённым люфтом она существует.
    slack = LT._modular_drift_slack
    allq = slack(zeros(2),[0.,1.],0.,1.,1.,1.,2.)
    @test allq.drift_slack_high≈sqrt(2.) && allq.drift_slack_low≈-sqrt(2.)
    part = slack(zeros(2),[0.,1.],0.,1.,1.,1.,.25)
    @test part.drift_slack_high≈.25+sqrt(1-.25^2)
    part = slack([2.,0.],[2.,0.],0.,0.,1.,1.,.75)
    @test part.drift_slack_feasible && part.drift_slack_high≈sqrt(.75)
    flat = slack([.6],zeros(1),0.,1.,1.,1.,.1)
    @test flat.drift_slack_high≈.9 && flat.drift_slack_low≈-.9
    # Маски одинаковой мощности переключаются на разных интервалах.
    fft = (;bernstein=LT._modular_bernstein_matrix(7))
    x = (;n=ones(1,21,1,1),p=zeros(1,21,1,1))
    z = deepcopy(x)
    x.n[8] = z.n[14] = 100.
    @test LT._modular_drift_mask_changes(x,x,fft)==0
    @test LT._modular_drift_mask_changes(x,z,fft)>0
    @test LT._modular_drift_mask_changes(x,z,(;))==0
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
    cap = LT.linked_modular_phase_capabilities()
    @test cap.drift_krylov && cap.drift_plan.max_columns==3
    drift = LT._modular_phase_charge_trial(q,x,:drift_krylov,fft)
    row = drift.info
    @test row.reason!==:numerical_failure
    @test row.columns==newton.info.columns && row.rank==newton.info.rank
    @test 0<=row.basis_rank<=row.columns
    @test row.raw_calls<=cap.drift_plan.raw_calls && row.tangent_calls<=cap.drift_plan.tangent_calls
    @test length(row.column_seconds)==row.columns+1
    @test row.DDu≈t.DD/t.alpha rtol=1.e-6 atol=1.e-7
    @test row.drift_offset≈raw.D+row.alpha*row.DDu
    if row.rank==row.columns
        @test row.linear_minimum≈newton.info.linear_minimum
    end
    if hasproperty(row,:trial_Q)
        @test row.mask_changed==row.mask_input+row.mask_output
        @test row.initial_norms.rP==raw.m.rP
        @test !row.accepted || row.trial_norms.wn==drift.raw.m.wn
        @test !row.accepted || iszero(row.mask_changed)
    end
    for response in (probe,newton,drift)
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
    @test LT._modular_phase_charge_trial(q,shifted,:drift_krylov,fft).info.reason===:gauge
    @test_throws ArgumentError LT._modular_phase_charge_trial(q,x,:unknown,fft)
    @test_throws ArgumentError LT._modular_phase_charge_trial((;q...,max_bytes=1),x,:krylov,fft)
    @test isequal(x,saved)
end
end
