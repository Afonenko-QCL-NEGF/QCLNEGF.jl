module LinkedModularDirectNewtonTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

# Тот же малый вход M5, что в проверке исходного transfer_newton.
# Десятипроцентный запас числа нужен только для разогрева на узком окне.
function fixture()
    c = joint_grid()
    function problem(phys)
        return LT.linked_modular_problem(phys,c.n,c.s,c.g,build_profiles(phys,c.n,c.s,c.g),
            LT.linked_modular_model(:M5);shift=-4,periods=3,workers=1,max_bytes=2^26,
            la_options=(;cutoff=3.5u"meV",order=16,phase_limit=6.,nangle=8))
    end
    q = problem(c.phys)
    (;nz,ne,nk) = q.op
    n = [.026+.0006i+.003sin(.21*e+.17k) for i in 1:nz,e in 1:ne,k in 1:nk]
    p = [.048+.001k+.002cos(.11*e+.27i) for i in 1:nz,e in 1:ne,k in 1:nk]
    x = (;n,p,U=[.006,-.013,.003],mu=.019)
    _,m = LT._modular_damped(q,x,x.n)
    target = .9*m.I*q.units.target_dimless
    donor = target/(c.phys.f_ion*c.s.L₀_m^2)*u"m^-2"
    phys = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(c.phys,k)
        for k in fieldnames(PhysicalParameters))...)
    return problem(phys),x
end

function check_direct(q,m,d)
    @test keys(m)==(:I,:wn,:wp,:width,:rP,:dU,:mean)
    @test keys(d)==(:metrics,:ratios,:R,:W,:failures)
    @test keys(d.metrics)==LT._MODULAR_FIELD_READINGS
    @test length(d.metrics)==21 && length(d.ratios)==20
    @test all(k->isequal(m[k],d.metrics[k]),keys(m))
    s = LT.linked_modular_step_score(d.metrics,q.line.shift)
    @test isequal(d,(;metrics=d.metrics,s...))
    @test all(v->v isa Float64,d.metrics) && all(v->v isa Float64,d.ratios)
end

@testset "Убывание по полной проверке и защита окна" begin
    accept = LT._modular_direct_accept
    ready = LT._modular_newton_ready
    point(R,W) = (;R,W)
    # M5, 9374 → 9415. Максимум семи сырых строк упал с 0,014824 до
    # 0,010983, однако нормированная ошибка числа возросла в 12,31 раза.
    @test !accept(point(4114015.35,415.),point(50637171.93,426.),1.,true)
    @test accept(point(59.917,392.275300593),point(.028,392.275300640),1.,true)
    @test !accept(point(4.,1.),point(.1,nextfloat(1.)),1.,true)
    @test !accept(point(4.,1.),point(.1,.1),1.,false)
    @test !accept(point(.5,1.),point(.5,.8),1.,true)
    @test accept(point(.5,1.),point(prevfloat(.5),1.),1.,true)
    edge = 2*(1-1.e-4*.5)
    @test accept(point(2.,1.),point(edge,1.),.5,true)
    @test !accept(point(2.,1.),point(nextfloat(edge),1.),.5,true)
    @test ready(1.e-11,point(1.,2.))
    @test !ready(1.e-11,point(nextfloat(1.),.1))
    @test !ready(nextfloat(1.e-11),point(.1,.1))
end

@testset "Полный контроль Ньютона в Solver" begin
    q,x = fixture()
    start = LT._modular_expand(x)
    original = deepcopy(start)
    iterate_field = LT.linked_modular_iterate
    solve = LT._modular_diagonal_newton
    options = (;prepare=:transfer_newton,accelerator=:diagonal,blend=1.e-8,steps=227,
        free=8,check_pairs=true,newton_acceptance=:direct)

    @testset "Бюджет до разогрева и несовместимые режимы" begin
        plan = LT.linked_modular_direct_plan()
        @test plan==(;extra_bytes=16777216,disk_bytes=16777216)
        (;nz,ne,nk) = q.op
        peak = max(q.storage.required_bytes,Int(LT._modular_diagonal_tangent_bytes(q))) +
            LT._modular_transfer_newton_bytes(nz,ne,nk,options.steps)+plan.extra_bytes
        @test isnothing(LT._modular_transfer_newton_plan((;q...,max_bytes=peak),:diagonal,
            options.steps;newton_acceptance=:direct))
        events = NamedTuple[]
        run(p,opts) = iterate_field(p,start;opts...,observe=r->push!(events,r))
        for p in ((;q...,max_bytes=peak-1),(;q...,dispersion=:truncated),
                (;q...,pad=0),(;q...,offgrid=3),(;q...,la_sampling=:resolved))
            @test_throws ArgumentError run(p,options)
        end
        for change in ((;steps=224),(;steps=1043),(;free=7),(;check_pairs=false),
                (;prepare=:transfer),(;newton_acceptance=:other),(;anderson=:joint),
                (;save_history=identity),(;accelerator=:none),(;quadrature=:adaptive),
                (;radial_rule=:gauss))
            @test_throws ArgumentError run(q,merge(options,change))
        end
        @test isempty(events)
        @test_throws ArgumentError solve(q,x;budget=3,newton_acceptance=:other)
        @test_throws ArgumentError solve((;q...,max_bytes=peak-1),x;budget=3,newton_acceptance=:direct)
    end

    @testset "Прежний путь и досрочная готовность разогрева" begin
        old = solve(q,x;budget=3)
        @test isequal(old,solve(q,x;budget=3,newton_acceptance=:raw))
        @test !hasproperty(old,:acceptance) && !hasproperty(old,:initial_direct)
        @test all(r->!hasproperty(r,:direct) && all(t->!hasproperty(t,:direct),r.trials),old.history)
        ready = (;I=1.,after=1.,amount=0.,extension=0.,wn=0.,wp=0.,width=0.,dU=0.,rP=0.,mean=0.)
        records = [(;metrics=ready)]
        _,raw = LT._modular_after_transfer(q,x,records,225,error)
        @test raw.status===:warmup_ready && raw.calls==0 && raw.initial==ready
        events = NamedTuple[]
        y,b = LT._modular_after_transfer(q,x,records,225,r->push!(events,r);newton_acceptance=:direct)
        @test y===x && b.status===:budget && b.acceptance===:direct
        @test b.warmup==b.budget==b.calls==b.f_calls==1 && iszero(b.jv_calls)
        @test isempty(b.history) && only(events).step==2
        @test b.initial_direct==b.direct==only(events).direct
        @test b.initial==b.metrics && !hasproperty(b.initial,:after)
        check_direct(q,b.initial,b.initial_direct)
        first_full = LT.linked_modular_step(q,start;check_pairs=true)
        @test all(k->first_full.metrics[k]==b.direct.metrics[k],keys(b.direct.metrics))
        # Нулевая измеренная плотность после проекции не даёт направления DI.
        empty_n = (;x...,n=zero(x.n))
        refused = solve(q,empty_n;budget=3,newton_acceptance=:direct)
        @test refused.status===:zero_number && refused.calls==1 && refused.state===empty_n
        @test refused.direct==refused.initial_direct && :direct_number in refused.direct.failures
    end

    @testset "Одна проба после проекции и восемь независимых подстановок" begin
        events,saved = NamedTuple[],NamedTuple[]
        out = iterate_field(q,start;options...,observe=r->push!(events,r),save_step=(i,r)->push!(saved,r))
        b = out.newton
        @test start==original && b.acceptance===:direct
        @test b.warmup==length(out.preparation)==224 && out.preparation==events[1:224]
        @test b.calls==b.budget==3 && b.f_calls==2 && b.jv_calls==1
        @test out.steps==b.warmup+b.calls+8==235
        @test events[225].step==225 && events[225].direct==b.initial_direct
        @test events[226].step==227 && events[226].direct==b.direct
        @test out.checks==events[227:end] && [r.step for r in out.checks]==collect(228:235)
        check_direct(q,b.initial,b.initial_direct)
        row = only(b.history)
        trial = only(row.trials)
        @test trial.valid && trial.calls==3 && trial.alpha==1.
        check_direct(q,trial.metrics,trial.direct)
        check_direct(q,row.metrics,row.direct)
        @test row.previous==LT._modular_newton_merit(b.initial)
        @test trial.merit==LT._modular_newton_merit(trial.metrics)
        prev,test = b.initial_direct,trial.direct
        measured = trial.metrics.I>0 && isfinite(inv(trial.metrics.I))
        ok = measured && (prev.W>1 || test.W<=1) && test.R<prev.R &&
            (test.R<=(1-1.e-4*trial.alpha)*prev.R || test.R<=1)
        @test trial.measurable==measured && row.accepted==trial.accepted==ok
        @test b.accepted==Int(ok) && b.direct==row.direct==(ok ? test : prev)
        @test b.metrics==row.metrics==(ok ? trial.metrics : b.initial)
        @test b.merit==row.merit==LT._modular_newton_merit(b.metrics)
        @test length(saved)==length(out.checks)==8 && last(saved)===out.result
        @test all(i->saved[i].fresh===saved[i+1].used,1:7)
        @test all(i->saved[i].metrics==out.checks[i].metrics,1:8)
        @test all(k->first(saved).metrics[k]==b.direct.metrics[k],keys(b.direct.metrics))
        @test first(out.checks).failures==b.direct.failures
        @test all(r->!isnothing(r.window) && all(c->!isnothing(c.pairs),r.channels),saved)
    end
end

end
