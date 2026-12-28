module LinkedModularDiagonalNewtonTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem(c,shift;id=:M3)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,LT.linked_modular_model(id);
        shift,periods=3,workers=1,max_bytes=2^26,backend=:band,
        la_options=(;cutoff=3.5u"meV",order=16,phase_limit=6.,nangle=8))
end

function initial(q)
    (;nz,ne,nk) = q.op
    n = [.026+.0006i+.003sin(.21*e+.17k) for i in 1:nz,e in 1:ne,k in 1:nk]
    p = [.048+.001k+.002cos(.11*e+.27i) for i in 1:nz,e in 1:ne,k in 1:nk]
    return (;n,p,U=[.006,-.013,.003],mu=.019)
end

@testset "Закрытие Арнольди сохраняет смешанный член двух внешних компонент" begin
    δ = 2.0^-43
    w,f = [0.,0.,1.],[1.,0.,0.]
    D = [0.,-δ/50,1.]
    for σ in (-1,1)
        A = [0. δ 0.; 1. 1. 0.; 0. σ*δ/50 1.]
        B = A-w*D'
        action = v->(B*v,dot(D,v))
        v,g = LT._modular_newton_krylov(action,f,w,0.,3,.03)
        λ = (1+(1+σ)^2)/2500
        @test g.iterations==2
        @test δ*v[2] ≈ 1/(1+λ) rtol=2e-12
        @test g.ratio ≈ sqrt(λ/(1+λ)) rtol=2e-12
        @test g.ratio ≈ hypot(norm(f-B*v),dot(D,v)) rtol=2e-12
        @test g.stop === (σ<0 ? :linear_tolerance : :invariant_space)
        @test get(g,:verified,false)==(σ<0)
        if σ<0
            _,last = LT._modular_newton_krylov(action,f,w,0.,2,.03)
            @test last.stop===:unchecked_closure
        end
    end
end

@testset "Число дополняет исходные строки в пространстве Крылова" begin
    # У B ровно одна нулевая мода. Первая строка заведомо несовместна.
    # Окаймлённая система сама по себе может дать ложный нуль.
    B = Diagonal([0.,2.,3.])
    d = [1.,.3,-.2]
    w = [1.,0.,0.]
    f,c = [.3,1.,1.5],.42
    count = Ref(0)
    function action(v)
        count[] += 1
        return B*v,dot(d,v)
    end
    step,r = LT._modular_newton_krylov(action,f,w,c,3,1e-12)
    expected = [Matrix(B);d'] \ [f;c]
    wrong = (B+w*d') \ (f+c*w)
    @test step≈expected rtol=2e-12
    @test count[]==r.iterations==3
    @test norm(step-wrong)>.1
    @test r.raw≈norm(f-B*step) rtol=2e-12
    @test r.number≈c-dot(d,step) atol=2e-12
    @test r.bordered≈norm(f+c*w-(B+w*d')*step) rtol=2e-12
    @test r.base==hypot(norm(f),c)
    @test r.ratio≈hypot(r.raw,r.number)/r.base
    @test r.ratio>0

    # Одна итерация. У w есть компонента вне двух векторов Арнольди.
    z,h = LT._modular_newton_krylov(action,f,w,c,1,1e-12)
    b = f+c*w
    coefficient = (dot(B*b,f)+dot(d,b)*c)/(norm(B*b)^2+dot(d,b)^2)
    @test z≈coefficient*b rtol=2e-12
    @test h.raw≈norm(f-B*z) rtol=2e-12
    @test h.number≈c-dot(d,z) atol=2e-12
    @test h.iterations==1
    # Окаймление зануляет правую часть, но число и первая строка
    # остаются неверны. Действие якобиана здесь не должно запускаться.
    before = count[]
    z,h = LT._modular_newton_krylov(action,-c*w,w,c,3,1e-12)
    @test isnothing(z) && h.stop===:border_cancelled
    @test h.raw>0 && h.number==c && count[]==before
    @test h.base==hypot(h.raw,h.number)
end

@testset "Нормировка направления и физическая мера на реальных ядрах" begin
    c = joint_grid()
    for shift in (-3,3)
        q = problem(c,shift)
        x = initial(q)
        y,m = LT._modular_damped(q,x,x.n)
        w = LT._modular_newton_border(x,m.I)
        @test iszero(w.n+w.p) && iszero(w.U)
        @test LT._modular_diagonal_tangent(q,x,w).I≈1. rtol=2e-11
        metric = LT._modular_newton_metric(q,x,y)
        encoded = LT._modular_newton_pack(metric,w)
        decoded = LT._modular_newton_unpack(metric,encoded)
        for k in (:n,:p,:U)
            @test decoded[k]≈w[k] rtol=2e-15
        end
        (;nz,ne,nk,wk,widths,step) = q.op
        scale = metric.scales
        weight = q.units.spin*step/(2π)
        pairs = sum(weight*wk[k]*(sum(abs2,x.n[:,:,k])/scale.n^2+
            sum(abs2,x.p[:,:,k])/scale.p^2) for k in 1:nk)
        potential = dot(widths,x.U.^2)/(sum(widths)*scale.U^2)
        @test sum(abs2,LT._modular_newton_pack(metric,x))≈pairs+potential rtol=2e-13

        # Сокращение шага устраняет необходимость обрезки знака.
        v = (;n=-2x.n,p=zero(x.p),U=zero(x.U))
        a,full = LT._modular_newton_trial(x,v,1.)
        b,half = LT._modular_newton_trial(x,v,.25)
        @test iszero(a.n) && full.clipped==ne*nk
        @test full.clip_max==maximum(x.n) && full.clip_relative==1.
        @test full.amount≈norm(x.n)
        @test b.n==.5x.n && half.clipped==0 && iszero(half.clip_max)
        @test a.p==b.p==x.p && a.mu==b.mu==x.mu
    end
end

@testset "Полевое направление, прямой контроль, остановка и цена" begin
    c = joint_grid()
    solve = LT._modular_diagonal_newton
    for (shift,id) in ((3,:M3),(-3,:M4),(4,:M5))
        q = problem(c,shift;id)
        x = initial(q)
        saved = deepcopy(x)
        rows = NamedTuple[]
        out = solve(q,x;budget=12,outer=2,krylov=3,backtracks=3,
            linear_rtol=.01,observe=row->push!(rows,row))
        @test x==saved && out.state.mu==x.mu
        @test out.history==rows && !isempty(rows)
        @test out.status in (:prepared,:outer_limit,:budget,:line_search_failed)
        @test out.calls==out.f_calls+out.jv_calls<=12
        @test out.jv_calls==sum(row->row.gmres.iterations+get(row.gmres,:verified,false),rows)
        @test out.f_calls==1+sum(row->length(row.trials),rows)
        @test out.accepted==count(row->row.accepted,rows)
        @test out.merit<=LT._modular_newton_merit(out.initial)
        @test all(>=(0),out.state.n) && all(>=(0),out.state.p)
        @test !isempty(out.reason)
        for row in rows
            @test row.calls==row.f_calls+row.jv_calls<=out.calls
            @test row.accepted==(row.merit<row.previous)
            @test row.gmres.iterations<=3
            @test !isempty(row.trials)
            @test row.clip_max==maximum(t->t.clip_max,row.trials)
            for (j,t) in enumerate(row.trials)
                @test t.alpha==2.0^(1-j)
                @test t.clip_max>=0 && t.amount>=0
                t.valid || continue
                @test t.merit==LT._modular_newton_merit(t.metrics)
                @test t.merit>=abs(1-t.metrics.I)
                @test t.measurable==(t.metrics.I>0 && isfinite(inv(t.metrics.I)))
                @test !t.accepted || t.measurable
                t.accepted && @test t.merit<row.previous
            end
        end
        # Невязки относятся к возвращённому входу, не к F от него.
        _,m = LT._modular_damped(q,out.state,out.state.n)
        @test m==out.metrics
        @test m.I>0 && isfinite(inv(m.I))
        @test out.merit==LT._modular_newton_merit(m)
        if iszero(out.accepted)
            @test out.state===x
        end
    end
end

@testset "Без неучтённой пробы и без общей поправки несвязанным группам" begin
    c = joint_grid()
    q = problem(c,3)
    x = initial(q)
    solve = LT._modular_diagonal_newton
    for budget in (1,2)
        out = solve(q,x;budget)
        @test out.state===x && out.status===:budget
        @test out.f_calls==out.calls==1 && out.jv_calls==0
        @test isempty(out.history) && out.initial==out.metrics
    end
    out = solve(q,x;budget=3,krylov=32)
    @test out.f_calls==2 && out.jv_calls==1 && out.calls==3
    no_charge = (;x...,n=zero(x.n))
    out = solve(q,no_charge;budget=6)
    @test out.state===no_charge && out.status===:zero_number && out.calls==1
    @test_throws ArgumentError solve(problem(c,0),x)
    @test_throws ArgumentError solve(problem(c,4),x)
    @test_throws ArgumentError solve(problem(c,3;id=:M9),x)
    @test_throws ArgumentError solve((;q...,max_bytes=100),x)
    @test_throws ArgumentError solve(q,(;x...,n=-x.n))
    for options in ((;budget=0),(;budget=1043),(;outer=0),(;krylov=0),
            (;linear_rtol=1.),(;linear_rtol=NaN),(;backtracks=-1))
        @test_throws ArgumentError solve(q,x;options...)
    end
end

# Делаем запас числа 10% на входе. Одновременно меняем физическое
# легирование и профиль для Пуассона. В M5 ядра не зависят от примесей.
function transfer_case()
    c = joint_grid()
    q = problem(c,-4;id=:M5)
    x = initial(q)
    _,m = LT._modular_damped(q,x,x.n)
    target = .9*m.I*q.units.target_dimless
    donor = target/(c.phys.f_ion*c.s.L₀_m^2)*u"m^-2"
    phys = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(c.phys,k)
        for k in fieldnames(PhysicalParameters))...)
    profiles = build_profiles(phys,c.n,c.s,c.g)
    return problem((;c...,phys,profiles),-4;id=:M5),LT._modular_expand(x)
end

@testset "Разогрев и Ньютон с общим бюджетом до полной свободной серии" begin
    q,x = transfer_case()
    saved = deepcopy(x)
    # Малое смешивание удерживает этот короткий тест вдали от корня
    # и исключает исчерпание ёмкости узкого окна при разогреве.
    opts = (;accelerator=:diagonal,blend=1e-8,free=2,check_pairs=true)
    run = LT.linked_modular_iterate
    short = run(q,x;opts...,prepare=:transfer_newton,steps=2)
    old = run(q,x;opts...,prepare=:transfer,steps=2)
    @test !hasproperty(old,:newton)
    @test short.preparation==old.preparation && short.checks==old.checks
    @test short.result.used==old.result.used && short.steps==old.steps==4
    a = short.newton
    @test a.status===:warmup_only && a.warmup==2 && iszero(a.budget)
    @test a.calls==a.f_calls==a.jv_calls==a.accepted==0 && isempty(a.history)
    @test a.initial==a.metrics==last(short.preparation).metrics

    events,free = NamedTuple[],NamedTuple[]
    r = run(q,x;opts...,prepare=:transfer_newton,steps=227,
        observe=row->push!(events,row),save_step=(i,step)->push!(free,(;i,step)))
    b = r.newton
    @test x==saved
    @test b.warmup==length(r.preparation)==224
    @test r.preparation==events[1:224] && all(v->v.mode===:transfer,r.preparation)
    @test b.outer==32 && b.krylov==128 && b.linear_rtol==.03 && b.backtracks==12
    @test b.calls==b.budget==3 && b.f_calls==2 && b.jv_calls==1
    @test b.status in (:budget,:prepared) && !isempty(b.reason)
    @test b.merit==LT._modular_newton_merit(b.metrics)
    @test b.merit<=LT._modular_newton_merit(b.initial)
    row = only(b.history)
    @test row.outer==1 && row.step==b.warmup+row.calls==227
    @test row.gmres.iterations==b.jv_calls
    @test row.gmres.ratio≈hypot(row.gmres.raw,row.gmres.number)/row.gmres.base
    @test only(row.trials).calls==3 && row.accepted==(b.accepted==1)
    @test events[225].mode===events[226].mode===:newton
    @test events[225].outer==0 && events[225].step==225 && events[225].metrics==b.initial
    @test events[226].outer==1 && events[226].step==227 && events[226].metrics==b.metrics
    @test r.steps==229 && r.checks==events[227:end]
    @test [v.step for v in r.checks]==[228,229]
    @test [v.i for v in free]==[1,2]
    @test free[1].step.fresh===free[2].step.used && free[2].step===r.result
    @test all(v->v.mode===:free && v.mu==x.mu,r.checks)
    @test all(v->!isnothing(v.step.window) && hasproperty(v.step.metrics,:psd),free)
    # Настоящий полный шаг на принятом состоянии воспроизводит
    # последние сырые показания, включая I до любых поправок.
    for k in keys(b.metrics)
        @test r.checks[1].metrics[k]≈b.metrics[k] rtol=2e-8 atol=1e-11
    end

    # Остаток в одно F не допускает скрытого Jv. Пропуск по готовности
    # не тратит даже это F независимо от оставшегося бюджета.
    z = LT._modular_compact(q,free[1].step.used)
    empty!(events)
    y,t = LT._modular_after_transfer(q,z,r.preparation,225,v->push!(events,v))
    @test y===z && t.status in (:budget,:prepared)
    @test t.calls==t.f_calls==1 && t.jv_calls==0 && isempty(t.history)
    @test only(events).step==225 && t.initial==t.metrics==b.metrics
    ready = (;I=1.,after=1.,amount=0.,extension=0.,wn=1.e-11,wp=0.,width=0.,dU=0.,rP=0.,mean=0.)
    y,t = LT._modular_after_transfer(q,z,[(;metrics=ready)],1049,error)
    @test y===z && t.status===:warmup_ready && t.budget==1048
    @test t.calls==t.f_calls==t.jv_calls==t.accepted==0 && isempty(t.history)
    @test t.initial==t.metrics==ready && t.merit==1e-11
end

@testset "Проверка памяти, модели, связности и обеих кинетик до разогрева" begin
    c = joint_grid()
    q = problem(c,4;id=:M5)
    x = LT._modular_expand(initial(q))
    (;nz,ne,nk) = q.op
    D = 2nz*ne*nk+nz
    bytes = LT._modular_transfer_newton_bytes
    @test bytes(nz,ne,nk,224)==0
    for (steps,k) in ((225,0),(226,0),(227,1),(354,128),(1049,128))
        @test bytes(nz,ne,nk,steps)==8D*(k+16)+8(k+2)*(6k+16)
    end
    @test_throws ArgumentError bytes(typemax(Int),ne,nk,1042)
    observations = NamedTuple[]
    function run(p,y;steps=1042,accelerator=:diagonal)
        return LT.linked_modular_iterate(p,y;prepare=:transfer_newton,accelerator,steps,
            free=8,observe=row->push!(observations,row))
    end
    peak = q.storage.required_bytes+bytes(nz,ne,nk,1042)
    @test_throws ArgumentError run((;q...,max_bytes=peak-1),x)
    @test_throws ArgumentError run(q,x;steps=1043)
    @test_throws ArgumentError run(q,x;steps=0)
    @test_throws ArgumentError run(q,x;accelerator=:none)
    @test_throws ArgumentError run(problem(c,0;id=:M5),x)
    @test_throws ArgumentError run(problem(c,3;id=:M4),x)
    @test_throws ArgumentError run(problem(c,4;id=:M9),x)
    @test_throws ArgumentError run(q,(;x...,n=zero(x.n)))
    @test_throws ArgumentError run(q,(;x...,p=zero(x.p)))
    @test_throws ArgumentError run(q,(;x...,p=-x.p))
    # Формально есть шаг LA в одну ячейку, но его матричный элемент
    # отключён. Фактически остались разные классы по модулю поля.
    separated = (;q...,op=deepcopy(q.op))
    for t in separated.op.terms
        fill!(t.covariance,0.)
    end
    @test separated.groups.groups==1
    @test_throws ArgumentError run(separated,x;steps=1)
    @test isempty(observations)
    for err in (InterruptException(),OutOfMemoryError(),BoundsError(),
            CompositeException(Any[DomainError(1),InterruptException()]))
        @test !LT._modular_newton_numerical(err)
    end
end
end
