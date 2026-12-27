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
    @test r.ratio≈hypot(r.raw,r.number)/hypot(norm(f),c)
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
        @test out.jv_calls==sum(row->row.gmres.iterations,rows)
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
end
