module LinkedModularCellDiagnosticsTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function arc(m2=1/3)
    matrix(x) = fill(ComplexF64(x),1,1,1,1)
    return (;mass=matrix(1.),m1=matrix(0.),m2=matrix(m2))
end

@testset "Различение двух дуг и отрицательного отсчёта" begin
    p = LT._modular_cell_panels([-.5,.5],[7])
    valid,invalid = arc(),arc(-.1)
    values = ones(2,1,1,3)
    for (lo,hi) in ((valid,valid),(valid,invalid),(invalid,valid),(invalid,invalid))
        for v in (1.,-1.,-eps())
            # Первый скаляр и след здесь совпадают. В каждую причину
            # попадает по две тройки, в общий счётчик не более двух.
            values[:,1,1,2] .= v
            old = LT.linked_modular_cell_limits(lo,hi,1.,p,values)
            r = LT.linked_modular_cell_limits(lo,hi,1.,p,values;diagnostics=true)
            @test keys(old)==(:limits,:gap,:invalid)
            @test old==(;r.limits,r.gap,r.invalid)
            flags = (lo===invalid,hi===invalid,v == -1.)
            @test r.invalid==(any(flags) ? 2 : 0)
            for (cause,failed) in zip(r.causes,flags)
                @test cause.count==(failed ? 2 : 0)
                @test isnothing(cause.first)==!failed
                if failed
                    @test cause.first.e==cause.first.k==cause.first.component==1
                end
            end
            if flags[3]
                @test r.causes.values.first.index==2 && r.causes.values.first.value==v
            end
        end
    end
end

marks(xs) = [(;phase=x,spread=.001,score=1. / i) for (i,x) in pairs(xs)]

@testset "Разбивка фона сохраняет перегрузку, пока не выполнены все ограничения" begin
    points = marks([-.24,-.22,-.20])
    p = LT._modular_cell_panels(points;max_nodes=63)
    @test p.orders==[3,7,7,7,7,7,7,7,3]
    x = (p.bounds[4]+p.bounds[5])/2
    i = only(findall(==(x),p.low.nodes))
    values = zeros(2,1,1,length(p.low.nodes))
    values[:,1,1,i] .= 200.
    m = arc()
    r = LT.linked_modular_cell_limits(m,m,1.,p,values;diagnostics=true)
    @test r.invalid==0 && p.low.weights[i]>r.limits[i].cap
    control = LT.linked_modular_cell_reselect(p,points,r;max_nodes=63)
    @test control.report.action===:blocked
    select(plan,cs,stats) = LT.linked_modular_cell_reselect(plan,cs,stats;
        max_nodes=63,split_background=true)
    saved = deepcopy((p,points,r))
    y = select(p,points,r)
    @test saved==(p,points,r)
    q,d = y.plan,y.report
    @test d.action===:split_background && d.panel==4 && d.index==i && d.changed
    @test d.count<=p.max_real && !d.coverage_verified && !q.coverage_verified
    @test length(q.orders)==length(p.orders)+2 && sum(q.orders)+length(q.orders)==64
    @test q.low.nodes==q.high.nodes[q.low_index]
    @test isdisjoint(q.shifted.nodes,[0.;p.low.nodes;q.high.nodes])
    j = only(findall(==(x),q.low.nodes))
    @test max(q.low.weights[j],q.high.weights[q.low_index[j]])<=r.limits[i].cap
    for rule in (q.low,q.high,q.shifted)
        @test all(>(0.),rule.weights) && abs(sum(rule.weights)-1.)<2e-13
    end
    @test LT._modular_reselect_widest(q)<=LT._modular_reselect_widest(p)+32eps()
    for c in points
        gap(a) = max(LT._modular_panel_gap(a.high.nodes,c.phase),
            LT._modular_panel_gap(a.shifted.nodes,c.phase))
        @test gap(q)<=gap(p)+32eps()
    end
    # Две слабые отметки без собственной панели защищают обоих
    # возможных доноров. Третий донор увеличил бы общий просвет.
    more = marks([-.24,-.22,-.20,(p.bounds[2]+p.bounds[3])/2,-.21])
    protected = LT._modular_cell_panels(more;max_nodes=63)
    @test protected.low==p.low && length(protected.omitted)==2
    denied = select(protected,Iterators.Stateful(more),r)
    @test denied.report.action===:blocked && denied.plan.high==p.high
    # Перегрузка на боковом узле фона. Новая тройка панелей
    # асимметрична, однако сама перегруженная фаза остаётся точной.
    shifted = zeros(size(values))
    shifted[:,1,1,i-1] .= 300.
    side = LT.linked_modular_cell_limits(m,m,1.,p,shifted;diagnostics=true)
    trial = select(p,points,side)
    @test trial.report.action===:split_background && trial.report.index==i-1
    @test p.low.nodes[i-1] in trial.plan.low.nodes
    # Нельзя удалить вторую перегруженную фазу либо исправлять
    # узлы при отказе любой из двух дуг.
    values[:,1,1,1] .= 1.e8
    two = LT.linked_modular_cell_limits(m,m,1.,p,values;diagnostics=true)
    @test select(p,points,two).report.action===:blocked
    bad = LT.linked_modular_cell_limits(arc(-.25),m,1.,p,values;diagnostics=true)
    @test select(p,points,bad).report.action===:invalid
    # Обе дуги положительны, но не согласуются по M₂.
    mismatch = LT.linked_modular_cell_limits(arc(.32),m,1.,p,values;diagnostics=true)
    @test mismatch.invalid==0 && mismatch.contour[1:2]==(0.,0.)
    @test mismatch.contour[3] ≈ 1/3-.32 atol=2eps()
    @test select(p,points,mismatch).report.action===:invalid
    @test_throws ArgumentError select(p,points,LT.linked_modular_cell_limits(m,m,1.,p,values))
end
end
