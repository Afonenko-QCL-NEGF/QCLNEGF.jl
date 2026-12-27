module LinkedModularCellReselectTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Аналитические моменты по t=2φ на [−1,1]. Плотность в пилоте
# относится к dφ и содержит якобиан 2 до умножения на вес.
function arc(a,b,d)
    matrix(x) = fill(ComplexF64(x),1,1,1,1)
    return (;mass=matrix(a),m1=matrix(b),m2=matrix(d),edge=zeros(1,1),edge_height=2.0^-30)
end

function pilot(p,m,density)
    values = zeros(2,1,1,length(p.low.nodes))
    for (j,x) in pairs(p.low.nodes)
        values[:,1,1,j] .= density(x)
    end
    return LT.linked_modular_cell_limits(m,m,1.,p,values)
end

function line(γ,max_nodes)
    a = 2atan(1/γ)/π
    m = arc(a,0.,2γ/π-γ^2*a)
    q = (;op=(;nz=1,ne=1,nk=1,step=1.))
    control = (;low=m,high=m,guard=(;scale=1.,))
    candidates = LT._modular_cell_candidates(q,control).candidates
    p = LT._modular_cell_panels(candidates;max_nodes)
    density(x) = 2γ/π/((2x)^2+γ^2)
    result = pilot(p,m,density)
    # Отложенное сравнение с точным интегралом не участвует в выборе.
    errors(plan) = map(r->abs(dot(density.(r.nodes),r.weights)-a),(plan.low,plan.high,plan.shifted))
    return (;p,candidates,result,errors)
end

function select(p,c,r,max_nodes)
    saved = deepcopy((p,c,r))
    y = LT.linked_modular_cell_reselect(p,c,r;max_nodes)
    @test isequal(saved,(p,c,r))
    t,d = y.plan,y.report
    @test t==LT._modular_cell_panels(d.bounds,d.orders;max_nodes)
    @test d.distinct==length(unique([0.;t.high.nodes;t.shifted.nodes]))==t.count
    @test d.count==d.distinct+count(!iszero,p.low.nodes)==p.max_real
    @test length(t.orders)==length(p.orders) && length(t.high.nodes)==length(p.high.nodes)
    @test t.low.nodes==t.high.nodes[t.low_index]
    @test isdisjoint(t.shifted.nodes,[0.;p.low.nodes;t.high.nodes])
    for a in (t.low,t.high,t.shifted)
        @test all(>(0.),diff(a.nodes)) && -.5<first(a.nodes)<last(a.nodes)<.5
        @test all(>(0.),a.weights) && abs(sum(a.weights)-1.)<2.e-13
        @test abs(dot(a.nodes,a.weights))<2.e-13
    end
    @test !d.coverage_verified && !t.coverage_verified
    @test d.changed==(d.action in (:shrink,:redistribute))
    @test d.changed==(t.bounds!=p.bounds || t.orders!=p.orders)
    if d.action!==:shrink
        @test d.panel==d.index==d.halves==0 && t.bounds==p.bounds
    end
    if d.action!==:redistribute
        @test d.donor==d.receiver==0 && t.orders==p.orders
    end
    return y
end

@testset "Захваченная линия и цена окончательной меры" begin
    (;p,candidates,result,errors) = line(.001,63)
    @test iszero(result.invalid) && !result.gap.flag
    y = select(p,candidates,result,63)
    t,d = y.plan,y.report
    @test d.action===:shrink && d.panel==5 && d.index==12 && d.halves==1
    @test d.count==141 && d.distinct==119
    @test p.low.nodes[d.index]==t.low.nodes[d.index]==0.
    @test t.bounds[5:6]==p.bounds[5:6]./2
    cap = result.limits[d.index].cap
    @test p.low.weights[d.index]>cap>p.high.weights[p.low_index[d.index]]
    @test max(t.low.weights[d.index],t.high.weights[t.low_index[d.index]])<=cap
    before,after = errors(p),errors(t)
    @test all(after .< before)
    @test .27<before[2]<.28 && .017<after[2]<.018
    # Замена shifted старым пилотом недопустима даже вне итоговой опоры.
    x = first(setdiff(p.low.nodes,t.high.nodes))
    bad = deepcopy(t)
    bad.shifted.nodes[searchsortedfirst(bad.shifted.nodes,x)] = x
    @test !LT._modular_reselect_safe(bad,p,result.limits,candidates,63)

    # Узкое правило N=32 дало бы ложное согласие при общей ошибке.
    small = line(.001,31)
    blocked = select(small.p,small.candidates,small.result,31)
    @test blocked.report.action===:blocked && blocked.report.count==69
    bounds = copy(small.p.bounds)
    bounds[3:4] ./= 16
    unsafe = LT._modular_cell_panels(bounds,small.p.orders;max_nodes=31)
    @test LT._modular_reselect_widest(unsafe)>LT._modular_reselect_widest(small.p)
    _,high,shifted = small.errors(unsafe)
    @test min(high,shifted)>.1 && abs(high-shifted)<5.e-5
    for (γ,n) in ((1.,31),(1.,63),(.001,127),(.001,255))
        a = line(γ,n)
        z = select(a.p,a.candidates,a.result,n)
        @test z.report.action===:kept && a.errors(a.p)==a.errors(z.plan)
        if γ==.001
            @test a.errors(z.plan)[2]>.003
        end
    end
end

function marks(xs)
    return [(;phase=x,spread=.001,score=1. / i,e=1,k=1,kind=:line) for (i,x) in pairs(xs)]
end

@testset "Просвет старшего правила и защита всех оставленных отметок" begin
    # Атом в промежутке high не попал в пилот. Две выделенные области
    # защищены. Можно отдать четыре узла короткого фона между ними.
    m = arc(1.,.2,.04)
    c = marks([-.24,-.22])
    p = LT._modular_cell_panels(c;max_nodes=63)
    r = pilot(p,m,x->0.)
    @test r.gap.flag && r.gap.phase==.1 && r.gap.lower>0
    y = select(p,c,r,63)
    @test y.report.action===:redistribute && (y.report.donor,y.report.receiver)==(4,6)
    @test y.plan.orders==[3,7,7,3,7,27,3]
    gap(a) = LT._modular_panel_gap(a.high.nodes,r.gap.phase)
    @test gap(y.plan)<gap(p)
    # В пределах одной и той же исходной сетки слабые отметки без
    # отдельных панелей запрещают сначала первого донора, затем всех.
    xs = [-.24,-.22,-.1,-.37,-.23,-.16]
    for (n,donor) in ((3,2),(4,4),(6,0))
        c = marks(xs[1:n])
        p = LT._modular_cell_panels(c;max_nodes=63)
        r = pilot(p,m,x->0.)
        @test length(p.omitted)==n-3
        d = select(p,c,r,63).report
        @test d.donor==donor && d.action===(iszero(donor) ? :blocked : :redistribute)
        if n==6
            stream = Iterators.Stateful(c)
            @test LT.linked_modular_cell_reselect(p,stream,r;max_nodes=63).report==d
        end
    end
    # У ровного фона и у некоторых неразрешённых линий одни и те же
    # три момента. Дефицит M₀ сам по себе не задаёт места для сгущения.
    c = marks(Float64[])
    p = LT._modular_cell_panels(c;max_nodes=31)
    r = pilot(p,arc(1.,0.,1/3),x->.1)
    @test !r.gap.flag && select(p,c,r,31).report.action===:kept
    @test select(p,c,pilot(p,m,x->0.),31).report.action===:blocked
end

@testset "Недостоверные моменты, ограничение веса и несогласованные входы" begin
    (;p,candidates,result) = line(.001,63)
    # Недопустимая вторая дуга важнее сигнала в захваченном узле.
    bad = pilot(p,arc(1.,0.,-.25),x->0.)
    @test bad.invalid>0 && select(p,candidates,bad,63).report.action===:invalid
    @test select(p,candidates,(;result...,invalid=1),63).report.action===:invalid
    i = only(findall(iszero,p.low.nodes))
    function replace_cap(r,i,cap)
        limits = copy(r.limits)
        limits[i] = (;limits[i]...,cap)
        return (;r...,limits)
    end
    near = replace_cap(result,i,prevfloat(p.low.weights[i]))
    @test select(p,candidates,near,63).report.action===:kept
    # Краевой узел не является центром выделенной панели. Нельзя
    # исправить его вес произвольной подгонкой или потерей самого узла.
    outer = replace_cap(near,1,p.low.weights[1]/2)
    @test select(p,candidates,outer,63).report.action===:blocked
    # Вторая перегрузка вне центра не позволяет замаскировать её
    # сужением, даже если наибольшее превышение удалось устранить.
    two = replace_cap(result,1,prevfloat(p.low.weights[1]*(1-1.e-6)))
    @test select(p,candidates,two,63).report.action===:blocked
    @test select(p,candidates,replace_cap(result,i,0.),63).report.action===:blocked
    run(r) = LT.linked_modular_cell_reselect(p,candidates,r;max_nodes=63)
    for cap in (-1.,NaN,Inf,1.1)
        @test_throws ArgumentError run(replace_cap(result,i,cap))
    end
    @test_throws ArgumentError run((;result...,invalid=-1))
    @test_throws DimensionMismatch run((;result...,limits=result.limits[2:end]))
    @test_throws ArgumentError run((;result...,gap=(;result.gap...,left=-.5)))
    @test_throws ArgumentError run((;result...,gap=(;result.gap...,flag=true)))
    stale = deepcopy(p)
    stale.low_index[1] += 1
    @test_throws ArgumentError LT.linked_modular_cell_reselect(stale,candidates,result;max_nodes=63)
    @test_throws ArgumentError LT.linked_modular_cell_reselect(p,candidates[1:1],result;max_nodes=63)
    @test_throws ArgumentError LT.linked_modular_cell_reselect(p,candidates,result;max_nodes=62)
end
end
