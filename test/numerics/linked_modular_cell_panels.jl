module LinkedModularCellPanelsTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

candidate(phase,spread,score) = (;phase,spread,score)
lorentz(t,p,g) = (g/π)/((t-p)^2+g^2)
mass(p,g) = (atan((.5-p)/g)+atan((.5+p)/g))/π
integral(r,p,g) = dot(r.weights,lorentz.(r.nodes,p,g))

function check_panels(panel,level)
    (;low,high,shifted,orders,bounds) = panel
    @test !panel.coverage_verified
    @test length(bounds)==length(orders)+1
    @test first(bounds)==-.5 && last(bounds)==.5 && all(>(0),diff(bounds))
    @test low.nodes==high.nodes[panel.low_index]
    @test isdisjoint(shifted.nodes,high.nodes)
    @test length(high.nodes)==sum(orders)<1<<level
    @test length(shifted.nodes)==sum(orders.+1)<=1<<level
    @test panel.count==length(unique([0.;low.nodes;high.nodes;shifted.nodes]))
    @test panel.max_real==1+sum(count(!iszero,r.nodes) for r in (low,high,shifted))
    @test panel.max_real<=1+sum((1<<(j+1))-2 for j in 2:level)
    for (r,counts) in ((low,(orders.-1).÷2),(high,orders),(shifted,orders.+1))
        @test all(>(0.),r.weights) && all(>(0.),diff(r.nodes))
        @test abs(sum(r.weights)-1.)<=2.e-13
        start = 0
        for (i,n) in pairs(counts)
            a,b = bounds[i],bounds[i+1]
            ix = start+1:start+n
            x,w = r.nodes[ix],r.weights[ix]
            @test a<first(x)<=last(x)<b
            @test sum(w)≈b-a rtol=2.e-13
            @test abs(dot(x,w)-(b-a)*(a+b)/2)<=2.e-13*(b-a)
            if n>1
                @test abs(dot(w,x.^2)-(b-a)*(a^2+a*b+b^2)/3)<=2.e-13*(b-a)
            end
            start += n
        end
        @test start==length(r.nodes)==length(r.weights)
    end
end

@testset "Одна панель совпадает с исходной мерой" for level in (2,5,6,8)
    n = (1<<level)-1
    r = LT._modular_cell_panels([-.5,.5],[n];max_nodes=n)
    check_panels(r,level)
    @test r.low==LT._modular_cell_fejer(level-1)
    @test r.high==LT._modular_cell_fejer(level)
    @test r.shifted==LT._modular_cell_shifted(level)
end

@testset "Разные порядки и аналитическая масса линии" begin
    r = LT._modular_cell_panels([-.5,-.05,.05,.5],[79,95,79])
    check_panels(r,8)
    p,g = 0.,.0125
    @test integral(r.low,p,g)≈mass(p,g) atol=1.e-4
    @test integral(r.high,p,g)≈mass(p,g) atol=1.e-8
    @test integral(r.shifted,p,g)≈mass(p,g) atol=1.e-8
end

@testset "Неразрешённая линия в исходном центре" begin
    p,g = 0.,2.e-4
    exact = mass(p,g)
    @test integral(LT._modular_cell_fejer(8),p,g)>exact+1
    for max_nodes in (31,63,255)
        r = LT._modular_cell_panels([candidate(p,g,1.)];max_nodes)
        @test r.reason===:planned && isempty(r.unresolved)
        if max_nodes==255
            # Проверка выигрыша разрешения на скалярной линии. Ошибку
            # хвостов здесь не принимаем за допуск физического шага.
            @test abs(integral(r.high,p,g)-exact)<.05
            @test abs(integral(r.shifted,p,g)-exact)<.05
        end
    end
end

# Промежутки вокруг заданной фазы с учётом попадания в сам узел.
function step_near(nodes,p)
    z = [-.5;nodes;.5]
    return maximum(b-a for (a,b) in zip(z,z[2:end]) if a<=p<=b)
end

@testset "Общие отметки разных ячеек и колец" begin
    positions = [-.35,-.2,-.08,.04,.18,.32]
    for (level,number) in ((5,1),(6,3),(7,4),(8,6))
        max_nodes = (1<<level)-1
        base = LT._modular_cell_fejer(level)
        input = [(;phase=p,spread=.04,score=1/i,e=i,k=mod1(i,2),kind=:line)
            for (i,p) in pairs(positions[1:number])]
        r = LT._modular_cell_panels(input;max_nodes)
        check_panels(r,level)
        @test r.reason===:planned && isempty(r.omitted) && isempty(r.unresolved)
        @test sort(r.chosen)==collect(eachindex(input))
        for p in [-.5;positions[1:number];.5]
            @test 2step_near(r.high.nodes,p)<=step_near(base.nodes,p)
        end
        # Повторный партнёр со сдвигом на целое число ячеек занимает
        # ту же фазу и не получает второй независимый бюджет.
        partners = [(;c...,e=c.e+4,k=3-c.k) for c in reverse(input)]
        repeated = LT._modular_cell_panels([partners;input];max_nodes)
        @test length(repeated.chosen)==number && isempty(repeated.unresolved)
        @test repeated.bounds==r.bounds && repeated.orders==r.orders
        @test repeated.high==r.high && repeated.low==r.low && repeated.shifted==r.shifted
        replay = LT._modular_cell_panels(r.bounds,r.orders;max_nodes)
        @test replay.high==r.high && replay.shifted==r.shifted
    end
end

@testset "Край, округление и нехватка опоры" begin
    edge = prevfloat(.5)
    c = [candidate(-edge,1.e-12,3.),candidate(edge,1.e-12,2.)]
    r = LT._modular_cell_panels(c)
    check_panels(r,8)
    @test length(r.chosen)==2 && isempty(r.unresolved)
    for a in (r.high,r.shifted)
        @test 0<first(a.nodes)+.5<1.e-12 && 0<.5-last(a.nodes)<1.e-12
    end
    tiny = LT._modular_cell_panels([candidate(edge,1.e-17,1.)])
    @test tiny.unresolved==[1] && tiny.reason===:resolution
    p = [candidate(.3,1.e-10,1.),candidate(-.15,.03,2.)]
    limited = LT._modular_cell_panels(p;max_nodes=31)
    @test limited.chosen==[2] && limited.omitted==[1]
    @test limited.reason===:budget && 1 in limited.unresolved
    @test LT._modular_cell_panels(p;max_nodes=7).unresolved==[1,2]
    @test LT._modular_cell_panels(NamedTuple[]).reason===:no_candidates
end

@testset "Пропущенная линия между узлами и на стыке" begin
    r = LT._modular_cell_panels([candidate(-.12,.01,1.)];max_nodes=63)
    nodes = sort(unique([-.5;0.;r.high.nodes;r.shifted.nodes;.5]))
    i = argmax(diff(nodes))
    # Даже с прямым центром, вложенным и сдвинутым контролями все
    # ответы малы. Независимый интеграл видит практически единичную массу.
    for p in ((nodes[i]+nodes[i+1])/2,r.bounds[3])
        distance = minimum(abs,nodes .- p)
        @test distance>0
        g = eps(Float64)*distance^2
        @test mass(p,g)>1-1.e-12 && lorentz(0.,p,g)<1.e-12
        @test all(a->integral(a,p,g)<1.e-12,(r.high,r.low,r.shifted))
        @test !r.coverage_verified
    end
end

# Полюс p=1/2+δ. У правой грани вычитаем смещение δ, сохраняя u
# без сложения с 1/2. Дуга содержит только сумму обеих полуширин.
function arc(order,δ,n,p)
    gl = LT.gauss_rule(order)
    moments = zeros(3)
    edge = height = 0.
    for (i,t) in pairs(gl.nodes)
        u,w = LT._modular_cell_guard_arc(t,gl.weights[i],1.)
        left = inv(u-1-δ+im*(n+p))
        right = inv(-conj(u)-δ+im*(n+p))
        for j in 0:2
            moments[j+1] -= 2imag(w*(2u-1)^j*left+conj(w)*(1-2conj(u))^j*right)
        end
        if i==1
            height = imag(u)
            edge = -height*imag(right)
        end
    end
    return (;moments,edge,height)
end

@testset "На общей грани дуги не различают сторону и заполнение" begin
    δ,g = 2.0^(-51),2.0^(-73)
    @test mass(.5-δ,g)-mass(.5+δ,g)>.999999
    for order in (12,24)
        inside = arc(order,-δ,g,0.)
        outside = arc(order,δ,g,0.)
        empty = arc(order,-δ,0.,g)
        # При переносе всей линии из L в P спектральные наблюдения
        # совпадают точно, хотя занятая масса меняется почти на единицу.
        @test inside==empty
        @test maximum(abs,inside.moments-outside.moments)<1.e-5
        @test abs(first(inside.moments)-.5)<4.e-6
        @test min(inside.edge,outside.edge)>.99
        r = LT._modular_cell_panels([candidate(prevfloat(.5),inside.height,1.)])
        @test all(a->integral(a,.5-δ,g)<1.e-10,(r.low,r.high,r.shifted))
        @test !r.coverage_verified
    end
end

@testset "Невозможные панели" begin
    for (b,o) in (([-.5,.4],[7]),([-.5,0.,0.,.5],[7,7,7]),([-.5,.5],[5]),
            ([-.5,.5],[3,7]),([-.5,prevfloat(.5),.5],[7,7]))
        @test_throws ArgumentError LT._modular_cell_panels(b,o)
    end
    @test_throws ArgumentError LT._modular_cell_panels([-.5,0.,.5],[15,19];max_nodes=31)
    for c in (candidate(.51,.01,1.),candidate(.1,0.,1.),candidate(-.3,.01,Inf))
        @test_throws ArgumentError LT._modular_cell_panels([c])
    end
end

end
