module LinkedModularRadialRuleTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

mean_g(z,a,b) = (log(z-a)-log(z-b))/(b-a)
mean_k(z,q,a,b) = (mean_g(z,a,b)-conj(mean_g(q,a,b)))/(conj(q)-z)

function check_measure(r,a,b,n)
    @test length(r.nodes)==length(r.weights)==n*length(r.panels)
    @test a<r.nodes[1]<r.nodes[end]<b && all(>(0),diff(r.nodes))
    @test all(>(0),r.weights) && abs(sum(r.weights)-1)<=2.e-13
    @test r.check==maximum(p->p.check,r.panels)<=1.e-9
    @test r.poles==reduce(vcat,[p.poles for p in r.panels])
    start = a
    for (j,p) in enumerate(r.panels)
        @test p.lo==start && p.lo<p.hi
        @test p.first==(j-1)*n+1 && p.last==j*n
        @test p.degree==2(n-length(p.poles))-1
        ii = p.first:p.last
        h = p.hi-p.lo
        x = (r.nodes[ii] .- p.lo)./h
        w = r.weights[ii].*((b-a)/h)
        @test 0<x[1]<x[end]<1 && abs(sum(w)-1)<=2.e-13
        @test all(k->abs(sum(w.*x.^k)-1/(k+1))<=1.e-9,0:p.degree)
        start = p.hi
    end
    @test start==b
end

@testset "Полюс на участке 551 и прямой контроль" begin
    a,b = 3.0625,3.73625
    z = 3.198460+.017165im
    # Это аналитический пример в координатах прежнего отказа. О полноте
    # карты полюсов исходной пары 551/516 он ничего не утверждает.
    poles = [z;ComplexF64[1000+j for j in 1:512]]
    r = LT._modular_radial_rule(a,b,poles;order=8,complete=true)
    check_measure(r,a,b,8)
    @test (r.mode,r.reason)==(:rational,:ok) && r.poles==[z]
    @test sum(r.weights./(z .- r.nodes))≈mean_g(z,a,b) rtol=1.e-9
    target = real(mean_k(z,z,a,b))
    @test sum(r.weights./abs2.(z .- r.nodes))≈target rtol=1.e-9
    gl = LT._modular_radial_rule(a,b,poles;order=8,complete=true,method=:gauss)
    check_measure(gl,a,b,8)
    @test (gl.mode,gl.reason)==(:gauss,:requested) && isempty(gl.poles)
    @test abs(sum(gl.weights./abs2.(z .- gl.nodes))/target-1)>1.e-3
end

@testset "Одна мера для близкой пары, обеих инжекций и кратного полюса" begin
    a,b = .03,.42
    z,q = .39+.006im,.39001+.007im
    poles = [z,q]
    r = LT._modular_radial_rule(a,b,reverse(poles);order=8,complete=true)
    check_measure(r,a,b,8)
    @test r.mode===:rational && r.poles==poles
    K = [mean_k(s,t,a,b) for s in poles,t in poles]
    for A in ([2 .2im;-.2im 1],[1 .3-.1im;.3+.1im 3])
        value = zeros(ComplexF64,2,2)
        for (t,w) in zip(r.nodes,r.weights)
            G = Diagonal(inv.(poles .- t))
            value .+= w.*(G*A*G')
        end
        @test value≈K.*A rtol=2.e-9
    end
    repeated = LT._modular_radial_rule(a,b,[z,z];order=8,complete=true)
    @test repeated.mode===:rational && repeated.poles==[z,z]
    F(v) = (atan(v)+v/(1+v^2))/(2imag(z)^3)
    primitive(t) = F((t-real(z))/imag(z))
    target = (primitive(b)-primitive(a))/(b-a)
    @test sum(repeated.weights./abs2.(z .- repeated.nodes).^2)≈target rtol=1.e-9
    edges = [a-.0002+.0005im,b+.001im]
    boundary = LT._modular_radial_rule(a,b,edges;order=8,complete=true)
    @test boundary.mode===:rational && boundary.poles==edges
    for p in edges
        @test sum(boundary.weights./abs2.(p .- boundary.nodes))≈real(mean_k(p,p,a,b)) rtol=1.e-9
    end
end

@testset "Разбиение, вещественный внешний полюс и бюджет" begin
    panel_summary(r) = (;r.mode,r.reason,nodes=length(r.nodes),panels=length(r.panels),
        rational=count(p->!isempty(p.poles),r.panels),r.check)
    # 9540. Отбор повторяют после каждого разбиения. Для восьми широких
    # линий контроль хвостов приводит к панелям, где все полюса уже вне
    # местного эллипса. Составной GL обязан разрешить каждую линию.
    poles = [.1,.15,.2,.25,.75,.8,.85,.9] .+ .04im
    r = LT._modular_radial_rule(0,1,poles;order=8,complete=true)
    @info "Широкие линии после разбиения" rule=panel_summary(r)
    check_measure(r,0.,1.,8)
    @test (r.mode,r.reason)==(:gauss,:no_poles)
    @test length(r.panels)>1 && length(r.nodes)<=256
    @test all(abs(z-p.lo)+abs(z-p.hi)>1.45*(p.hi-p.lo) for z in poles,p in r.panels)
    for z in poles
        @test sum(r.weights./abs2.(z .- r.nodes))≈real(mean_k(z,z,0.,1.)) rtol=2.e-9
    end
    # Внешний вещественный полюс заставляет разделить [0,1] пополам.
    # Узкая линия на стыке должна войти в знаменатели с обеих сторон.
    c = 1.01
    peak = .5+.001im
    mixed = LT._modular_radial_rule(0,1,[peak,c];order=8,complete=true)
    @info "Узкая линия на стыке" rule=panel_summary(mixed)
    check_measure(mixed,0.,1.,8)
    @test (mixed.mode,mixed.reason)==(:rational,:ok)
    @test length(mixed.panels)>1 && length(mixed.nodes)<=256
    @test any(p->p.hi==.5 && p.poles==[peak],mixed.panels)
    @test any(p->p.lo==.5 && p.poles==[peak],mixed.panels)
    @test sum(mixed.weights./abs2.(peak .- mixed.nodes))≈real(mean_k(peak,peak,0.,1.)) rtol=2.e-9
    @test sum(mixed.weights./(c .- mixed.nodes).^2)≈inv(c*(c-1)) rtol=2.e-9
    external = LT._modular_radial_rule(0,1,[c];order=8,complete=true)
    check_measure(external,0.,1.,8)
    @test (external.mode,external.reason)==(:gauss,:no_poles) && length(external.panels)>1
    @test sum(external.weights./(c .- external.nodes).^2)≈inv(c*(c-1)) rtol=2.e-9
    gl = LT._modular_radial_rule(0,1,[];order=8,complete=false,method=:gauss)
    for (p,complete,reason) in ((poles,true,:budget),(poles,false,:incomplete_poles),
            ([.25+eps()*im],true,:resolution),([.5+0im],true,:invalid_poles),
            ([NaN+im],true,:invalid_poles),([.3-.1im],true,:invalid_poles))
        fallback = LT._modular_radial_rule(0,1,p;order=8,complete,max_nodes=8)
        @test (fallback.mode,fallback.reason)==(:direct,reason)
        @test fallback.nodes==gl.nodes && fallback.weights==gl.weights
        @test isempty(fallback.poles) && fallback.panels==gl.panels
    end
    # Левая часть уже может быть принята, но правая требует ещё узлов.
    # Возвращаем ровно одну прямую панель на всём родительском кольце.
    late = LT._modular_radial_rule(0,1,[c];order=8,complete=true,max_nodes=16)
    @test (late.mode,late.reason)==(:direct,:budget) && late.panels==gl.panels
    # Кратность допустима по порядку, но |D|² вблизи пика уходит в ноль
    # при округлении Float64. Нельзя выдавать формулу с потерянной массой.
    failed = LT._modular_radial_rule(0,1,fill(.5+1.e-10im,20);order=32,complete=true)
    @test (failed.mode,failed.reason)==(:direct,:moments) && isempty(failed.poles)
    check_measure(failed,0.,1.,32)
    rule(a,b;kw...) = LT._modular_radial_rule(a,b,poles;complete=true,kw...)
    @test_throws ArgumentError rule(-1,1;order=8)
    @test_throws ArgumentError rule(1,1;order=8)
    @test_throws ArgumentError rule(0,1;order=1)
    @test_throws ArgumentError rule(0,1;order=65)
    @test_throws ArgumentError rule(0,1;order=8,max_nodes=7)
    @test_throws ArgumentError rule(0,1;order=8,method=:unknown)
end
end
