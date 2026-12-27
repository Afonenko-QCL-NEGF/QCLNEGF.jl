module LinkedModularCellSupportTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

const plan = LT.linked_modular_cell_support_plan
const support = LT.linked_modular_cell_support
const simple = (;nodes=[-.25,0.,.25],weights=[.25,.5,.25])
atom(t,m=1.) = (;mass=m,m1=t*m,m2=t^2*m)

# Независимые интегралы γ/[π((t-c)²+γ²)] по t от −1 до 1.
function line(c,g)
    mass = (atan(1-c,g)+atan(1+c,g))/π
    d = g/(2π)*log(((1-c)^2+g^2)/((1+c)^2+g^2))
    return (;mass,m1=c*mass+d,m2=(c^2-g^2)*mass+2c*d+2g/π)
end
response(t,c,g) = 2g/(π*((t-c)^2+g^2))

@testset "Промежутки внутри ячейки и около обеих граней" begin
    p = plan(simple)
    for (j,t) in enumerate((-.75,-.25,.25,.75))
        a = atom(t,2.)
        r = support(a,a,p,zeros(3);scale=2.,component=7)
        @test r.valid && !r.coverage_verified && iszero(r.arc_difference)
        @test r.gap.flag && r.mass.flag && r.mass.side===:above
        @test r.gap.component==r.mass.component==7
        @test r.gap.left==-.5+(j-1)/4 && r.gap.right==-.5+j/4
        @test r.gap.value==1/16
        @test 1-1.e-10<r.gap.lower<=1. && 1-1.e-10<r.mass.lower<=1.
        @test r==support(a,a,p,(;minimum=0.,maximum=0.);scale=2.,component=7)
    end
    # У атома на самой грани S=0. Нужен прежний контроль двух сторон.
    for t in (-1.,-.5,0.,.5,1.)
        a = atom(t)
        r = support(a,a,p,zeros(3))
        @test r.valid && !r.gap.flag && iszero(r.gap.lower)
        @test r.mass.flag && r.mass.side===:above
    end
    z = atom(0.,0.)
    r = support(z,z,p,zeros(3))
    @test r.valid && !r.gap.flag && !r.mass.flag && r.mass.side===:none
    a = atom(.25)
    idx = [2,3,1]
    permuted = plan((;nodes=simple.nodes[idx],weights=simple.weights[idx]))
    f = [.2,.4,.3]
    @test support(a,a,p,f)==support(a,a,permuted,f[idx])
    # Меняется только отклик. План не должен удерживать прежние экстремумы.
    @test support(a,a,p,f).mass.flag
    f[2] = 2.
    @test !support(a,a,p,f).mass.flag
    b = (;mass=1.,m1=.25,m2=.125)
    # Одна дуга согласуется с дискретной опорой. Разногласие подавляет отметку.
    d = support(b,a,p,ones(3))
    @test d.valid && d.gap.value>0 && d.gap.uncertainty>d.gap.value && !d.gap.flag
    @test d.arc_difference==1/16 && !d.mass.flag
    @test !support(atom(0.,.99),atom(0.),p,fill(.995,3)).mass.flag
    @test !support(a,a,p,fill(prevfloat(1.),3)).mass.flag
    almost = plan((;nodes=[0.],weights=[1-1.e-13]))
    @test !support(atom(0.,1-1.e-13),atom(0.,1-1.e-13),almost,[1.]).mass.flag
    @test !support(atom(nextfloat(.5)),atom(nextfloat(.5)),p,ones(3)).gap.flag
    below = support(a,a,p,[3.,2.,4.]).mass
    @test below.flag && below.side===:below && below.minimum==2. && below.maximum==4.
    @test below.lower≈1. atol=1.e-12
end

@testset "Заменяемый вес и перенос линии при положительной ширине" begin
    t = [-sqrt(.5),0.,sqrt(.5)]
    p = plan((;nodes=t/2,weights=fill(1/3,3)))
    g = 1.e-3
    a = line(0.,g)
    f = response.(t,0.,g)
    r = support(a,a,p,f)
    @test r.valid && !r.mass.flag && !r.gap.flag
    @test sum(f)/3>200a.mass
    w0 = (a.mass-f[1])/(f[2]-f[1])
    w = [(1-w0)/2,w0,(1-w0)/2]
    @test all(>(0),w) && sum(w)≈1.
    # Нормированные веса восстанавливают оба положительных вклада.
    for sign in (-1,1)
        actual = [sum(w.*f.*(1 .+ sign.*t).*t.^j)/2 for j in 0:2]
        @test actual≈[a.mass,sign*a.m2,a.m2]/2 atol=1.e-14
    end
    @test abs(sum(w.*t.^2)-1/3)>.15  # Те же веса испортили бы равномерный фон.
    for c in (-sqrt(.5)/2,sqrt(.5)/2), width in (1.e-6,g,1.)
        h = line(c,width)
        values = response.(t,c,width)
        q = support(h,h,p,values)
        @test q.valid && q.gap.flag==(width<1.)
        if width<1.
            @test q.mass.flag && q.mass.side===:above
            @test q.gap.left<c/2<q.gap.right
            exact = (atan(2*q.gap.right-c,width)-atan(2*q.gap.left-c,width))/π
            @test 0<q.gap.lower<=exact
        end
        # Одновременная перестановка узлов, весов и значений.
        idx = [3,1,2]
        @test q==support(h,h,plan((;nodes=t[idx]/2,weights=fill(1/3,3))),values[idx])
    end
    # Две узкие линии с теми же тремя моментами, что и у гладкого фона.
    lo,hi = 0.,.9
    for _ in 1:55
        c = (lo+hi)/2
        b = line(c,1.e-6)
        3b.m2>b.mass ? (hi=c) : (lo=c)
    end
    c = (lo+hi)/2
    b = line(c,1.e-6)
    pair = (;b.mass,m1=0.,b.m2)
    @test abs(3pair.m2/pair.mass-1)<1.e-14
    values = (response.(t,c,1.e-6)+response.(t,-c,1.e-6))/2
    q = support(pair,pair,p,values)
    @test q.valid && !q.gap.flag && q.mass.flag && q.mass.lower>.999
    @test !support(pair,pair,p,fill(pair.mass,3)).mass.flag
end

@testset "Смена U на криволинейном фоне и повторная выборка" begin
    # Направление узкой линии v14, энергия y=φ+1/2, t=2y−1.
    initial = sqrt(5.)-2
    current = initial+sqrt(3.)/16
    for u in (0.,sqrt(3.)/16), amplitude in (0.,.001)
        c,g = initial+u,1.e-14
        b = cospi(u)^2+.4sinpi(u)^2
        h = line(2c-1,2g)
        target = (;mass=b*(1.00075+.00025/3)+π*amplitude*h.mass,
            m1=b*.001/3+π*amplitude*h.m1,
            m2=b*(1.00075/3+.00025/5)+π*amplitude*h.m2)
        function probe(center)
            y = [.125,center,.5,.875]
            p = plan((;nodes=y .- .5,weights=fill(.25,4)))
            f = [b*(1+.001v+.001v^2)+amplitude*g/((v-c)^2+g^2) for v in y]
            return support(target,target,p,f)
        end
        old = probe(initial)
        fresh = probe(iszero(u) ? initial : current)
        @test old.valid && fresh.valid && !fresh.mass.flag
        @test old.mass.flag==(!iszero(u) && !iszero(amplitude))
        @test !old.gap.flag
    end
end

@testset "Диагонали и согласованный след одной фазы" begin
    p = plan((;nodes=[-.25,.25],weights=[.5,.5]))
    a = Matrix{ComplexF64}(I,2,2)
    m = (;mass=.75a,m1=zero(a),m2=.1875a)
    values = [ComplexF64[1 0;0 0],ComplexF64[0 0;0 1]]
    r = support(m,m,p,values)
    @test r.valid && !r.gap.flag && r.mass.flag
    @test r.mass.component==0 && r.mass.minimum==r.mass.maximum==1.
    @test r.mass.lower≈.5 atol=1.e-12
    @test support(m,m,p,reverse(values))==r
    # Суммарная масса на каждом узле достижима, нарушена отдельная диагональ.
    one = atom(.5,ComplexF64[0 0;0 1])
    q = support(one,one,p,fill(ComplexF64[1 0;0 0],2))
    @test q.valid && q.mass.flag && q.mass.component==1 && q.mass.side===:below
    # Две линии на разных диагоналях. След не различает половины ячейки.
    b = (;mass=ComplexF64[1 0;0 2],m1=ComplexF64[-.25 0;0 .5],
        m2=ComplexF64[.0625 0;0 .125])
    z = fill(zero(a),3)
    q = support(b,b,plan(simple),z)
    @test q.valid && q.gap.flag && q.gap.component==2 && q.gap.left==0.
    v = ComplexF64[1.,im]
    h = atom(.25,v*v')
    @test support(h,h,plan(simple),z).gap.component==0
    bad = atom(0.,ComplexF64[1 2im;-2im 1])
    q = support(bad,h,plan(simple),z)
    @test !q.valid && q.invalid_low && !q.gap.flag && !q.mass.flag
    @test support(h,h,plan(simple),fill(bad.mass,3)).invalid_values
    @test_throws ArgumentError support(m,m,p,[a,ones(3,3)])
    @test_throws ArgumentError support(m,m,p,[a,ComplexF64[1 im;im 1]])
end

@testset "Положительность, округление и входные данные" begin
    p = plan(simple)
    x = atom(.25)
    v = zeros(3)
    for bad in (atom(.25,-1.),atom(1.2),(;mass=1.,m1=.6,m2=.1),(;mass=1.,m1=0.,m2=-.2))
        a = support(bad,x,p,v)
        b = support(x,bad,p,v)
        @test a.invalid_low && !a.invalid_high && b.invalid_high && !b.invalid_low
        for r in (a,b)
            @test !r.valid && !r.gap.flag && !r.mass.flag && !r.coverage_verified
            @test iszero(r.gap.lower) && iszero(r.mass.lower)
        end
    end
    @test support(x,x,p,[-1.,0.,0.]).invalid_values
    @test support(x,x,p,[-eps(),0.,0.]).valid
    @test support(x,x,p,fill(1+eps()*im,3)).valid
    @test_throws ArgumentError support(x,x,p,[NaN,1.,1.])
    @test_throws ArgumentError support(x,x,p,[1.,1.,1+im])
    @test_throws ArgumentError support(atom(NaN),x,p,v)
    @test_throws ArgumentError support(x,x,p,[1.,1.])
    @test_throws ArgumentError support(x,x,p,(;minimum=1.,maximum=.5))
    @test_throws ArgumentError support(x,x,p,v;scale=0.)
    @test_throws ArgumentError support(x,x,p,v;component=-1)
    for (nodes,weights) in (([0.],[.99]),([.5],[1.]),([-.5],[1.]),([NaN],[1.]),
            ([0.,-0.],[.5,.5]),([0.,.1],[1.,0.]),([0.,.25],[-1.,2.]),
            ([0.],[NaN]),([0.],[.5,.5]),(Float64[],Float64[]))
        @test_throws ArgumentError plan((;nodes,weights))
    end
end

end
