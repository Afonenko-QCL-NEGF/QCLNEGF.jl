module LinkedModularCellLimitsTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

const limits = LT.linked_modular_cell_limits
panels(order) = LT._modular_cell_panels([-.5,.5],[order])

function moments(a,b,c;nz=1,ne=1,nk=1)
    m = zeros(ComplexF64,nz,nz,ne,nk)
    for k in 1:nk, e in 1:ne, z in 1:nz
        m[z,z,e,k] = 1.
    end
    return (;mass=a.*m,m1=b.*m,m2=c.*m)
end

function samples(plan,f)
    x = Float64[f(2t) for t in plan.low.nodes]
    return repeat(reshape(x,1,1,1,:),2,1,1,1)
end

function line(c,g)
    a = (atan(1-c,g)+atan(1+c,g))/π
    d = g/(2π)*log(((1-c)^2+g^2)/((1+c)^2+g^2))
    return (a,c*a+d,(c^2-g^2)*a+2c*d+2g/π)
end

@testset "Ограничение пилотного веса и независимая прямая опора" begin
    plan = panels(7)
    for g in (.001,1.)
        a,b,c = line(0.,g)
        m = moments(a,b,c)
        values = samples(plan,t->2g/(π*(t^2+g^2)))
        saved = deepcopy((plan,m,values))
        r = limits(m,m,1.,plan,values)
        @test (plan,m,values)==saved
        @test r.invalid==0 && !r.gap.flag
        @test length(r.limits)==length(plan.low.nodes)==3
        tol = 512eps(Float64)
        h = [a+tol b;b c+tol]
        for j in eachindex(r.limits)
            t = 2*plan.low.nodes[j]
            f = values[1,1,1,j]
            q = [1.,t]
            # Прямое решение системы 2×2 вместо дополнения Шура.
            ref = min(1.,inv(dot(q,h\q))/f,(a-c+tol)/(1-t^2)/f)
            u = r.limits[j]
            @test u.cap≈ref rtol=2.e-13
            @test u.value==f && u.e==u.k==u.component==1
            w = max(plan.low.weights[j],plan.high.weights[plan.low_index[j]])
            @test (w>u.cap)==(g<1. && j==2)
        end
    end
    m = moments(line(0.,.001)...)
    r = limits(m,m,1.,plan,samples(plan,t->.01))
    @test r.limits[1].cap*.01≈.00126962578991508 atol=2.e-14
    @test r.limits[2].cap==1.
    # При t=0 Ханкель разрешает α≈1, а поддержка на [−1,1] только α≈.01.
    p = panels(3)
    m = moments(1.,0.,.99)
    d = moments(1.,0.,.98)
    f = samples(p,t->1.)
    @test only(limits(m,m,1.,p,f).limits).cap≈.01 atol=2.e-13
    @test only(limits(d,m,1.,p,f).limits).cap≈.02 atol=2.e-13
    # Различие двух дуг сняло ограничение, видимое на одной дуге.
    a,b = moments(.5,0.,.1),moments(1.,0.,0.)
    @test only(limits(a,a,1.,p,f).limits).cap<.41
    @test only(limits(b,a,1.,p,f).limits).cap==1.
end

@testset "Вырожденный Ханкель и неразрешимые отсчёты" begin
    p = panels(7)
    for (j,phase) in enumerate(p.low.nodes)
        t = 2phase
        m = moments(1.,t,t^2)
        r = limits(m,m,1.,p,samples(p,x->2.))
        @test r.invalid==0 && !r.gap.flag && iszero(r.gap.lower)
        @test r.gap.phase==phase==r.gap.right
        @test r.limits[j].cap≈.5 atol=1.e-12
        @test all(i->i==j || 0<r.limits[i].cap<1.e-10,eachindex(r.limits))
    end
    zero_mass = moments(0.,0.,0.)
    r = limits(zero_mass,zero_mass,1.,p,samples(p,t->eps()))
    @test all(u->u.cap==1. && u.value==eps(),r.limits)
    @test r.invalid==0 && !r.gap.flag
    # Из одного дефицита M₀ нельзя вывести расположение линии.
    m = moments(1.,0.,1/3)
    r = limits(m,m,1.,p,samples(p,t->1.e-6))
    @test all(u->u.cap==1.,r.limits) && !r.gap.flag
end

@testset "Зазоры старшей меры и новое положение линии" begin
    p = panels(3)
    t = 2*first(p.high.nodes)
    m = moments(1.,t,t^2)
    r = limits(m,m,1.,p,samples(p,x->0.))
    # Узел отсутствует в пилоте, но уже назначен в high.
    @test !r.gap.flag && r.gap.left==-.5 && r.gap.right==r.gap.phase==t/2
    @test r.gap.component==r.gap.e==r.gap.k==1
    for c in (-.25,.25)
        h = line(c,.001)
        m = moments(h...)
        r = limits(m,m,1.,p,samples(p,x->.002/(π*((x-c)^2+.001^2))))
        g = r.gap
        @test g.flag && g.left<g.phase<g.right && sign(g.phase)==sign(c)
        @test g.phase≈h[2]/(2h[1]) atol=1.e-15
        # На грубом пилоте одновременно видны два разных риска.
        @test .90<g.lower<.91 && .98<only(r.limits).cap<.99
    end
    # На следующей опоре все фактические веса допустимы, но старшие
    # узлы всё ещё пропускают массу между центром и соседним узлом.
    q = panels(7)
    for c in (-.19,.19)
        m = moments(line(c,.001)...)
        r = limits(m,m,1.,q,samples(q,x->.002/(π*((x-c)^2+.001^2))))
        @test r.gap.flag && .98<r.gap.lower<.99
        for j in eachindex(r.limits)
            @test max(q.low.weights[j],q.high.weights[q.low_index[j]])<r.limits[j].cap
        end
    end
    for t in (-.875,.875)
        m = moments(1.,t,t^2)
        r = limits(m,m,1.,p,samples(p,x->0.))
        @test r.gap.flag && r.gap.phase==t/2
        @test t<0 ? r.gap.left==-.5 : r.gap.right==.5
    end
    low,high = moments(1.,.25,.20),moments(1.,.25,.0625)
    @test !limits(low,high,1.,p,samples(p,t->0.)).gap.flag
end

@testset "Общая мера и порядок худших компонент" begin
    p = panels(3)
    m = moments(1.,0.,.25;nz=2,ne=2,nk=2)
    f = zeros(3,2,2,1)
    f[1,2,1,1] = f[2,1,2,1] = 3.
    f[3,:,:,:] .= f[1,:,:,:].+f[2,:,:,:]
    a = limits(m,m,2.,p,f)
    q = only(a.limits)
    @test (q.e,q.k,q.component,q.value)==(2,1,1,1.5)
    @test q.cap≈.25 atol=1.e-12
    @test a.invalid==0 && !a.gap.flag
    # Выигрывает след первого кольца. При той же оценке остаётся первая энергия.
    hit = moments(1.,.25,.0625;nz=2,ne=2,nk=2)
    b = limits(hit,hit,2.,p,f)
    @test b.gap.flag && (b.gap.e,b.gap.k,b.gap.component)==(1,1,0)
    # Одна и та же невалидная тройка учитывается только раз.
    low,high = deepcopy(m),deepcopy(m)
    low.m2[1,1,1,1] = high.m2[1,1,1,1] = 1.5
    low.m2[1,1,2,2] = -.5
    f[1,1,2,1] = -1.
    f[3,1,2,1] = 2.
    r = limits(low,high,2.,p,f)
    @test r.invalid==4 && only(r.limits)==q
    # При полном отказе показываем первые данные и не предлагаем вес 0.
    low = moments(1.,0.,-.5)
    high = moments(1.,.25,.0625)
    bad = limits(low,high,2.,p,samples(p,t->3.))
    @test bad.invalid==2 && !bad.gap.flag && iszero(bad.gap.lower)
    @test only(bad.limits)==(;cap=1.,e=1,k=1,component=1,value=1.5)
end

@testset "Неполная опора и подмена следа" begin
    p = panels(7)
    m = moments(1.,0.,.25)
    f = samples(p,t->1.)
    @test_throws ArgumentError limits(m,m,0.,p,f)
    @test_throws DimensionMismatch limits(m,m,1.,p,f[:,:,:,1:2])
    @test_throws DimensionMismatch limits(m,moments(1.,0.,.25;ne=2),1.,p,f)
    @test_throws ArgumentError limits(m,m,1.,merge(p,(;low_index=[1,2,3])),f)
    @test_throws ArgumentError limits(m,m,1.,merge(p,(;low_index=[2,4,8])),f)
    f[end,1,1,1] += .1
    @test_throws ArgumentError limits(m,m,1.,p,f)
    f[end,1,1,1] = Inf
    @test_throws ArgumentError limits(m,m,1.,p,f)
    m.mass[1] = NaN
    @test_throws ArgumentError limits(m,m,1.,p,samples(p,t->1.))
end

end
