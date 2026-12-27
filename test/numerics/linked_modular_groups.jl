module LinkedModularGroupsTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem(c,id,shift)
    model = id===:E0 ? LT.linked_modular_model(id;representation=:bdd_coordinates) :
        LT.linked_modular_model(id)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,model;shift,periods=3,
        backend=:band,max_bytes=2^26,workers=1,
        la_options=(;cutoff=3.5u"meV",nangle=8,order=16,phase_limit=6.))
end
group_step(q) = LT.linked_modular_step(q,LT.linked_modular_seed(q;width=.04);
    check_pairs=true,audit=false)
label(g,e) = g.labels[mod1(e,g.period)]

# Независимый обход всех соседей каждой энергии. Не используем кратность
# минимальному шагу и не переходим с верхней границы на нижнюю.
function components(n,offsets)
    labels = zeros(Int,n)
    groups = 0
    for start in 1:n
        iszero(labels[start]) || continue
        groups += 1
        stack = [start]
        labels[start] = groups
        while !isempty(stack)
            e = pop!(stack)
            for m in offsets, j in (e+m,e-m)
                if 1<=j<=n && iszero(labels[j])
                    labels[j] = groups
                    push!(stack,j)
                end
            end
        end
    end
    return labels
end

@testset "НОД, края рабочего окна и действительные веса обоих направлений" begin
    function graph(n,m,h;w=1.,ab=exp(-h/20))
        rings = LT._ModularRings([1.],1)
        term = LT._modular_term(:LO,rings,1,true;shifts=[h],emission=[1.],absorption=[ab])
        fill!(term.covariance,w)
        op = (;ne=n,nk=1,wk=[1.],terms=[term],shifts=[h],step=1.,kT=20.)
        plan = LT._field_energy_groups(n,m,[h],[true])
        return LT._modular_group_graph(op,m,plan)
    end
    for (n,m,h,count) in ((161,0,64,64),(161,-32,64,32),(161,27,64,1),
            (161,35,64,1),(321,54,128,2),(6,4,5,3))
        g,s = graph(n,m,h)
        @test g.plan_matches && g.groups==count && !g.rings.split
        @test g.gcd_offset==gcd(abs(m),h)
        @test [label(g,e) for e in 1:n]==components(n,[abs(m),h])
        @test only(s).mutual && only(s).active
        @test only(s).absorption_weight≈exp(-h/20)
    end
    off,s = graph(7,0,2;w=0.)
    @test off.groups==7 && isempty(off.offsets) && !off.plan_matches
    @test !only(s).active && only(s).within_window
    tiny,s = graph(7,0,2;w=1.e-100)
    @test tiny.groups==2 && only(s).active
    edge,s = graph(7,0,7)
    @test edge.groups==7 && !only(s).within_window && !only(s).active
    one_way,s = graph(7,0,2;ab=0.)
    @test one_way.groups==2 && !only(s).mutual && only(s).thermal_error>0
    @test_throws ArgumentError graph(7,0,2;ab=-1.)
end

function check_sums(q,r,g)
    (;op,units) = q
    @test keys(g.channels)==op.channels
    @test sum(g.sizes)==op.ne
    @test sum(g.charge)≈r.metrics.I rtol=2.e-12
    # Первый момент заряда считаем до какого-либо объединения по энергиям.
    profile = zeros(g.groups)
    energy = zeros(g.groups)
    for k in 1:op.nk, e in 1:op.ne
        b = label(g,e)
        d = units.spin*op.wk[k]*op.step*real(tr(r.data.L[:,:,e,k]))/(2π*units.target_dimless)
        profile[b] += d
        energy[b] += op.en[e]*units.energy_scale_eV*d
    end
    @test g.charge≈profile rtol=2.e-12
    @test g.charge_energy_eV≈energy rtol=2.e-12 atol=2.e-14*sum(profile)
    # При равновесии ошибка измеряется относительно самих встречных
    # потоков. Их разность может быть нулевой.
    scale = sum(c->c.gain+c.loss,r.channels)+sum(abs,r.moments.collision)+sum(abs,r.moments.seam)
    a = 2.e-10*scale
    p = a*units.energy_scale_eV*(maximum(abs,op.en)+abs(q.line.voltage))
    for k in (:collision_used,:collision_fresh,:seam_L1,:continuity_L1,:pair_collision)
        @test abs(g.errors[k])<=a
    end
    for k in (:used,:fresh,:field,:field_plus_used,:field_plus_fresh,:pair_power)
        @test abs(g.errors[k])<=p
    end
    for k in (:used_rows,:fresh_rows,:pair_rows)
        @test g.errors[k].L1<=a
    end
    @test maximum(abs,g.collision_fresh)<=a
    for (name,c) in pairs(g.channels)
        ref = r.channels[name]
        @test abs(c.errors.gain)<=a && abs(c.errors.loss)<=a
        @test abs(c.errors.collision)<=a && abs(c.errors.power)<=p
        for key in (:elastic,:emission,:absorption)
            @test isapprox(sum(c[key]),ref.pairs[key];atol=a)
        end
        @test isapprox(sum(c.power),ref.pairs.power;atol=p)
    end
    @test isapprox(sum(t->t.power,g.transfers),r.metrics.fresh;atol=p)
    @test isapprox(sum(t->t.emission+t.absorption,g.transfers),sum(g.exchange);atol=a)
end

@testset "Заряд, потоки и прямые моменты в раздельных и связанных классах" begin
    c = joint_grid()
    for (id,m,count) in ((:E0,0,81),(:E0,-9,9),(:M3,0,20),(:M3,8,4),
            (:M3,-8,4),(:M3,9,1),(:M5,0,1),(:M10,-8,1))
        q = problem(c,id,m)
        r = group_step(q)
        g = LT.linked_modular_groups(q,r)
        @test g.groups==g.planned_groups==count && g.plan_matches
        @test g.rings.groups==count && !g.rings.split
        @test [label(g,e) for e in 1:g.n]==components(g.n,g.offsets)
        check_sums(q,r,g)
        if id===:E0
            @test iszero(g.exchange) && iszero(only(g.transfers).edges)
            @test only(g.transfers).elastic>0
        else
            lo = only(filter(t->t.channel=="LO",g.transfers))
            @test lo.edges==lo.observed_edges==61
            @test lo.emission>0 && lo.absorption>0 && lo.mutual
            @test lo.absorption_weight≈exp(-20q.op.step/q.op.kT)*lo.emission_weight rtol=2.e-12
            if iszero(m)
                @test lo.net_L1<=2.e-10*(lo.emission+lo.absorption)
                @test sum(g.exchange)>0
            end
        end
        if id in (:M5,:M10)
            @test 1 in g.offsets && sum(g.channels.acoustic.emission)>0
        end
    end
end

@testset "Нулевая ковариация, разрыв между кольцами и подмена одной энергии" begin
    q = problem(joint_grid(),:M10,0)
    # Оставляем LO только между одинаковыми кольцами. На каждом кольце
    # видны 20 остатков, хотя проекция на ось E показывает всего 20.
    for t in q.op.terms
        if t.channel===:LO
            t.covariance[:,:,:,LT._la_pair(1,2)] .= 0.
        else
            fill!(t.covariance,0.)
        end
    end
    r = group_step(q)
    g = LT.linked_modular_groups(q,r)
    @test !g.plan_matches && g.planned_groups==1 && g.groups==20
    @test g.rings.split && g.rings.groups==40 && sum(g.rings.sizes)==162
    @test g.rings.labels[1]!=g.rings.labels[2]
    @test sum(g.rings.charge)≈sum(g.charge)
    @test g.shifts[g.active]==[20]
    @test all(t->t.channel=="LO" || !t.active,g.transfers)
    check_sums(q,r,g)

    e = 33
    bad = copy(r.fresh.n)
    bad[1,1,e,1] += 1.
    changed = (;r...,fresh=(;r.fresh...,n=bad))
    d = LT.linked_modular_groups(q,changed)
    a = q.units.spin*q.op.step*q.op.wk[1]*q.units.current_scale/(2π)
    expected = a*real(r.data.P[1,1,e,1])
    for err in (d.errors.fresh_rows,d.errors.pair_rows)
        @test err.energy_index==e && err.group==13
        @test err.value≈expected rtol=2.e-10
    end
    @test d.errors.pair_power≈expected*q.op.en[e]*q.units.energy_scale_eV rtol=2.e-10
    @test_throws ArgumentError LT.linked_modular_groups((;q...,max_bytes=1),r)
    @test_throws ArgumentError LT.linked_modular_groups(q,(;r...,channels=(;)))
    @test_throws DimensionMismatch LT.linked_modular_groups(q,(;r...,data=(;r.data...,P=bad[:,:,2:end,:])))
end
end
