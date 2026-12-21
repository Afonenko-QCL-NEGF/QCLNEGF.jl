module LinkedBDDJointTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

@testset "Прежние пороги балансов поля" begin
    b = (;spread=.05,seam_L1=.05,continuity_L1=.05,collision_used=-.05,
        collision_fresh=.05,energy_continuity=-5e-5,seam_power=5e-5,
        field_plus_used=-5e-5,field_plus_fresh=5e-5)
    x = (;transfer=(;amount=0.,before=0.),charge=(;number=1.),
        gauss=(;mean=0.,r_P=0.,delta_U=0.),errors=(;r_n=1e-8,),
        check=(;r_K_n=0.,r_K_p=0.,r_identity=0.,minimum_psd=[-1e-10]))
    @test LT._field_equations((;x...,currents=(;balance=b)))
    for (i,key) in enumerate(keys(b))
        v = getproperty(b,key)
        a = merge(b,NamedTuple{(key,)}((copysign(nextfloat(abs(v)),v),)))
        @test LT._field_balances(a)==(;particles=i>5,energy=i<=5)
        @test !LT._field_equations((;x...,currents=(;balance=a)))
    end
    @test !LT._field_equations((;x...,errors=(;r_n=nextfloat(1e-8),),currents=(;balance=b)))
end

@testset "Собственный нуль локальной вершины и подмена нижней линии" begin
    (;p,chain,thermal,lower,state,args) = joint_input(;ifr_vertex=:local_product)
    @test thermal.ifr_vertex===lower.ifr_vertex===:local_product
    old = Base.structdiff(lower,(;ifr_vertex=:local_product))
    opts = (;args...,stride=1,workers=2)
    @test_throws ArgumentError LT.linked_bdd_joint(p,chain,thermal,old;
        opts...,state,seed=.005,max_bytes=2^30)
    @test_throws ArgumentError LT.linked_bdd_replay(p,chain,thermal,old;opts...,state)
    @test_throws ArgumentError LT.linked_matsubara_field(p,chain,thermal;opts...,
        seed=.005,steps=1,restart=(;ifr_vertex=:local_product,lower=old))
    x = LT.linked_bdd_replay(p,chain,thermal,lower;opts...,state)
    y = LT.linked_bdd_replay(p,chain,thermal,lower;opts...,state=x.fresh)
    @test max(x.check.r_identity,y.check.r_identity)<1.e-10
    @test y.used.U==x.fresh.U && y.used.n==x.fresh.n
end

@testset "Четыре меры на одном входе, затем полное обновление БДД" begin
    (;p,chain,thermal,lower,state,args) = joint_input()
    original = deepcopy(state)
    # Новая мера действует и на следующем шаге. Исходная тепловая
    # опора и контакты не перестраиваются по полученному току.
    replay(x;kw...) = LT.linked_bdd_replay(p,chain,thermal,lower;args...,
        stride=1,workers=2,state=x,kw...)
    κ = args.electrostatics.grids.κ
    rule = (;length=size(state.r,3),pad=2)
    estimate(c=chain,w=rule;kw...) = LT.linked_bdd_annular_plan(p,c,w;κ,kw...)
    report = estimate(;workers=1)
    @test report.method===:annular && report.source===:constant_in_ring
    @test report.reference===:nodes && report.workers==1
    @test diff(report.edges_k2)./(4π) ≈ p.wk
    @test report.required_bytes==report.work_bytes+report.lines_bytes>0
    bigchain = (;chain...,periods=101)
    full = bigchain.periods*p.nz
    compact = estimate(bigchain;workers=1)
    expanded = estimate(bigchain;workers=1,max_dimension=full)
    @test expanded.full && !compact.full && expanded.work_bytes>compact.work_bytes
    @test expanded.lines_bytes==compact.lines_bytes
    @test_throws ArgumentError estimate(bigchain;max_dimension=p.nz+23)
    @test_throws ArgumentError estimate(;workers=0)
    @test_throws ArgumentError estimate(;max_dimension=true)
    @test_throws ArgumentError estimate(chain,(;rule...,pad=typemax(Int)))
    @test_throws ArgumentError estimate((;chain...,periods=4))
    @test_throws ArgumentError estimate((;chain...,diagonal=-chain.diagonal))
    @test_throws ArgumentError replay(state;annular_limit=64)
    @test_throws ArgumentError replay(state;mode=:annular,annular_limit=0)
    area = replay(state;mode=:annular)
    @test area.annular_plan.edges_k2==report.edges_k2
    @test area.annular_plan.max_dimension==area.annular.max_dimension==256
    @test area.changed===:annular && area.physical_validation===:pending
    @test iszero(area.transfer.amount) && area.check.r_identity<1.e-8
    @test all(v->v.method!==:pending,area.annular.lower)
    @test last(area.annular.upper).passed
    again = replay(area.fresh;mode=:annular)
    @test again.used==area.fresh && iszero(again.transfer.amount)
    @test again.check.r_identity<1.e-8 && again.physical_validation===:pending
    @test abs(area.charge.direct_number-replay(state).charge.direct_number)>1.e-5
    @test state==original
    opts = (;args...,stride=1,max_bytes=2^30,workers=2)
    plan = LT.linked_bdd_joint_plan(p,chain,thermal;opts...)
    @test plan.fits && plan.steps==8 && plan.samples==12
    joint(;kw...) = LT.linked_bdd_joint(p,chain,thermal,lower;opts...,seed=.005,state,kw...)
    @test_throws ArgumentError LT.linked_bdd_joint(p,chain,thermal,(;lower...,ifr_vertex=:local_product);
        opts...,state,seed=.005)
    for bad in ((;workers=0),(;stride=0),(;seed=0.),(;order=1),(;max_bytes=-1),
            (;max_steps=-1),(;max_dress=0),(;max_upper=0),(;grid=:unknown))
        @test_throws ArgumentError joint(;bad...)
    end
    @test_throws ArgumentError LT.linked_bdd_joint(p,chain,thermal,(;lower...,free_count=7);
        opts...,state,seed=.005)
    @test_throws ArgumentError joint(;state=(;state...,n=-state.n))
    for (cap,reason,count) in (((;max_bytes=plan.required_bytes-1),:memory,0),
            ((;max_steps=0),:steps,0),((;max_steps=1),:steps,1),
            ((;max_dress=1),:lower,4),((;max_upper=1),:upper,4))
        a = joint(;cap...)
        @test a.status===:budget && a.reason===reason && length(a.rows)==count
        @test isnothing(a.interaction) && a.physical_validation===:pending
        if reason in (:lower,:upper)
            @test last(a.support).steps==1 && !last(a.support).passed
        end
    end
    # Складываем по отдельным узлам до изменения первого блока в аккумуляторе.
    samples = NamedTuple[]
    states = NamedTuple[]
    function sample(a)
        (;q,order,index,weight,w,lo,hi) = a
        e = first(w.centre)
        push!(samples,(;q,order,index,weight,G=lo.green[1,1,e,1],Y=hi.green[1,1,e,1],
            L=lo.kinetics[1].green[1,1,e,1],P=lo.kinetics[2].green[1,1,e,1]))
    end
    function step(a)
        (;q,order,index) = a.row
        parts = filter(t->(t.q,t.order,t.index)==(q,order,index),samples)
        @test length(parts)==max(order,1)
        for k in (:G,:Y,:L,:P)
            @test sum(t.weight*getproperty(t,k) for t in parts) ≈ getproperty(a.data,k)[1,1,1,1]
        end
        push!(states,(;used=deepcopy(a.used),fresh=deepcopy(a.fresh)))
    end
    out = joint(;max_bytes=plan.required_bytes,observe_step=step,observe_sample=sample)
    @test out.status===:complete && out.method===:paired_phases
    @test out.physical_validation===:pending && out.mu==thermal.mu && state==original
    @test !last(out.rows).equations && !last(out.rows).balances.particles &&
        !last(out.rows).balances.energy
    @test length(samples)==plan.samples && length(states)==length(out.rows)==plan.steps
    @test length(out.support)==2 && all(t->t.passed && t.free_count>=8,out.support)
    for (j,a) in enumerate(out.rows)
        (;q,order,index,axis) = a
        @test axis.n==q*plan.rule.length && axis.step*q==plan.rule.step
        @test axis.shift==q*plan.shift && axis.voltage==plan.voltage
        @test axis.wk==p.wk && axis.offsets==q.*first(out.rows).axis.offsets
        @test axis.y*axis.step==plan.rule.y*plan.rule.step
        @test a.cutoff*q==first(out.rows).cutoff
        @test sum(a.weights)≈1 && all(>(0),a.weights)
        @test a.consistent && a.transfer.amount==0. && a.has_previous==(index==2)
        @test a.balances==LT._field_balances(a.balance)
        @test a.equations==(a.numerical && all(a.balances))
        @test all(isfinite,values(a.errors)) && all(isfinite,values(a.gauss))
        @test all(isfinite,values(a.balance)) && minimum(a.check.minimum_psd)>=-1e-10
        @test a.U==states[j].used.U && a.next_U==states[j].fresh.U
        if index==1
            @test a.U==state.U
            for key in (:r,:n,:p,:h)
                @test getproperty(states[j].used,key)[:,:,q:q:end,:]==getproperty(state,key)
            end
        else
            @test states[j].used==states[j-1].fresh
        end
    end
    # Исходный путь не зависит от новой операции. Проверяем не только ток.
    X = state
    for j in 1:2
        a = out.rows[j]
        b = LT.linked_bdd_replay(p,chain,thermal,lower;args...,stride=1,workers=2,state=X)
        @test b.fresh==states[j].fresh
        @test b.charge.by_ring==a.by_ring && b.gauss==a.gauss
        @test b.currents.current==a.current && b.currents.flux==a.flux
        @test b.currents.balance==a.balance && b.check==a.check
        @test b.errors.r_sigma==a.errors.r_sigma && b.errors.r_upper==a.errors.r_upper
        @test b.errors.r_n==a.errors.r_n && b.errors.r_p==a.errors.r_p
        X = b.fresh
    end
    for (i,a) in enumerate(out.interaction)
        b = out.rows[i:2:end]
        for key in (:J,:number,:direct_number,:profile,:by_ring,:flux,:U,:next_U)
            s = map(x->getproperty(x,key),b)
            @test getproperty(a,key) ≈ (s[4]-s[3])-(s[2]-s[1]) atol=1e-12
        end
    end
    @test !iszero(out.interaction.after.J)
    @test out.interaction.before.J!=out.interaction.after.J
    # Старый вход совмещённых фаз по-прежнему требует опору и даёт ту же
    # полную пересборку, включая Пуассон. Сдвиг с подменённым знаком запрещён.
    (;electrostatics,thermal_energy,phonon_energy) = args
    c = LT._field_centres(chain,electrostatics.grids)
    op = LT._matsubara_scattering(p,phonon_energy,thermal_energy)
    H = thermal.contour.rules[1].used
    mid = LT._field_zero_real(p,c,thermal,op,(;plan.rule...,phase=0.),thermal_energy,.005,210,2)
    pair(;kw...) = LT._field_pair_context(p,c,thermal,op,plan.rule,thermal_energy,plan.shift,
        lower.used,H,mid.used,state,2;kw...)
    @test_throws ErrorException pair(;max_steps=1)
    par = pair()
    @test par.thermal_steps==last(out.support).steps && par.input==states[7].used
    @test_throws ArgumentError LT._bdd_joint_axes(par.ctx,(;plan...,shift=-plan.shift),2)
    ann = LT._field_annular_rule(c,electrostatics.grids.κ,p.wk,2)
    b = LT._field_pair_step(par.ctx,ann,par.input,electrostatics)
    @test b.next==states[7].fresh && b.currents.balance==out.rows[7].balance
    # При неизменных Gᴿ и U каждая инжекция линейна на всех периодах.
    # Удвоение и деление пополам дают точные невязки 1 и 1/2.
    x = par.input
    scaled = (;x...,n=2x.n,p=x.p/2)
    lines = LT._field_ring_pair(par.ctx,ann,x)
    data = LT._field_data(par.ctx,x,lines.lo,lines.hi)
    check = LT._bdd_joint_free(par.ctx,ann,x,scaled,data)
    @test check.r_K_n ≈ 1. atol=2e-13
    @test check.r_K_p ≈ .5 atol=2e-13
    wrong = LT._field_free_checks(par.ctx,x,scaled,data)
    @test max(abs(wrong.r_K_n-1),abs(wrong.r_K_p-.5))>1e-4
end

end
