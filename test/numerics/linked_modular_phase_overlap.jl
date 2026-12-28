module LinkedModularPhaseOverlapTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const opts = (;cutoff=6.5u"meV",vertex=:cell,nangle=8,order=16,phase_limit=6.)
const limit = 2^27

function fixture(id,shift,factor;la_options=opts)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=4,k_max=1.6u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    model = LT.linked_modular_model(id)
    args = (;shift,periods=3,workers=1,max_bytes=limit,la_options)
    base = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),model;args...)
    parent = LT.linked_modular_plan(phys,n,s,g,model;args...)
    plan = LT.linked_modular_offgrid_plan(parent,model,factor;max_bytes=limit)
    inherited = LT.linked_modular_offgrid(base,factor)
    return (;base,inherited,model,plan,phys,s,g)
end

function estimate(a;plan=a.plan,model=a.model,la_options=opts,workers=1,max_bytes=limit)
    return LT.linked_modular_resolved_la_plan(plan,model,a.phys,a.s,a.g;
        la_options,workers,max_bytes)
end

acoustic(op) = only(t for t in op.terms if t.channel===:acoustic)

resolve(q,p) = LT.linked_modular_resolved_la(q,p;la_options=opts)
midpoints(a) = ([(i-.5)/a-.5 for i in 1:a],fill(1/a,a))
over(q,p,a) = LT.linked_modular_phase_overlap(q,p,midpoints(a)...;la_options=opts)

@testset "Перекрытие LA на фактических интервалах" begin
    u = fixture(:M6,1,3)
    q = resolve(u.inherited,u.phys)
    old = acoustic(q.op)
    saved = deepcopy(old)
    @test_throws ArgumentError over(u.inherited,u.phys,2)
    @test_throws ArgumentError over(q,u.phys,1)
    @test_throws ArgumentError LT.linked_modular_phase_overlap(q,u.phys,
        [-.24,.25],[.5,.5];la_options=opts)
    @test_throws ArgumentError LT.linked_modular_phase_overlap(q,u.phys,
        midpoints(2)...;la_options=(;opts...,cutoff=6.4u"meV"))
    moment(t,step,k) = dropdims(sum(t.covariance .*
        reshape((step .* t.shifts).^k,1,1,:,1);dims=3);dims=3)
    for count in (2,3,7)
        o = over(q,u.phys,count)
        op = o.op
        la = acoustic(op)
        @test op.stride==count*q.op.stride
        @test op.ne==count*q.op.ne
        @test 1 in op.shifts
        @test la.shifts==0:o.plan.shifts
        @test la.absorption[1]==la.emission[1]==.5
        @test la.absorption≈la.emission .* exp.(-la.shifts .* (op.step/op.kT)) rtol=1e-14
        for j in 0:1
            @test moment(la,op.step,j)≈moment(old,q.op.step,j) rtol=5e-10
        end
        @test minimum(la.covariance)>=0
        # Ширины δ-функций двух фаз одинаковы. Ровно одна передача
        # от ячейки 1 в 2 на m=1, а по диагонали нулевой лаг берётся один раз.
        x = zeros(op.nz,op.ne,op.nk)
        x[:,1,1] .= 1.
        part = (;n=zero(x),p=zero(x))
        LT._modular_cell_node_channel!(part,op,la,x,x,1)
        @test part.n[:,1,1]≈op.wk[1]*la.covariance[:,1,1,1]
        @test part.n[:,2,1]≈op.wk[1]*la.absorption[2]*la.covariance[:,1,2,1]
        @test part.p[:,2,1]≈op.wk[1]*la.emission[2]*la.covariance[:,1,2,1]
        @test sum(part.n[:,2,1])>0
        @test iszero(part.n[:,end,:])
        t,w = midpoints(count)
        la.covariance[1] += .01
        @test_throws ArgumentError LT._modular_overlap_check(q,t,w,o)
        @test old.covariance==saved.covariance
    end
end

@testset "Обе линии на общей мере, независимая развёртка LA" begin
    for (id,shift,a) in ((:S3,0,2),(:M6,1,3))
        u = fixture(id,shift,3)
        q = resolve(u.inherited,u.phys)
        overlap = over(q,u.phys,a)
        seed = LT.linked_modular_seed(q;width=.09,mu=.031,potential=[.017,-.003,-.014])
        x = LT.linked_modular_phase_state(q,seed,midpoints(a)...;degree=7)
        if shift==0
            LT._modular_phase_occupy!(q,x)
        else
            x.n[:,:,:,1] .*= 1.01
        end
        old = LT.linked_modular_phase_step(q,x;check_pairs=true)
        @test_throws ArgumentError LT.linked_modular_phase_step(q,x;overlap)
        r = LT.linked_modular_phase_step(q,x;overlap,check_pairs=true)
        @test_throws ArgumentError LT.linked_modular_phase_step(q,x;grouped_la=true)
        for (reference,integration) in ((old,nothing),(r,overlap))
            measured = LT.linked_modular_phase_step(q,x;overlap=integration,
                grouped_la=true,check_pairs=true)
            @test measured.kinetics==reference.kinetics
            @test measured.profile==reference.profile
            @test measured.moments.current==reference.moments.current
            @test measured.fresh.U==reference.fresh.U
            @test measured.fresh.n≈reference.fresh.n rtol=2e-13
            @test measured.fresh.p≈reference.fresh.p rtol=2e-13
            @test measured.energy.balance.fresh≈reference.energy.balance.fresh rtol=1e-10 atol=1e-9
            @test measured.moments.balance.fresh≈reference.moments.balance.fresh rtol=1e-10 atol=1e-9
            @test measured.failures==reference.failures
        end
        @test r.la_variant===:phase_overlap_v1
        @test all(t->maximum(abs,t.collisions)<1e-6,old.rows)
        @test abs(sum(t.weight*t.collisions.acoustic for t in r.rows))<1e-6
        if shift!=0
            exchange = [t.collisions.acoustic for t in r.rows]
            @test minimum(exchange)<0<maximum(exchange)
        end
        @test r.kinetics==old.kinetics
        @test r.profile==old.profile
        @test r.fresh.U==old.fresh.U
        @test r.moments.current==old.moments.current
        @test r.fresh.n!=old.fresh.n
        @test r.fresh.p!=old.fresh.p
        op = overlap.op
        function expand(v)
            full = zeros(ComplexF64,op.nz,op.nz,op.ne,op.nk)
            for i in 1:op.nz, k in 1:op.nk, e in 1:q.op.ne, j in 1:a
                full[i,i,(e-1)*a+j,k] = v[i,e,k,j]
            end
            return full
        end
        L,P = expand(r.kinetics.L),expand(r.kinetics.P)
        src = LT.linked_modular_scatter(op,L,P)
        @test expand(r.fresh.n)≈src.n rtol=2e-13
        @test expand(r.fresh.p)≈src.p rtol=2e-13
        (;units,line) = q
        powers = LT.linked_modular_power(op,L,P,src.by_channel;check_pairs=true,
            units.current_scale,units.energy_scale_eV,units.spin,line.voltage)
        for key in op.channels
            @test r.energy.powers[key]≈powers[key].power rtol=1e-10 atol=1e-9
            @test r.energy.powers[key]≈powers[key].pairs.power rtol=1e-10 atol=1e-9
        end
        @test maximum(r.linear)<1e-12
        events = LT._modular_common_la_events(op,acoustic(op),LT._modular_overlap_flat(r.kinetics.L),
            LT._modular_overlap_flat(r.kinetics.P),units,powers.acoustic,1)
        for k in (:elastic,:emission,:absorption,:absorption_power,:emission_power,:power)
            @test events[k]≈powers.acoustic.pairs[k] rtol=1e-12 atol=1e-9
        end
        if iszero(shift)
            @test r.metrics.kms<1e-10
        else
            prep = LT.linked_modular_phase_prepare(q,x;prepare=:transfer,steps=3,
                flux_steps=1,overlap,reduce_la=true,real_history=true,depth=2)
            @test haskey(first(prep.records).metrics,:flux_peak)
            @test abs(last(prep.records).metrics.after-1.)<1e-10
            step = LT.linked_modular_phase_prepare(q,x;prepare=:damped,steps=1,
                blend=1.,depth=0,overlap,reduce_la=true,report_usage=true)
            @test only(step.records).usage==(;reused_pairs=0,common_la_calls=1,blocked_la_calls=0)
            @test step.state.n≈r.fresh.n rtol=2e-12
            @test step.state.p≈r.fresh.p rtol=2e-12
            @test step.state.U≈r.fresh.U rtol=2e-12
            fast = LT.linked_modular_phase_prepare(q,x;prepare=:damped,steps=1,
                blend=1.,depth=0,overlap,reduce_la=true,blocked_la=true,report_usage=true)
            @test only(fast.records).usage==(;reused_pairs=0,common_la_calls=0,blocked_la_calls=1)
            @test fast.state.n≈r.fresh.n rtol=2e-12
            @test fast.state.p≈r.fresh.p rtol=2e-12
            @test fast.state.U≈r.fresh.U rtol=2e-12
            @test_throws ArgumentError LT.linked_modular_phase_prepare(q,x;prepare=:damped,
                steps=1,overlap,blocked_la=true)
        end
    end
end
end
