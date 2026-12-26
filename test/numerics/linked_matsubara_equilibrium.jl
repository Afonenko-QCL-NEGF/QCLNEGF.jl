module LinkedMatsubaraEquilibriumTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_la_reference.jl")
include("../support/bdd_replay_cache.jl")
include("../support/bdd_cell_replay.jl")
include("../support/bdd_area.jl")

function equilibrium_case()
    phys,s = physical_at(0.),ScaleSystem()
    n = NumericalParameters(;N_z=sites,N_b=sites,P_basis=1,N_E=count_E,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=rings,k_max=.2u"nm^-1",
        N_φ=angle_count,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    @test maximum(abs,[g.x.-g.wˣ./2;last(g.x)+last(g.wˣ)/2] .- collect(0:3)./3)<16eps()
    profiles = LT.linked_sheet_profiles(phys,n,s,g,5u"nm")
    geo,_ = LT.linked_reference_geometry(phys,n,s,g,profiles;
        local_rank=3,projection_tolerance=1e-12)
    chain = LT.linked_bdd_chain(phys,n,s,g,profiles,geo;periods=3)
    Q = ComplexF64.(chain.frame)
    opt = ScatteringOptions(LO=true,acoustic=false,impurity=false,IFR=false,alloy=false)
    lo = LT.linked_reference_kernels(phys,s,g,profiles,Q,opt;lo_longitudinal=:continuum).kernel
    la = LT.linked_inelastic_la(phys,s,g,Q;max_bytes=2^23,cutoff=cap,order=20,
        phase_limit=6.,nangle=angle_count,workers=2)
    a = LT.linked_equilibrium_problem(merge(geo,(local_frame=Q,)),phys,s,g,
        LT.with_inelastic_la(lo,la),zeros(ComplexF64,3,3,2,5))
    return a.problem,chain,(;a.thermal_energy,a.phonon_energy,
        electrostatics=(;profiles,grids=g,scales=s))
end

@testset "Открытая цепь с листом доноров и тепловыми фононами" begin
    p,chain,args = equilibrium_case()
    solve(;kw...) = LT.linked_matsubara_equilibrium(p,chain;args...,kw...)
    for bad in ((;workers=0),(;free_steps=7),(;poisson_steps=0),(;tolerance=NaN),
            (;grid=:invalid),(;thermal_energy=0.),(;phonon_energy=-1.))
        @test_throws ArgumentError solve(;bad...)
    end
    @test_throws ArgumentError LT.linked_matsubara_equilibrium(p,
        merge(chain,(frame=-chain.frame,));args...)
    first_step = solve(;max_dress=1,workers=1)
    @test first_step.status===:budget && isnothing(first_step.control)
    @test isnothing(first_step.previous) && iszero(first_step.used)
    @test iszero(first_step.potential) && first_step.bare_mu==first_step.mu
    @test first_step.history[1].number ≈ 1. atol=1e-11
    @test sum(first_step.raw_profile) ≈ 1. atol=2e-11
    @test !iszero(first_step.fresh)
    trace = NamedTuple[]
    out = solve(;observe=x->push!(trace,x),workers=1)
    @test out.status===:converged && out.control.passed
    @test length(out.control.indices)==33
    @test trace == out.history && out.free_count==8
    @test any(x->x.action===:poisson,trace)
    @test all(x->x.action===:free && x.delta_mu==0 && x.r_P<=1e-9 &&
        x.r_sigma<=1e-12 && x.r_green<=1e-11,trace[end-8:end])
    @test sum(out.profile) ≈ 1. atol=1e-11
    @test norm(out.profile-out.raw_profile,1)<=2e-11
    @test norm(out.used-out.fresh)<1e-10
    @test abs(dot(out.potential,args.electrostatics.grids.wˣ))<1e-10
    again = solve(;workers=2,compress=true,grid=:refined)
    @test again.status===:converged
    @test length(again.indices)>length(out.indices)
    @test norm(out.profile-again.profile,1)<1e-10
    @test out.mu ≈ again.mu atol=1e-10
    @test out.potential ≈ again.potential atol=1e-10
    @test !hasproperty(out,:contour)
    @test_throws ArgumentError solve(;spectral_charge=true)
    span = LT.linked_contour_grid(LT._thermal_stride(p,args.thermal_energy,args.phonon_energy),
        args.phonon_energy,args.thermal_energy).span
    @test_throws ArgumentError solve(;max_dress=1,contour_span=span+1)
    @test_throws ArgumentError solve(;max_dress=1,contour=true,contour_span=span-1)
    limited = solve(;max_dress=1,contour=true,contour_span=span+1)
    @test !hasproperty(limited,:contour) && limited.contour_span==span+1
    @test_throws ArgumentError LT.linked_contour_grid(0,.1,.1)
    @test_throws ArgumentError LT.linked_contour_grid(5,.1,NaN)
    @test_throws ArgumentError LT.linked_contour_grid(5,-.1,.1)
    grid = LT.linked_contour_grid(64,.367,.04308666)
    @test (grid.pad,grid.length,grid.stride)==(64,960,1)
    calls = NamedTuple[]
    check = solve(;workers=2,contour=true,observe_contour=x->push!(calls,x))
    @test !hasproperty(check,:contour_span)
    @test check.status===:converged
    @test check.contour.passed
    @test check.contour.profile_L1<=1e-10
    @test check.mu==out.mu && check.potential==out.potential
    @test !hasproperty(check.contour,:spectral)
    alt = solve(;workers=2,contour=true,spectral_charge=true,contour_span=span)
    @test alt.contour_span==span
    trial = alt.contour.spectral
    @test trial.method===:two_height && trial.physical_validation===:pending
    @test trial.consistent && trial.gauss.r_P<=1e-9
    @test trial.imaginary_L1<=1e-10 && maximum(trial.reference_L1)<=1e-10
    @test check.mu==alt.mu && check.potential==alt.potential
    @test all(x.report==y.report for (x,y) in zip(check.contour.rules,alt.contour.rules))
    for (i,rule) in enumerate(check.contour.rules)
        t = rule.report
        @test t.passed && t.free_count>=8 && t.profile_L1<=1e-10 && t.r_P<=1e-9
        @test count(row->row.index==i,calls)==length(t.history)
        @test abs(sum(t.by_ring)-1)<1e-10 && abs(t.number-1)<1e-10
        @test size(rule.used)==size(rule.fresh)==size(rule.previous)==(3,3,t.length,2)
        @test all(x->max(x.r_sigma,x.r_green)<=1e-8,t.history[end-7:end])
    end
    @testset "Переход с двух контуров и повтор свободного входа" begin
        advance(;initial=check,kw...) = LT.linked_matsubara_field(p,chain,initial;
            args...,stride=1,steps=12,workers=2,seed=.005,kw...)
        @test_throws ArgumentError advance(;initial=out)
        for bad in ((;steps=0),(;stride=0),(;stride=10000),(;free_steps=7),
                (;workers=0),(;seed=0.),(;grid=:refined))
            @test_throws ArgumentError advance(;bad...)
        end
        @test_throws ArgumentError LT._field_centres((;chain...,x=reverse(chain.x)),
            args.electrostatics.grids)
        @test advance(;max_dress=1,stride=-1).status===:zero_budget
        @test !LT._field_zero_dissipative(fill(1e-30im,1,1))
        starts = NamedTuple[]
        fromzero = NamedTuple[]
        direct = advance(;start_record=q->push!(starts,q),zero_record=q->push!(fromzero,q))
        anchor = advance(;lower_only=true,start_record=error,zero_record=error)
        @test anchor.status===:causal_seed && anchor.physical_validation===:pending
        @test isnothing(anchor.prepared) && isempty(anchor.history) && !hasproperty(anchor,:bridge)
        @test anchor.lower.used==direct.lower.used && anchor.lower.passed
        @test_throws ArgumentError advance(;lower_only=true,restart=(;))
        @test advance(;max_dress=1,lower_only=true).status===:zero_budget
        @testset "Одна тепловая пара и свободный шаг на всей квадратуре" begin
            area_step_tests(p,chain,args,check,direct.lower)
        end
        @test only(fromzero).anchor===only(starts).input
        @test only(fromzero).step==length(direct.bridge.free_zero.history)
        @test only(starts).source===:anchor && only(starts).mode===:prepare
        alternative = advance(;initial=alt,cell_charge=true)
        @test !hasproperty(direct,:cell_charge)
        @test isnothing(alternative.cell_charge.field)
        lines = alternative.cell_charge.zero.history
        @test length(lines)==6
        @test [x.step for x in lines]==collect(0:5)
        @test all(x->x.charge.closure<=1e-10,lines)
        @test all(x->x.status in (:conditional,:unresolved),lines)
        @test all(x->x.charge.first.physical_validation===:pending,lines)
        @test all(x->x.charge.second.physical_validation===:pending,lines)
        @test alternative.cell_charge.zero.physical_validation===:pending
        candidate = alternative.bridge.free_zero.initial.integrals.spectral
        @test candidate.consistent && candidate.physical_validation===:pending
        @test candidate.raw_L1>1e-10
        @test alternative.bridge.free_zero.first_charge_failure==direct.bridge.free_zero.first_charge_failure
        @test !alternative.bridge.free_zero.charge_passed
        @test alternative.history==direct.history
        @test all(t->!hasproperty(t.integrals,:spectral),alternative.bridge.free_zero.history)
        @test direct.status===:budget && direct.free_count==0 && !direct.resume
        @test direct.lower.passed && direct.bridge.passed && direct.bridge.minimum_psd>=-1e-10
        @test direct.bridge.zero_audit.passed && direct.bridge.kms<=1e-10
        @test length(direct.bridge.zero_audit.channel_kms)==5
        @test maximum(direct.bridge.zero_audit.channel_kms)<=1e-10
        free = direct.bridge.free_zero
        @test free.initial.step==0 && free.initial.mode===:anchor
        @test length(free.history)==free.measured_count==5
        @test [row.step for row in free.history]==1:5
        @test free.passed_count==count(q->q.numerical_passed,free.history)
        @test free.free_count==last(free.history).free_count
        @test all(q->q.free_count==(q.numerical_passed ? 1+(q.step==1 ? 0 :
            free.history[q.step-1].free_count) : 0),free.history)
        @test all(q->isfinite(q.flux),free.history)
        @test all(q->q.mode===:free && q.mu==check.mu && iszero(q.amount),free.history)
        @test free.diagnostic_only && !free.passed && free.field_start===:anchor
        @test free.first_failed_step==0 && free.first_charge_failure.step==0
        @test free.physical_validation===:pending && !free.charge_passed
        @test all(q->q.integrals.closure_L1<=1e-10,free.history)
        @test all(q->abs(q.direct_difference-q.integrals.contour_difference)<=1e-10,free.history)
        @test all(q->q.direct_number≈sum(q.integrals.I),free.history)
        @test all(q->q.number≈sum(q.integrals.T+q.integrals.D),free.history)
        @test all(q->q.r_green<1 && q.r_l<1 && q.r_u<1,free.history)
        # Повторяем первый переход непосредственно. Измеряем источники,
        # обе функции Грина и обе кинетики до какой-либо подгонки.
        (;electrostatics,thermal_energy,phonon_energy) = args
        op = LT._matsubara_scattering(p,phonon_energy,thermal_energy)
        centred = LT._field_centres(chain,electrostatics.grids)
        h = check.contour.rules[1].used
        ctx = LT._field_context(p,centred,check,op,direct.rule,thermal_energy,0,
            direct.lower.used,h,2)
        X = LT._field_initial(direct.lower.used,h,check.potential,ctx.w)
        bdd_cell_replay_tests(p,chain,args,check,direct.lower,X,direct.rule,direct.shift)
        base = LT._field_map(ctx,X,electrostatics)
        @testset "Фактический вход до подготовки" begin
            e=only(starts)
            @test e.step==1 && e.input==X && e.shift==direct.shift && e.rule==direct.rule
            @test e.state.transfer.amount==first(direct.history).amount
            @test e.state.errors.r_sigma==first(direct.history).r_sigma
            @test size(e.occupied)==size(e.empty)==size(e.upper)==(p.nz,e.rule.length,p.nk)
            @test LT._field_zero_next(free,base,X)===X
            @test_throws ArgumentError LT._field_zero_next((;passed=true,field_start=:anchor),base,X)
            # Успешный выбор проверяется как ветвь на реальном предложении,
            # независимо от непрошедшего физического критерия этого теста.
            good=(;passed=true,field_start=:fresh)
            proposed=LT._field_zero_next(good,base,X)
            @test proposed===base.fresh && proposed!=X
            c=LT._field_context(p,centred,check,op,direct.rule,thermal_energy,direct.shift,
                direct.lower.used,h,2)
            v=LT._field_map(c,X,electrostatics;fit=false)
            @test v.charge==e.raw
            @testset "Прямая подстановка после переноса заряда" begin
                for radial in (nothing, LT._field_ring_plan(c,electrostatics.grids,2))
                    a=LT._field_map(c,X,electrostatics;fit=true,radial)
                    @test !iszero(a.transfer.amount)
                    clean=LT._field_checkpoint_map(c,a.used,a.transfer,electrostatics,v.data,radial)
                    replay=LT._field_map(c,a.used,electrostatics;fit=false,previous=v.data,audit=false,radial)
                    @test clean.transfer==a.transfer
                    @test iszero(replay.transfer.amount)
                    @test clean.used===a.used && clean.fresh==replay.fresh
                    @test clean.data==replay.data && clean.errors==replay.errors
                    @test clean.charge==replay.charge && clean.currents==replay.currents
                end
            end
            @test isapprox(sum(e.raw.profile),e.raw.number;atol=1.e-14)
            direct_number=sum(sum(e.occupied[:,:,k])*p.wk[k] for k in 1:p.nk)*
                p.spin_degeneracy*e.rule.step/(2π*p.target_dimless)
            @test direct_number≈e.raw.direct_number atol=1e-12
            fresh_inputs=NamedTuple[]
            result=LT._field_iterate(c,proposed,electrostatics,1;first_map=q->push!(fresh_inputs,q))
            @test only(fresh_inputs).input===proposed && only(fresh_inputs).state===result.state
            @test only(fresh_inputs).raw==LT._field_map(c,proposed,electrostatics;fit=false).charge
            @test_throws ErrorException LT._field_iterate(c,X,electrostatics,1;
                first_map=q->error("ошибка записи"))
        end
        actual = LT._field_map(ctx,base.fresh,electrostatics;previous=base.data)
        first_free = first(free.history)
        @test all(k->getproperty(first_free,k)==getproperty(actual.errors,k),keys(actual.errors))
        @test first_free.integrals.I==actual.charge.zero_measure.I
        # Отдельный путь сохраняет измерение исходного заряда, даже
        # когда проверка второго интеграла разрешает новое U.
        replay_state(;kwargs...) = LT.linked_bdd_replay(p,chain,check,direct.lower;
            args...,stride=1,workers=2,kwargs...)
        events = Int[]
        function receive(q)
            @test size(q.L)==size(q.G)==size(q.P)==size(q.A)==(p.nz,direct.rule.length,p.nk)
            @test all(isfinite,q.G) && all(isfinite,q.A)
            @test norm(q.A-q.L-q.P) <= 1e-10*norm(q.A)
            push!(events,q.step)
        end
        feed = replay_state(;mode=:feedback,spectrum=receive)
        @test events==collect(0:length(feed.history)-1)
        full = replay_state(;mode=:step,state=X)
        green = replay_state(;mode=:dyson,state=X)
        integrated = replay_state(;mode=:integrate,state=X)
        @test full.charge==integrated.charge
        @test full.data.G==green.data.G && full.data.P==green.data.P
        @test full.changed===:none && iszero(full.transfer.amount)
        fixed = replay_state(;mode=:poisson,state=X,profile=full.charge.profile)
        @test fixed.U==full.fresh.U
        same = replay_state(;mode=:step,state=X,operator=(;alloy=copy(op.alloy)))
        @test same.fresh==full.fresh && same.changed===:alloy
        @test_throws ArgumentError replay_state(;mode=:step)
        @test_throws ArgumentError replay_state(;mode=:feedback,state=X)
        @test_throws ArgumentError replay_state(;mode=:step,state=X,operator=(;alloy=[NaN]))
        @test_throws ArgumentError replay_state(;mode=:step,state=X,operator=(;op.alloy,op.probes))
        @test_throws ArgumentError replay_state(;mode=:poisson,state=X,profile=[Inf])
        @test feed.physical_validation===:pending
        @test 1<=length(feed.history)<=6
        @test first(feed.history).raw.integrals==free.initial.integrals
        @test !first(feed.history).raw.charge_passed
        @test feed.status===:conditional ||
            (feed.status===:unresolved && !last(feed.history).applied)
        @test all(q->iszero(q.raw.amount),feed.history)
        for (i,q) in pairs(feed.history)
            @test q.step==i-1
            i>1 && @test q.cell.potential==feed.history[i-1].update
            q.applied || continue
            next,gtest=LT._field_poisson(electrostatics,q.cell.potential,p.target_dimless,
                q.cell.charge.first.profile)
            @test next==q.update && gtest==q.gauss
            @test q.cell.charge.first.consistent && q.cell.charge.second.consistent
        end
        @test_throws ArgumentError LT._field_zero_cell_feedback(ctx,check,
            (;X...,U=X.U.+1.e-3),electrostatics,thermal_energy)
        spectrum,optical = LT._field_zero_optical(ctx,actual)
        @test first_free.zero_audit==LT._field_zero_audit(ctx,actual;spectrum)
        @test optical==first_free.optical && optical.passed
        @test free.numerical_passed && free.free_count==5
        @test all(q->q.optical.passed && q.zero_audit.passed,free.history)
        @test direct.bridge.optical==free.initial.optical
        @test optical.jump.rcond<eps() && optical.identity<=1e-8
        @test optical.width.backward<=1e-10 && optical.jump.backward<=1e-10
        wrong = (;ctx...,w=(;ctx.w...,stride=1))
        @test_throws ArgumentError LT._field_zero_optical(wrong,actual)
        # Спектральная сумма в полосе вычисляется прежним прямым способом.
        @test first_free.check.spectral_error_by_ring==actual.check.spectral_error_by_ring
        # Один испорченный G нарушает прямой скачок даже при сохранённых L,P.
        g = copy(actual.data.G)
        g[1,1,1,1] += .02im
        broken = (;actual.data...,G=g)
        suspect = LT._zero_optical_report(broken,spectrum.A,spectrum.gamma,
            actual.data.G,actual.data.P)
        @test !suspect.passed && suspect.identity<=1e-8
        @test :optical_jump in LT._zero_optical_failures(suspect)
        @test :optical_replay in LT._zero_optical_failures(suspect)
        # Относительный дефект малейшей ненулевой ширины не скрывается
        # за малой абсолютной ошибкой обращения.
        lost = copy(spectrum.A)
        weight(j) = norm(view(lost,:,:,j))
        index = argmin(j->iszero(weight(j)) ? Inf : weight(j),
            CartesianIndices(size(lost)[3:4]))
        @test 0<weight(index)<eps()
        view(lost,:,:,index) .*= 1.01
        weak = LT._zero_optical_report(actual.data,lost,spectrum.gamma,
            actual.data.G,actual.data.P)
        @test weak.jump.backward<=1e-10 && weak.jump.residual<=1e-8
        @test !weak.passed && weak.identity>1e-3
        @test :optical_identity in LT._zero_optical_failures(weak)
        # Настоящий перенос между n,p нарушает KMS, сохраняя ширину и PSD.
        x = base.fresh
        change = 1e-4 .* x.p
        shifted = (;x...,n=x.n+change,p=x.p-change)
        @test shifted.n+shifted.p≈x.n+x.p
        bad = LT._field_map(ctx,shifted,electrostatics;previous=base.data)
        control = LT._field_bridge_measure(ctx,check,bad)
        @test control.optical.passed && !control.passed
        @test control.kms>1e-10 && control.minimum_psd>=-1e-10
        @test maximum(control.zero_audit.channel_kms)>1e-10
        @test control.zero_audit.fA>1e-8
        # Тёплая подмена возвращает ту же ширину, но иные кинетики.
        forced = LT._field_initial(LT._field_full_sigma(base.fresh),base.fresh.h,
            base.fresh.U,ctx.w)
        @test LT._field_full_sigma(forced)≈LT._field_full_sigma(base.fresh)
        @test forced.n!=base.fresh.n && forced.p!=base.fresh.p
        @test free.first_charge_failure.reason===:direct_number
        @test :profile_difference in free.initial.causes.integrals
        # Противоположные сдвиги в двух кольцах оставляют тот же лист
        # и плотность для Пуассона в каждой ячейке. Их видит только L¹.
        z = base.charge.zero_measure
        tilt = zeros(length(z.I))
        tilt[1],tilt[1+p.nz] = 1e-6,-1e-6
        direct_profile = vec(base.charge.by_ring)+tilt
        changed = (;z...,I=direct_profile,FA=z.T+tilt)
        charge = (;base.charge...,zero_measure=changed,direct_number=sum(direct_profile),
            direct_difference=norm(tilt,1))
        altered = (;base...,charge)
        q = LT._zero_integrals(ctx,check,altered,electrostatics)
        reasons = LT._zero_reasons(altered,0,direct.bridge,free.initial.upper,q)
        @test reasons.integrals==[:profile_difference] && q.closure_L1<=1e-10
        # Потеря диссипации одной верхней матрицы недопустима.
        bad_h = copy(base.fresh.h)
        bad_h[:,:,1,1] .*= -1
        high = LT._zero_upper(ctx,(;base...,fresh=(;base.fresh...,h=bad_h)))
        @test high.minimum_psd < -1e-10
        @test :upper_psd in LT._zero_reasons(base,0,direct.bridge,high,
            free.initial.integrals).numerical
        @test LT._zero_summary(free.initial,free.history[1:4]).status===:incomplete
        @test !isnothing(direct.history[11].prediction)
        @test all(x->x.mode===:prepare && abs(x.number-1)<1e-10,direct.history)
        trial = (;direct.rule,direct.shift,check.potential,check.mu,direct.lower,
            prepared=direct.state.used)
        @test_throws ArgumentError advance(;initial=(;check...,contour_span=span+1),restart=trial)
        short = (;direct.lower...,used=direct.lower.used[:,:,2:end,:])
        @test_throws ArgumentError advance(;restart=(;trial...,lower=short))
        captured,records = [],[]
        empty!(starts)
        empty!(fromzero)
        replay = advance(;steps=2,restart=trial,cell_charge=true,start_record=q->push!(starts,q),
            zero_record=q->push!(fromzero,q),
            free_record=(step,q,last)->push!(records,(step,copy(q.data.G),copy(q.fresh.n),last)),
            free_state=(step,used,final)->push!(captured,(step,copy(used.n),final)))
        @test only(fromzero).step==length(replay.bridge.free_zero.history)
        @test only(starts).source===:prepared && only(starts).mode===:replay
        @test only(starts).input===trial.prepared && only(starts).state.used===trial.prepared
        @test only(records)==(2,replay.state.data.G,replay.state.fresh.n,true)
        @test only(captured)==(2,replay.state.used.n,true)
        @test replay.resume && replay.status===:drift && replay.free_count==0
        states = (;initial=X,changed=direct.state.used,restart=replay.state.used)
        bdd_replay_cache_tests(p,chain,args,check,direct.lower,states;workers=2)
        @test replay.bridge.zero_audit==direct.bridge.zero_audit
        @test replay.bridge.optical==direct.bridge.optical
        @test replay.bridge.free_zero==free
        @test replay.cell_charge.zero.history==lines
        @test isnothing(replay.cell_charge.field)
        @test first(replay.history).mode===:replay && last(replay.history).mode===:free
        @test all(x->iszero(x.amount),replay.history)
        @test first(replay.history).current ≈ last(direct.history).current atol=1e-7
        @test replay.state.used.n ≈ direct.state.fresh.n rtol=1e-11
        @test_throws ArgumentError advance(;radial_order=2,restart=trial)
        radial_trial = (;trial...,radial_order=2)
        @test_throws ArgumentError advance(;restart=radial_trial)
        ring = advance(;steps=2,restart=radial_trial,radial_order=2)
        @test ring.radial_order==2 && ring.physical_validation===:pending
        @test first(ring.history).mode===:replay && last(ring.history).mode===:free
        @test ring.state.used.n != replay.state.used.n
        @test ring.state.check.r_identity<1e-8
        @test_throws ArgumentError advance(;stride=-1,restart=trial)
        @test_throws ArgumentError advance(;restart=(;trial...,mu=nextfloat(check.mu)))
    end
end
end
