function area_buffer(r,n,k,q)
    memory=Dict(key=>zeros(ComplexF64,r,r,n,k,q) for key in
        (:r,:n,:p,:h,:fresh_n,:fresh_p))
    block(name,j,l)=iszero(l) ? view(memory[name],:,:,:,:,j) : view(memory[name],:,:,:,l,j)
    put(name,j,l,a)=copyto!(block(name,j,l),a)
    readblock(name,j,l)=copy(block(name,j,l))
    return (;put,get=readblock),memory
end

function area_step_tests(p,chain,args,check,lower)
    advance(;kw...)=LT.linked_bdd_causal_step(p,chain,check,lower;
        args...,stride=1,workers=2,interpolation=:hermite5,kw...)
    @test_throws ArgumentError advance(;width_mix=.5)
    @test_throws ArgumentError advance(;area_order=2)
    @test_throws ArgumentError advance(;storage=(;))
    @test_throws ArgumentError advance(;area_rule=:midpoint)
    @test_throws ArgumentError advance(;area_stencil=7)
    @test_throws ArgumentError advance(;limiter=:other)
    @test_throws ArgumentError advance(;limiter=:continuous,interpolation=:linear)
    @test_throws ArgumentError advance(;thermal_scattering=:bad)
    seed=advance()
    @test seed.energy_groups.stride==0 && seed.energy_groups.n==seed.rule.length
    @test last(seed.energy_groups.shifts)==seed.rule.pad
    @test !hasproperty(seed.fresh,:energy_groups)
    @test !hasproperty(seed,:limiter) && !hasproperty(seed.fresh,:limiter)
    smooth=advance(;limiter=:continuous)
    @test smooth.limiter===smooth.fresh.limiter===:continuous
    @test smooth.fresh.n==seed.fresh.n && smooth.fresh.p==seed.fresh.p
    @test_throws ArgumentError advance(;restart=smooth.fresh)
    @test_throws ArgumentError advance(;restart=seed.fresh,limiter=:continuous)
    resumed=advance(;restart=smooth.fresh,limiter=:continuous,mode=:free)
    @test resumed.fresh.limiter===:continuous && resumed.metrics.roots==0
    @test resumed.used.n==smooth.fresh.n && resumed.used.p==smooth.fresh.p
    fast=advance(;thermal_scattering=:real)
    @test seed.energy_groups==fast.energy_groups==resumed.energy_groups
    @test fast.thermal_scattering===:real
    @test fast.fresh.n≈seed.fresh.n rtol=1e-11
    @test fast.fresh.p≈seed.fresh.p rtol=1e-11
    @test fast.data==seed.data && fast.fresh.U==seed.fresh.U
    @test fast.currents.current==seed.currents.current
    @test fast.currents.source==seed.currents.source
    @test abs(seed.currents.balance.fresh-fast.currents.balance.fresh)<1e-9
    @test fast.metrics.psd>=-1e-10 && fast.metrics.kms<=1e-10
    r,n,k=p.r,seed.rule.length,p.nk
    storage,a=area_buffer(r,n,k,4)
    apply(;kw...)=advance(;area_order=2,storage,restart=seed.fresh,kw...)
    @test_throws ArgumentError apply(;mode=:free)
    @test_throws ArgumentError apply(;width_mix=.5)
    @test_throws ArgumentError apply(;area_order=3)
    @test_throws ArgumentError apply(;area_stencil=7.)
    @test_throws ArgumentError apply(;area_stencil=6)
    @test_throws ArgumentError apply(;interpolation=:linear)
    @test_throws ArgumentError apply(;restart=(;seed.fresh...,U=seed.fresh.U.+1.))
    @test_throws ArgumentError apply(;restart=smooth.fresh)
    @test_throws ArgumentError apply(;limiter=:continuous)
    settled=apply(;limiter=:continuous,restart=smooth.fresh)
    @test settled.limiter===settled.fresh.limiter===:continuous
    @test abs(settled.metrics.I-1.)<1e-10
    target,held=area_buffer(r,n,k,4)
    paired=apply(;limiter=:continuous,restart=smooth.fresh,storage=target,thermal_scattering=:real)
    @test paired.thermal_scattering===:real && paired.fresh.limiter===:continuous
    @test paired.data==settled.data && paired.fresh.U==settled.fresh.U
    @test held[:fresh_n]≈a[:fresh_n] rtol=1.e-11
    @test held[:fresh_p]≈a[:fresh_p] rtol=1.e-11
    previous_smooth=(;settled.fresh...,storage.get,order=2)
    @test_throws ArgumentError apply(;storage=target,restart=previous_smooth,mode=:free)
    check_smooth=apply(;storage=target,restart=previous_smooth,mode=:free,limiter=:continuous)
    @test check_smooth.fresh.limiter===:continuous && check_smooth.metrics.roots==0
    @test held[:n]==a[:fresh_n] && held[:p]==a[:fresh_p]
    neutral=apply()
    @test all(u->u.weight>0 && abs(u.phase)<.5,neutral.nodes)
    @test sum(u->u.weight,neutral.nodes)≈1.
    @test 1<=neutral.metrics.roots<=20
    @test abs(neutral.metrics.I-1.)<1e-10
    @test neutral.metrics.rP<=1e-9
    @test abs(neutral.metrics.mean)<=1e-10
    @test neutral.metrics.kms<=1e-10
    @test neutral.metrics.psd>=-1e-10
    @test norm(neutral.data.FA+neutral.data.D-neutral.data.I,1)<1e-10
    @test norm(a[:fresh_n][:,:,:,:,1]-a[:fresh_n][:,:,:,:,4])>1e-8
    prev=(;neutral.fresh...,storage.get,order=2)
    fresh,b=area_buffer(r,n,k,4)
    test(;kw...)=apply(;storage=fresh,restart=prev,mode=:free,kw...)
    @test_throws ArgumentError test(;area_order=4)
    @test_throws ArgumentError test(;area_rule=:midpoint)
    @test_throws ArgumentError test(;area_stencil=7)
    @test_throws ArgumentError test(;restart=(;prev...,get=(i,j,k)->[0.]))
    @test_throws ArgumentError test(;limiter=:continuous)
    next=test()
    for out in (seed,fast,neutral,next)
        @test out.energy_groups==seed.energy_groups
        @test maximum(abs,out.currents.equation)<1e-6
        @test all(LT._field_balances(out.currents.balance))
        @test out.currents.maximum_current<=.05
    end
    @test next.metrics.roots==0
    @test next.used.U==neutral.fresh.U && next.used_mu==neutral.used_mu
    @test next.nodes==neutral.nodes
    @test b[:n]==a[:fresh_n] && b[:p]==a[:fresh_p]
    @test next.metrics.kms<=1e-10 && next.metrics.psd>=-1e-10
    @test next.metrics.I≈sum(next.data.I)
    @test next.metrics.H≈sum(next.data.T+next.data.D)
    @test next.metrics.L1≈norm(next.data.T+next.data.D-next.data.I,1)
    @test norm(next.data.FA+next.data.D-next.data.I,1)<1e-10
    @test norm(b[:r][:,:,:,:,1]-b[:r][:,:,:,:,4])>1e-8
    @test norm(b[:h][:,:,:,:,1]-b[:h][:,:,:,:,4])>1e-8
    a[:fresh_n][1,1,1,1,1]=NaN
    @test_throws ArgumentError test()
    options=(;area_rule=:midpoint,area_stencil=7)
    mid=apply(;options...)
    @test abs(mid.metrics.I-1.)<1e-10
    @test mid.metrics.rP<=1e-9
    @test mid.nodes==LT.linked_bdd_causal_nodes(2;area_rule=:midpoint)
    input=(;mid.fresh...,storage.get,order=2,options...)
    @test_throws ArgumentError test(;restart=input)
    step=test(;restart=input,options...)
    @test step.metrics.roots==0 && step.used_mu==mid.used_mu
    @test step.used.U==mid.fresh.U
    @test b[:n]==a[:fresh_n] && b[:p]==a[:fresh_p]
    @test step.metrics.kms<=1e-10 && step.metrics.psd>=-1e-10
    @test norm(step.data.FA+step.data.D-step.data.I,1)<1e-10
    @testset "Полевой сдвиг на общей энергетической мере" begin
        @test_throws ArgumentError advance(;mode=:driven,restart=seed.fresh)
        @test_throws ArgumentError test(;mode=:driven)
        fieldbuf,fielddata=area_buffer(r,n,k,4)
        afterbuf,afterdata=area_buffer(r,n,k,4)
        drive(;kw...)=test(;mode=:driven,storage=fieldbuf,restart=input,options...,
            verify_transfer=true,kw...)
        @test_throws ArgumentError drive(;width_mix=.5)
        @test_throws ArgumentError drive(;thermal_scattering=:real)
        @test_throws ArgumentError drive(;prepare_charge=true,verify_transfer=false)
        @test_throws ArgumentError drive(;prepare_charge=true,mode=:free)
        @test_throws ArgumentError drive(;prepare_charge=true,mode=:neutral)
        @test_throws ArgumentError drive(;prepare_charge=1)
        @test_throws ArgumentError drive(;prepare_steps=3,prepare_history=3,prepare_metric=:root)
        grid=LT._thermal_contour_grid(check,p,args.thermal_energy,args.phonon_energy)
        for sign in (-1,1)
            first_step=drive(;stride=sign)
            shift=sign*grid.stride
            groups=first_step.energy_groups
            @test groups.stride==shift && groups.n==first_step.rule.length
            @test groups.active==mid.energy_groups.active && groups.shifts==mid.energy_groups.shifts
            @test groups.groups==groups.period==grid.stride
            @test groups.labels==collect(1:grid.stride)
            @test first_step.drive_shift==first_step.fresh.drive_shift==shift
            @test first_step.voltage==first_step.rule.step*shift
            @test first_step.transfer.stride==shift && first_step.transfer.passed
            @test first_step.metrics.roots==0 && first_step.used_mu==mid.used_mu
            @test first_step.used.U==mid.fresh.U
            @test fielddata[:n]==a[:fresh_n] && fielddata[:p]==a[:fresh_p]
            @test fielddata[:h]==b[:h] && fielddata[:r]==b[:r]
            @test first_step.metrics.jump<=1e-10 && first_step.metrics.psd>=-1e-10
            @test first_step.metrics.kms>step.metrics.kms
            @test norm(first_step.data.I-first_step.data.FA-first_step.data.D,1)<1e-10
            @test length(first_step.currents.current)==p.nz+1
            @test first_step.currents.balance.field≈first_step.voltage*p.energy_scale_eV*first_step.currents.current[1] atol=1e-12
            prior=(;first_step.fresh...,fieldbuf.get,order=2,options...)
            for mode in (:neutral,:free)
                @test_throws ArgumentError test(;mode,restart=prior,storage=afterbuf,options...)
            end
            @test_throws ArgumentError drive(;stride=-sign,restart=prior,storage=afterbuf)
            second_step=drive(;stride=sign,restart=prior,storage=afterbuf)
            @test second_step.transfer.passed && second_step.used.U==first_step.fresh.U
            @test afterdata[:n]==fielddata[:fresh_n] && afterdata[:p]==fielddata[:fresh_p]
            replay=drive(;stride=sign,restart=prior,storage=afterbuf,verify_transfer=false)
            @test replay.energy_groups==second_step.energy_groups==first_step.energy_groups
            @test replay.metrics==second_step.metrics && replay.currents==second_step.currents
            fixed=drive(;stride=sign,prepare_charge=true)
            @test fixed.transfer.correction && fixed.transfer.passed
            q=fixed.transfer.charge
            @test q.before≈first_step.metrics.I-1 atol=1e-11
            @test q.raw_n≈first_step.metrics.wn atol=1e-11
            @test q.raw_p≈first_step.metrics.wp atol=1e-11
            @test abs(q.amount)<=1 && abs(q.before+q.response*q.amount)<=1e-14
            @test abs(fixed.metrics.I-1)<=1e-10 && fixed.metrics.psd>=-1e-10
            @test fixed.used_mu==mid.used_mu && fixed.used.U==mid.fresh.U
            @test fielddata[:h]==b[:h] && fielddata[:r]==b[:r]
            @test fielddata[:n]+fielddata[:p]≈a[:fresh_n]+a[:fresh_p] rtol=2e-15
            again=drive(;stride=sign,prepare_charge=true)
            @test again.metrics==fixed.metrics && again.transfer==fixed.transfer
            parent=(;fixed.fresh...,fieldbuf.get,order=2,options...)
            free=drive(;stride=sign,restart=parent,storage=afterbuf)
            @test !free.transfer.correction && !hasproperty(free.transfer,:charge)
            @test free.transfer.passed && free.used.U==fixed.fresh.U
            @test afterdata[:n]==fielddata[:fresh_n] && afterdata[:p]==fielddata[:fresh_p]
            @test !hasproperty(first_step,:drive_boundary)
            for boundary in (:shared,:window_paired,:shared_paired)
                x=drive(;stride=sign,drive_boundary=boundary)
                @test x.drive_boundary===x.fresh.drive_boundary===boundary
                @test x.transfer.passed && iszero(x.metrics.roots)
                @test x.used.U==mid.fresh.U && x.used_mu==mid.used_mu
                @test fielddata[:n]==a[:fresh_n] && fielddata[:p]==a[:fresh_p]
                if boundary!==:window_paired
                    @test x.currents.balance.seam_L1<1e-6
                    @test abs(x.currents.balance.collision_used)<1e-6
                end
                if boundary!==:shared
                    @test abs(x.currents.balance.collision_fresh)<1e-6
                end
                prev=(;x.fresh...,fieldbuf.get,order=2,options...)
                @test_throws ArgumentError drive(;stride=sign,restart=prev,storage=afterbuf)
                second=drive(;stride=sign,restart=prev,storage=afterbuf,drive_boundary=boundary)
                @test second.transfer.passed && second.used.U==x.fresh.U
                @test afterdata[:n]==fielddata[:fresh_n] && afterdata[:p]==fielddata[:fresh_p]
                again=drive(;stride=sign,restart=prev,storage=afterbuf,drive_boundary=boundary)
                @test again.metrics==second.metrics && again.currents==second.currents
            end
            normalized=drive(;stride=sign,drive_boundary=:shared_paired,prepare_charge=true)
            @test normalized.transfer.correction && normalized.transfer.passed
            @test abs(normalized.metrics.I-1)<=1e-10
            @test fielddata[:n]+fielddata[:p]≈a[:fresh_n]+a[:fresh_p] rtol=2e-15
        end
    end
    @test_throws ArgumentError test(;restart=input,options...,width_mix=.5)
    mixed(;kw...)=test(;restart=input,options...,mode=:neutral,kw...)
    for α in (0.,-1.,1.5,true,NaN,Inf)
        @test_throws ArgumentError mixed(;width_mix=α)
    end
    @test_throws ArgumentError test(;restart=input,options...,thermal_scattering=:real)
    faststore,f=area_buffer(r,n,k,4)
    previous=deepcopy(a)
    for α in (.5,.25)
        state=mixed(;width_mix=α)
        @test state.width_mix===α
        fast=mixed(;width_mix=α,storage=faststore,thermal_scattering=:real)
        @test fast.thermal_scattering===:real && fast.width_mix===α
        @test f[:fresh_n]≈b[:fresh_n] rtol=1.e-11
        @test f[:fresh_p]≈b[:fresh_p] rtol=1.e-11
        @test fast.metrics.psd>=-1e-10 && fast.metrics.kms<=1e-10
        @test fast.data==state.data && fast.fresh.U==state.fresh.U
        @test state.metrics.kms<=1e-10 && state.metrics.psd>=-1e-10
        @test abs(state.metrics.I-1.)<1e-10 && state.metrics.rP<=1e-9
        expected=(1-α)*(a[:n]+a[:p])+α*(a[:fresh_n]+a[:fresh_p])
        @test norm(b[:n]+b[:p]-expected)<=1e-12norm(expected)
        @test a==previous
    end
    @test_throws ArgumentError test(;restart=input,options...,prepare_steps=1)
    @test_throws ArgumentError mixed(;prepare_steps=1,prepare_history=2)
    @test_throws ArgumentError mixed(;prepare_steps=1,width_mix=.5)
    @test_throws ArgumentError mixed(;prepare_steps=1,area_refine=true)
    @test_throws ArgumentError mixed(;prepare_steps=true)
    @test_throws ArgumentError mixed(;prepare_steps=-1)
    @test_throws ArgumentError mixed(;prepare_steps=1,prepare_history=-1)
    seen=NamedTuple[]
    prepstore=(;faststore...,prepare=v->push!(seen,deepcopy(v)))
    direct=mixed(;prepare_steps=1,storage=prepstore)
    item=only(seen)
    @test only(direct.preparation.log)==item.row
    @test item.backtracks==0
    @test abs(item.row.Iold-step.metrics.I)<1e-10
    @test abs(item.row.I-1)<1e-10 && abs(direct.metrics.I-1)<1e-10
    @test item.row.residual>0 && item.row.c==[1.] && !item.row.accepted
    @test direct.metrics.rP<=1e-9 && direct.metrics.kms<=1e-10
    @test item.state.U≈.5*(mid.fresh.U+item.out.U)
    # Отдельная подстановка обеих кинетик при том же μ и U.
    rerun,actual=area_buffer(r,n,k,4)
    function actual_sources(name,j,l)
        A=storage.get(:fresh_n,j,l)+storage.get(:fresh_p,j,l)
        rule=(;mid.rule...,phase=mid.rule.phase+mid.nodes[j].phase)
        w=LT._field_split_weights(rule,item.out.mu,args.thermal_energy,0)
        weights=name===:fresh_n ? w.f : w.fb
        for (i,e) in enumerate(w.centre)
            @views A[:,:,i].*=weights[e]
        end
        return A
    end
    ref=(;input...,get=actual_sources,mu=item.out.mu)
    control=test(;restart=ref,options...,storage=rerun)
    @test abs(control.metrics.I-item.row.I)<1e-10
    @test norm(vec(sum(control.data.I;dims=2))-item.out.profile,1)<1e-10
    @test norm(control.fresh.U-item.out.U,Inf)<1e-10
    expected=.5*(a[:fresh_n]+a[:fresh_p]+actual[:fresh_n]+actual[:fresh_p])
    @test norm(f[:n]+f[:p]-expected)<=1e-10norm(expected)
    empty!(seen)
    accelerated=mixed(;prepare_steps=3,prepare_history=2,storage=prepstore)
    @test length(seen)==length(accelerated.preparation.log)==3
    @test first(seen).row.Iold==item.row.Iold
    @test any(x->x.row.accepted,seen)
    @test all(x->0<=x.backtracks<=4,seen)
    @test all(x->abs(sum(x.row.c)-1)<1e-12 && x.row.psd>=-1e-10,seen)
    @test accelerated.metrics.kms<=1e-10 && accelerated.metrics.psd>=-1e-10
    @test abs(accelerated.metrics.I-1)<1e-10 && accelerated.metrics.rP<=1e-9
    @test a==previous
    repeated=(;accelerated.fresh...,faststore.get,order=2,options...)
    free=test(;restart=repeated,options...,storage=rerun)
    @test !hasproperty(free,:preparation) && free.used_mu==accelerated.used_mu
    @test actual[:n]==f[:fresh_n] && actual[:p]==f[:fresh_p]
    @test_throws ArgumentError mixed(;prepare_steps=1,prepare_metric=:joint)
    @test_throws ArgumentError mixed(;prepare_steps=1,prepare_metric=:guarded)
    @test_throws ArgumentError mixed(;prepare_steps=2,prepare_history=2,prepare_metric=:other)
    empty!(seen)
    together=mixed(;prepare_steps=3,prepare_history=2,prepare_metric=:joint,storage=prepstore)
    @test first(seen).state==item.state
    @test first(seen).row.Iold==item.row.Iold
    @test first(seen).row.dU≈norm(item.out.U-mid.fresh.U,Inf)
    @test all(v->all(x->isfinite(x) && x>=0,
        (v.row.wn_thermal,v.row.wp_thermal,v.row.profile_L1)),seen)
    @test any(i->seen[i].row.c!=accelerated.preparation.log[i].c,2:3)
    @test together.metrics.kms<=1e-10 && together.metrics.psd>=-1e-10
    @test abs(together.metrics.I-1)<1e-10 && together.metrics.rP<=1e-9
    start=(;together.fresh...,faststore.get,order=2,options...)
    check_free=test(;restart=start,options...,storage=rerun)
    @test check_free.used_mu==together.used_mu && check_free.metrics.roots==0
    @test actual[:n]==f[:fresh_n] && actual[:p]==f[:fresh_p] && a==previous
    @test test(;restart=start,options...,storage=rerun).metrics==check_free.metrics
    @testset "Поиск μ по контуру и сохранение обеих свободных инжекций" begin
        contour_store,cm=area_buffer(r,n,k,4)
        history=NamedTuple[]
        function prepare(;kw...)
            work=(;contour_store...,prepare=x->push!(history,deepcopy(x)))
            mixed(;storage=work,contour_charge=true,prepare_steps=2,
                prepare_history=2,prepare_metric=:contour,kw...)
        end
        @test_throws ArgumentError prepare(;contour_charge=false)
        @test_throws ArgumentError prepare(;contour_charge=1)
        @test_throws ArgumentError prepare(;prepare_metric=:joint)
        @test_throws ArgumentError prepare(;prepare_history=0)
        @test_throws ArgumentError prepare(;thermal_scattering=:real)
        @test_throws ArgumentError prepare(;area_rule=:gauss)
        @test_throws ArgumentError prepare(;area_refine=true)
        @test_throws ArgumentError prepare(;width_mix=.5)
        @test_throws ArgumentError test(;restart=input,options...,contour_charge=true)
        @test_throws ArgumentError prepare(;restart=(;input...,mu=input.mu+args.thermal_energy))
        @test isempty(history)
        result=prepare()
        @test result.contour_charge===result.fresh.contour_charge===true
        @test length(history)==2 && [x.row for x in history]==result.preparation.log
        @test result.metrics.roots==0 && result.metrics.kms<=1.e-10
        @test result.used.U==last(history).state.U && result.used_mu==last(history).state.mu
        for event in history
            row=event.row
            c=row.contour
            @test c.side_order==8 && isfinite(c.side_bound)
            @test abs(c.T+c.B+c.left+c.right-row.I)<1.e-10
            @test abs(row.I-1)<=1.e-10 && row.I≈sum(event.out.profile)
            @test isfinite(c.direct_I) && c.direct_L1>=0
        end
        function check_contour(out)
            c=out.contour
            @test size(c.left)==size(c.right)==(p.nz,p.nk)
            @test c.profile==vec(sum(out.data.T+out.data.D+c.left+c.right;dims=2))
            @test c.Q==sum(c.profile)
            @test c.direct_rP==out.metrics.rP && c.direct_dU==out.metrics.dU
            @test c.direct_mean==out.metrics.mean && c.side_order==8
            direct=vec(sum(out.data.I;dims=2))
            expected,G=LT._field_poisson(args.electrostatics,out.used.U,p.target_dimless,c.profile)
            original,_=LT._field_poisson(args.electrostatics,out.used.U,p.target_dimless,direct)
            @test c.direct_U==original && out.fresh.U==expected
            @test c.rP==G.r_P && c.mean==G.mean && c.dU==G.delta_U
        end
        check_contour(result)
        parent=(;result.fresh...,contour_store.get,order=2,options...)
        @test_throws ArgumentError test(;restart=parent,options...,storage=rerun)
        # Небольшая нетепловая доля не меняет Γ. Свободный шаг обязан
        # сохранить её и отразить в D. Подстановка fΓ здесь была бы ошибкой.
        cm[:fresh_p].+=.01cm[:fresh_n]
        cm[:fresh_n].*=.99
        unmodified=(;U=parent.U,mu=parent.mu,parent.get,order=2,options...)
        base=test(;restart=unmodified,options...,storage=rerun)
        co,readback=area_buffer(r,n,k,4)
        free=test(;restart=parent,options...,storage=co,contour_charge=true)
        check_contour(free)
        @test free.used_mu==result.used_mu && free.used.U==result.fresh.U
        @test free.metrics.roots==0 && free.metrics.kms>1.e-10
        @test readback[:n]==cm[:fresh_n] && readback[:p]==cm[:fresh_p]
        @test free.metrics==base.metrics && free.data==base.data && free.currents==base.currents
        @test free.contour.direct_U==base.fresh.U && readback==actual
        @test a==previous
    end
    @test_throws ArgumentError mixed(;prepare_steps=3,prepare_history=2,prepare_metric=:root)
    @test_throws ArgumentError mixed(;prepare_steps=3,prepare_history=3,prepare_metric=:root,
        thermal_scattering=:real)
    reference=mixed(;storage=rerun)
    empty!(seen)
    closed=mixed(;prepare_steps=3,prepare_history=3,prepare_metric=:root,storage=prepstore)
    rows=closed.preparation.log
    @test 1<=length(rows)<=4 && rows==[item.row for item in seen]
    @test first(rows).direction===:initial && last(rows).status in (:sources,:stalled,:limit)
    for name in (:I,:wn,:wp,:width)
        @test first(rows)[name]≈reference.metrics[name] atol=1e-10
        @test last(rows)[name]==closed.metrics[name]
    end
    score(v)=max(v.wn,v.wp,v.width)
    for j in 2:length(rows)
        @test rows[j].status===:stalled ? score(rows[j])==score(rows[j-1]) :
            score(rows[j])<score(rows[j-1])
    end
    @test all(v->max(v.kms,v.jump,abs(v.I-1))<=1.e-10 && v.rP<=1.e-9,rows)
    closed_input=(;closed.fresh...,faststore.get,order=2,options...)
    closed_free=test(;restart=closed_input,options...,storage=rerun)
    @test closed_free.used.U==closed.fresh.U && closed_free.used_mu==closed.used_mu
    @test actual[:n]==f[:fresh_n] && actual[:p]==f[:fresh_p] && a==previous
    twice,refined=area_buffer(r,n,k,8)
    double_step(;kw...)=mixed(;storage=twice,area_order=4,area_refine=true,kw...)
    @test_throws ArgumentError double_step(;area_refine=false)
    @test_throws ArgumentError double_step(;area_order=8)
    @test_throws ArgumentError double_step(;mode=:free)
    @test_throws ArgumentError double_step(;width_mix=.5)
    @test_throws ArgumentError double_step(;area_rule=:gauss)
    @test_throws ArgumentError double_step(;restart=seed.fresh)
    @test_throws ArgumentError double_step(;area_refine=1)
    @test_throws ArgumentError mixed(;compare_refinement=true)
    frozen=double_step(;compare_refinement=true)
    fine=double_step()
    @test frozen.metrics==fine.metrics && frozen.frozen.mu==mid.fresh.mu && frozen.frozen.U==mid.fresh.U
    @test frozen.frozen.L1==norm(frozen.frozen.coarse-frozen.frozen.fine,1)
    @test frozen.frozen.coarse≈vec(sum(step.data.I;dims=2)) atol=1e-10
    @test fine.area_refine && length(fine.nodes)==8 && fine.metrics.roots>0
    @test abs(fine.metrics.I-1.)<1e-10 && fine.metrics.rP<=1e-9
    @test fine.metrics.kms<=1e-10 && fine.metrics.psd>=-1e-10
    @test norm(fine.data.FA+fine.data.D-fine.data.I,1)<1e-10
    @test a==previous
    follow,returned=area_buffer(r,n,k,8)
    refined_input=(;fine.fresh...,twice.get,order=4,options...)
    free_step=test(;restart=refined_input,options...,area_order=4,storage=follow)
    @test_throws ArgumentError advance(;verify_transfer=true)
    @test_throws ArgumentError double_step(;verify_transfer=true)
    witness=test(;restart=refined_input,options...,area_order=4,storage=follow,verify_transfer=true)
    @test witness.transfer.passed && !witness.transfer.correction && witness.transfer.stride==0
    @test [x.j for x in witness.transfer.rows]==collect(1:8)
    @test witness.data==free_step.data && witness.fresh.U==free_step.fresh.U
    @test free_step.metrics.roots==0 && free_step.used_mu==fine.used_mu
    @test free_step.used.U==fine.fresh.U
    @test returned[:n]==refined[:fresh_n] && returned[:p]==refined[:fresh_p]
    @testset "Повторный корень на удвоенной мере и пять прямых возвратов" begin
        # Подготовка на четырёх позициях не переносит историю на восемь.
        refined_root=double_step(;restart=closed_input,compare_refinement=true)
        @test refined_root.frozen.mu==closed.fresh.mu
        source=(;refined_root.fresh...,twice.get,order=4,options...)
        direct8(;kw...)=test(;restart=source,options...,area_order=4,storage=follow,
            verify_transfer=true,kw...)
        before=direct8()
        rootstore,rootdata=area_buffer(r,n,k,8)
        updated=test(;restart=source,options...,area_order=4,mode=:neutral,
            prepare_steps=3,prepare_history=3,prepare_metric=:root,storage=rootstore)
        @test first(updated.preparation.log).direction===:initial
        @test updated.metrics.roots>0 && abs(updated.metrics.I-1)<=1e-10
        @test updated.metrics.rP<=1e-9
        # Следующий шаг берёт обе фактические инжекции из предыдущего.
        prev_support,prev_data=rootstore,rootdata
        prior=updated
        for j in 1:5
            start8=(;prior.fresh...,prev_support.get,order=4,options...)
            next8,buf=area_buffer(r,n,k,8)
            q=direct8(;restart=start8,storage=next8)
            @test q.metrics.roots==0 && q.used_mu==prior.fresh.mu && q.used.U==prior.fresh.U
            @test buf[:n]==prev_data[:fresh_n] && buf[:p]==prev_data[:fresh_p]
            @test q.transfer.passed && !q.transfer.correction
            if j==1
                again=direct8(;restart=start8)
                @test again.metrics==q.metrics && again.currents==q.currents
                @test returned==buf
            end
            @info "Решение на удвоенной мере" j frozen=refined_root.frozen.L1 initial=before.metrics.I I=q.metrics.I L1=q.metrics.L1 rP=q.metrics.rP
            prior,prev_support,prev_data=q,next8,buf
        end
    end
    a[:n][1,1,1,1,1]=-2.
    @test_throws ArgumentError mixed(;width_mix=.5)
    @test test(;restart=input,options...).metrics.roots==0
end
