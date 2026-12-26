# Малый проверенный вход с обеими тепловыми линиями. Все обращения
# идут через публичный повтор. Кандидат и его контроли имеют одинаковое
# правило для r, нижних источников, прямого Пуассона и следующего входа.
function bdd_cell_replay_tests(p,chain,args,thermal,lower,X,rule,shift)
    @testset "Полное продолжение, обрыв и второй шаг БДД" begin
        x = (;X.n,X.p,X.U)
        original = deepcopy(x)
        run(state;geometry=chain,anchor=lower,kw...) =
            LT.linked_bdd_replay(p,geometry,thermal,anchor;args...,stride=1,
                workers=2,state,cell_continuation=:full,kw...)
        for bad in ((;mode=:dyson),(;mode=:integrate),(;mode=:feedback),
                (;cell_continuation=:other),(;measure=identity),
                (;operator=(;alloy=copy(p.v.alloy))),
                (;cache=LT.LinkedBDDReplayCache(;max_bytes=2^23)))
            @test_throws ArgumentError run(x;bad...)
        end
        @test_throws ArgumentError run(X)
        @test_throws ArgumentError run((;x...,U=fill(NaN,length(x.U))))
        @test_throws DimensionMismatch run((;x...,p=x.p[:,:,2:end,:]))
        for options in ((;stride=1,radial_order=0,drive_boundary=:window_paired),
                (;stride=-1,radial_order=2,drive_boundary=:shared_paired))
            events = NamedTuple[]
            trial(state;kw...) = run(state;options...,kw...)
            cut = trial(x;cell_continuation=:cut)
            pad = trial(x;cell_continuation=:pad)
            full = trial(x;observe_cache=z->push!(events,z))
            @test only(events).method===:direct && !only(events).hit
            @test full.changed===:cell_continuation && full.cell_continuation===:full
            @test full.drive_boundary===options.drive_boundary && full.radial_order==options.radial_order
            @test full.physical_validation===:pending && iszero(full.transfer.amount)
            @test (cut.cell.depth,pad.cell.depth,full.cell.depth)==
                (0,rule.pad,rule.pad+abs(shift)*(chain.periods÷2))
            @test full.used.n===x.n && full.used.p===x.p && full.used.U===x.U
            @test size(full.cell.green)==(p.r,p.r,rule.length+2rule.pad,p.nk)
            @test full.cell.green[:,:,rule.pad+1:rule.pad+rule.length,:]==full.data.Y
            for other in (cut,pad)
                @test other.used==full.used
                @test other.data.G==full.data.G && other.data.L==full.data.L && other.data.P==full.data.P
                @test other.fresh.n==full.fresh.n && other.fresh.p==full.fresh.p
                @test other.profile==full.profile && other.charge.direct_number==full.charge.direct_number
                @test other.fresh.U==full.fresh.U && other.gauss==full.gauss
                @test other.cell.h==full.cell.h
                @test other.cell.green!=full.cell.green
                @test other.restart.input_sha256!=full.restart.input_sha256
            end
            # На том же r,h вариант :cut воспроизводит исходный оператор.
            # В нём по умолчанию в fresh.U записывается решение по T+D.
            native = trial(cut.used;cell_continuation=:native)
            @test native.data==cut.data && native.charge==cut.charge
            @test native.fresh.h==cut.fresh.h && native.fresh.r==cut.fresh.r
            @test native.fresh.U==cut.complement.U
            @test !hasproperty(native,:cell) && !hasproperty(native,:restart)
            direct = LT.linked_bdd_replay(p,chain,thermal,lower;args...,stride=options.stride,
                mode=:poisson,state=full.used,profile=full.profile)
            @test direct.U==full.fresh.U
            # Вход второго шага содержит обе новые инжекции и фактический U.
            # Независимый старт от тех же массивов должен дать то же состояние.
            z = full.restart
            @test z.n===full.fresh.n && z.p===full.fresh.p && z.U===full.fresh.U
            @test length(z.input_sha256)==length(z.state_sha256)==64
            next = trial(deepcopy(z))
            @test next.used.n==z.n && next.used.p==z.p && next.used.U==z.U
            @test next.used.h==full.cell.h
            @test maximum(abs,next.used.h-full.fresh.h)==full.cell.h_maximum
            @test full.cell.h_relative==LT._field_norm_ratio(next.used.h,full.fresh.h,p.wk)
            @test isequal(next,trial((;z.n,z.p,z.U)))
            @test_throws ArgumentError trial(z;cell_continuation=:native)
            @test_throws ArgumentError trial(z;cell_continuation=:pad)
            @test_throws ArgumentError trial(z;stride=-options.stride)
            @test_throws ArgumentError trial(z;radial_order=1)
            @test_throws ArgumentError trial(z;geometry=(;chain...,periods=chain.periods+2))
            @test_throws ArgumentError trial((;z...,state_sha256=repeat("0",64)))
            damaged = deepcopy(z)
            damaged.U[1] = nextfloat(damaged.U[1])
            @test_throws ArgumentError trial(damaged)
            relabelled = (;pad.restart...,cell_continuation=:full)
            @test_throws ArgumentError trial(relabelled)
            grids = deepcopy(args.electrostatics.grids)
            grids.x[2] += 1.e-6
            @test_throws ArgumentError trial(z;electrostatics=(;args.electrostatics...,grids))
            altered = copy(lower.used)
            altered[length(altered)÷2] += 1.e-10
            @test_throws ArgumentError trial(z;anchor=(;lower...,used=altered))
        end
        @test x==original
    end
end
