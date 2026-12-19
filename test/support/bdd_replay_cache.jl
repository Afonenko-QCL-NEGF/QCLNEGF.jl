_replay_alias(x,buffers) = false
_replay_alias(x::AbstractArray,buffers) = any(a->Base.mightalias(x,a),buffers)
_replay_alias(x::Union{Tuple,NamedTuple},buffers) = any(a->_replay_alias(a,buffers),x)

# Общий малый вход. Первая и вторая точки взяты до и после подготовки.
# Третья получена из штатного повтора и следующего свободного шага.
function bdd_replay_cache_tests(p,chain,args,thermal,lower,states;workers=1)
    @testset "Полный повтор БДД и проверка ключа подготовки" begin
        events = NamedTuple[]
        trace = x -> push!(events,x)
        tolerances = (;sigma=1e-12,poisson=1e-7)
        max_bytes = 2^28
        cache = LT.LinkedBDDReplayCache(;max_bytes,block_size=7)
        run(state;kw...) = LT.linked_bdd_replay(p,chain,thermal,lower;args...,
            stride=1,workers,state,observe_cache=trace,kw...)
        reuse(state;kw...) = run(state;cache,tolerances,kw...)
        x = states.initial
        @test_throws ArgumentError LT.LinkedBDDReplayCache(;max_bytes=-1)
        @test_throws ArgumentError LT.LinkedBDDReplayCache(;max_bytes,block_size=0)
        @test_throws ArgumentError run(x;cache)
        @test_throws ArgumentError reuse(x;mode=:integrate)
        @test_throws ArgumentError reuse(x;operator=Dict(:alloy=>p.v.alloy))
        @test_throws ArgumentError reuse(x;operator=(;alloy=Any[p.v.alloy]))
        for t in ((;a=NaN),(;a=-1.),(;a=true),(;a=(;)),(;a=Inf))
            @test_throws ArgumentError reuse(x;tolerances=t)
        end
        ref = run(x)
        @test last(events).reason===:disabled
        @test isequal(reuse(x),ref)
        first_event = last(events)
        @test first_event.method===:direct && first_event.reason===:cold
        @test first_event.required_bytes==Base.summarysize(cache.entry)<=max_bytes
        @test first_event.block_size==7 && length(first_event.key)==64
        @test !isnothing(cache.entry) && isnothing(cache.entry.buffers.scatter.work)
        # Буферы итерации переиспользуются владельцем и меняются на месте.
        fixed = deepcopy(x)
        entry = cache.entry
        for state in states
            foreach(copyto!,values(fixed),values(state))
            direct = run(fixed)
            trial = reuse(fixed)
            @test isequal(trial,direct)
            @test LT._field_equations(trial)==LT._field_equations(direct)
            @test LT._field_numerical(trial)==LT._field_numerical(direct)
            @test last(events).hit && last(events).method===:prepared
            @test last(events).key==first_event.key && cache.entry===entry
        end
        originals = (values(x)...,values(fixed)...,lower.used,thermal.G,thermal.potential,
            thermal.contour.rules[1].used,p.v.la.covariance,chain.frame)
        @test !_replay_alias(cache.entry.buffers,originals)
        @test !isequal(x,states.changed) && !isequal(states.changed,states.restart)
        # При рестарте нет записей из предыдущего процесса.
        restarted = LT.LinkedBDDReplayCache(;max_bytes,block_size=7)
        ref_restart = run(states.restart)
        @test isequal(reuse(states.restart;cache=restarted),ref_restart)
        @test last(events).reason===:cold && last(events).key==first_event.key
        @test isequal(reuse(states.restart;cache=restarted),ref_restart)
        @test last(events).hit

        short = LT.LinkedBDDReplayCache(;max_bytes=first_event.required_bytes-1,block_size=7)
        @test isequal(reuse(x;cache=short),ref)
        @test isnothing(short.entry) && last(events).reason===:memory
        @test last(events).required_bytes==first_event.required_bytes
        short.entry = entry
        @test isequal(reuse(x;cache=short),ref)
        @test isnothing(short.entry) && last(events).reason===:memory
        stricter = (;tolerances...,sigma=1e-13)
        @test isequal(reuse(x;tolerances=stricter),ref)
        @test last(events).reason===:tolerances && last(events).key!=first_event.key
        @test isequal(reuse(x;tolerances=stricter),ref) && last(events).hit
        other = cache.entry
        @test isequal(reuse(x),ref) && last(events).reason===:tolerances
        # Заменённый заголовок при том же содержимом массива тоже отвергается.
        cache.entry = (;other...,keys=cache.entry.keys)
        @test isequal(reuse(x),ref) && last(events).reason===:corrupt

        # Внешний оператор меняется при неизменной форме. Исходный буфер
        # остаётся у владельца, в подготовке хранится независимая копия.
        operator = (;alloy=copy(p.v.alloy))
        @test isequal(reuse(x;operator),(;ref...,changed=:alloy))
        @test last(events).reason===:operator
        @test !Base.mightalias(operator.alloy,cache.entry.buffers.op.alloy)
        operator.alloy[2] += 1e-7
        altered = run(x;operator)
        @test !isequal(altered.fresh,ref.fresh)
        @test isequal(reuse(x;operator),altered) && last(events).reason===:operator
        @test isequal(reuse(x;operator),altered) && last(events).hit
        @test isequal(reuse(x),ref) && last(events).reason===:operator

        # Умышленно портим один внутренний элемент массива, сохранив оси.
        g = cache.entry.buffers.G
        g[length(g)÷3] += .01im
        @test isequal(reuse(x),ref) && last(events).reason===:corrupt
        @test cache.entry.buffers.G!==g
        grid = deepcopy(args.electrostatics.grids)
        grid.φ[2] = nextfloat(grid.φ[2])
        electrostatics = (;args.electrostatics...,grids=grid)
        @test isequal(reuse(x;electrostatics),ref) && last(events).reason===:input
        @test isequal(reuse(x),ref) && last(events).reason===:input
        # Полное чтение в том числе внутренней части опорной линии.
        changed = copy(lower.used)
        changed[length(changed)÷2] += 1e-10
        substitute = (;lower...,used=changed)
        shifted(c) = LT.linked_bdd_replay(p,chain,thermal,substitute;args...,
            workers,stride=1,state=x,cache=c,tolerances,observe_cache=trace)
        altered = shifted(nothing)
        @test isequal(shifted(cache),altered) && last(events).reason===:input
        @test isequal(shifted(cache),altered) && last(events).hit
        @test isequal(reuse(x),ref) && last(events).reason===:input

        # При попадании обязательны исходные проверки источников.
        bad = (;x...,U=fill(NaN,length(x.U)))
        @test_throws ArgumentError reuse(bad)
        @test isnothing(cache.entry) && !cache.busy[]
        @test isequal(reuse(x),ref) && last(events).reason===:cold
        @test_throws ArgumentError reuse(x;observe_cache=_ -> reuse(x))
        @test isnothing(cache.entry) && !cache.busy[]
    end
end
