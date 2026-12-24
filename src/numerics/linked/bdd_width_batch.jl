# Свободная подстановка читает обе инжекции прошлого поколения.
# Копируем до следующего обращения к читателю с временным буфером.
function _width_batch_injections!(out,injections,positions,rule,workers)
    for (l,j) in enumerate(positions)
        for (dest,key) in ((out.n,:fresh_n),(out.p,:fresh_p))
            A=injections(key,j)
            B=view(dest,:,:,:,l)
            A isa AbstractArray{ComplexF64,3} && axes(A)==axes(B) ||
                throw(ArgumentError("неверные оси инжекции $key позиции $j"))
            copyto!(B,A)
        end
    end
    _field_injection_axes(out.n,out.p,rule.y,workers)
end

function _width_batch_lines!(out,row,positions,q,refine)
    for (l,pos) in enumerate(positions)
        if refine
            row.shift==(isodd(pos) ? -.25 : .25) || continue
        end
        j=refine ? cld(pos,2) : pos
        for (c,(a,b)) in enumerate(row.entries),e in axes(out.r,3)
            t=j+q*(e-1)
            r=row.R[t,c]
            out.r[a,b,e,l]=r
            out.h[a,b,e,l]=row.H[t,c]
            if a!=b
                out.r[b,a,e,l]=conj(r)
                out.h[b,a,e,l]=row.Hji[t,c]
            end
            width=row.width[t,c]
            if refine
                # До первого заполнения буфер n свободен.
                out.n[a,b,e,l]=width
                a==b || (out.n[b,a,e,l]=conj(width))
            elseif out.n[a,b,e,l]+out.p[a,b,e,l]!=width
                throw(ArgumentError("инжекции позиции $pos не воспроизводят Γ на узле $e"))
            end
        end
    end
    return nothing
end

# Как в _area_refine! и _area_one!, сначала заселяем Γ при прежнем μ,
# затем именно сумму полученных матриц при новом μ. Одна замена на
# f(μ)Γ может изменить округление как матрицы, так и интеграла числа.
function _width_batch_occupy!(out,positions,rule,kT,previous_mu,mu)
    nodes=linked_bdd_causal_nodes(24;area_rule=:midpoint)
    r=size(out.n,1)
    work=Array{ComplexF64}(undef,r,r,1,1)
    for (l,pos) in enumerate(positions)
        part=(;rule...,phase=rule.phase+nodes[pos].phase)
        old=_field_split_weights(part,previous_mu,kT,0)
        new=_field_split_weights(part,mu,kT,0)
        for (e,i) in enumerate(old.centre)
            a,b=view(out.n,:,:,e:e,l:l),view(out.p,:,:,e:e,l:l)
            copyto!(work,a)
            _bdd_occupy!(a,b,work,(;centre=i:i,old.f,old.fb))
            work .= a .+ b
            _bdd_occupy!(a,b,work,(;centre=i:i,new.f,new.fb))
        end
    end
    return nothing
end

"""
    linked_bdd_width_batch(W, rule, positions; kT, mu, previous_mu,
        refine, injections=nothing, workers=1, block=2)

Восстановить на одном кольце непустой сплошной диапазон `positions`
из 1:48. `rule` — полная энергетическая сетка одной позиции до сдвига,
температура kT и химические потенциалы в E₀. Формат Γ такой же, как у
[`linked_bdd_width_lines`](@ref). Используются равномерные позиции,
трафарет 7 и непрерывный ограничитель. Каждый вызов проходит всю Γ.

При `refine=true` на входе 24 позиции. На 48 позициях последовательно
выполняются заполнения при `previous_mu` и `mu`. При `refine=false` на
входе уже 48 позиций, химический потенциал неизменен. Функция
`injections(name,j)` возвращает для `:fresh_n` и `:fresh_p` фактические
матрицы ComplexF64 размера r×r×rule.length. Проверяется точное равенство
их суммы заданной Γ. Свободные инжекции сохраняются без коррекции.

Результат `(;n,p,r,h)` содержит четыре массива ComplexF64. Оси —
строка, столбец, энергия, положение в запрошенном диапазоне.
"""
function linked_bdd_width_batch(W,rule,positions;kT,mu,previous_mu,refine,
        injections=nothing,workers=1,block=2)
    positions isa AbstractRange{Int} && !isempty(positions) && step(positions)==1 &&
        1<=first(positions)<=last(positions)<=48 ||
        throw(ArgumentError("нужен непрерывный диапазон позиций из 1:48"))
    refine isa Bool && (refine ? isnothing(injections) :
        (previous_mu==mu && applicable(injections,:fresh_n,first(positions)) &&
            applicable(injections,:fresh_p,first(positions)))) ||
        throw(ArgumentError("на свободном шаге обязательны обе инжекции и неизменный μ"))
    rule isa NamedTuple && all(k->hasproperty(rule,k),(:length,:first,:phase,:step,:y,:pad,:cut,:tau)) &&
        rule.length isa Int && rule.length>=2 && rule.first isa Int &&
        rule.pad isa Int && rule.pad>=1 && rule.phase==.5 &&
        all(x->x isa Real && !(x isa Bool) && isfinite(Float64(x)),
            (kT,mu,previous_mu,rule.step,rule.y,rule.cut,rule.tau)) &&
        rule.step>0 && 0<rule.y*rule.step<π*min(rule.tau,kT) ||
        throw(ArgumentError("неверная энергетическая мера или температура"))
    rank,count=_width_column_axes(W)
    q=refine ? 24 : 48
    count==Base.checked_mul(q,rule.length) || throw(DimensionMismatch("узлы Γ"))
    linked_bdd_width_storage(rank,count;workers,block,refine)
    shape=(rank,rank,rule.length,length(positions))
    out=NamedTuple{(:n,:p,:r,:h)}(ntuple(_->Array{ComplexF64}(undef,shape),4))
    refine || _width_batch_injections!(out,injections,positions,rule,workers)
    linked_bdd_width_lines(W,q*rule.y;refine,workers,block,limiter=:continuous,area_stencil=7) do row
        _width_batch_lines!(out,row,positions,q,refine)
    end
    refine && _width_batch_occupy!(out,positions,rule,Float64(kT),Float64(previous_mu),Float64(mu))
    return out
end

"""
    linked_bdd_width_return(p, chain, thermal, lower, store, rule, U, mu;
        thermal_energy, phonon_energy, electrostatics, stride, grid=:standard,
        workers=Threads.nthreads(:default), verify_transfer=false, strip=0, radial_order=0)

Воспроизвести прямую подстановку БДД при нулевом напряжении на 48
равномерных позициях с уже известными U и μ в E₀. Геометрия, обе
тепловые линии, нижняя опора и сетка проверяются как при вызове
[`linked_bdd_causal_step`](@ref). Повторного поиска корня нет,
`metrics.roots=0`. Возможна сверка передачи в поле до коррекции.

`store.get(name,j,0)` возвращает для `:r,:h,:n,:p` позиции j массив
ComplexF64 с осями строка, столбец, энергия, кольцо. Для сборки
одного кольца используйте [`linked_bdd_width_batch`](@ref).
`store.put(name,j,0,A)` получает обе свежие инжекции `:fresh_n,:fresh_p`.
Ответственность за соответствие поколения и данных лежит на читателе.

При `0 < strip < rule.length` выполняется контроль по полосам. На входе
по-прежнему полная позиция. Вместо `put` нужны два обратных вызова.
`store.reference(j,rows,k)` читает неизменный эталон свежих `(;n,p)`
одного кольца (два массива ComplexF64 ранга 3), `store.emit(j,rows,fresh,optical)`
получает сверенные полосы всех колец и проверку оптического тождества.
При отличии от эталона повтор прерывается. Оптическая проверка и повтор
передачи выполняются отдельно от основной пары линий.

Чтобы построить новую пару без готового эталона, задайте дополнительно
`store.capture(j,rows,fresh)`. Он получает каждую полосу один раз до
обратного чтения и не должен менять массивы. В этом режиме `reference`
читает результат записи, в том числе для норм и повтора передачи на
других границах. Сохраняйте позицию до начала следующей. Обратное чтение
проверяет запись. Независимое сравнение с прямым ходом остаётся отдельным.
"""
function linked_bdd_width_return(p::LinkedProblem,chain,thermal,lower,store,rule,U,mu;
        thermal_energy,phonon_energy,electrostatics,stride,grid=:standard,
        workers=Threads.nthreads(:default),verify_transfer=false, strip=0, radial_order=0)
    workers isa Int && workers>0 && verify_transfer isa Bool &&
        all(x->x isa Real && !(x isa Bool) && isfinite(x) && x>0,(thermal_energy,phonon_energy)) &&
        store isa NamedTuple && hasproperty(store,:get) &&
        rule isa NamedTuple && hasproperty(rule,:length) && rule.length isa Int ||
        throw(ArgumentError("параметры прямой подстановки БДД"))
    strip isa Int && 0<=strip<rule.length &&
        (iszero(strip) ? hasproperty(store,:put) : hasproperty(store,:emit) && hasproperty(store,:reference)) ||
        throw(ArgumentError("неверная проверка полос БДД"))
    kT,Ω=Float64(thermal_energy),Float64(phonon_energy)
    (;base,ctx,op)=_bdd_causal_context(p,chain,thermal,lower,electrostatics,kT,Ω,
        stride,grid,:direct,verify_transfer)
    ctx=_bdd_radial_context(ctx,op,radial_order)
    m=div(rule.length,base.length)
    m in (1,2,4) || throw(ArgumentError("неверное деление ячейки"))
    root=(;U,mu,roots=0)
    sub=_bdd_area_rule(ctx,base,root,m)
    length(keys(sub))==length(keys(rule)) && all(k->get(rule,k,nothing)===sub[k],keys(sub)) ||
        throw(ArgumentError("разные сетки подстановки и опоры"))
    nodes=linked_bdd_causal_nodes(24;area_rule=:midpoint)
    result=_area_return!(store,ctx,op,sub,kT,root,nodes,workers;strip)
    return _bdd_radial_result(ctx,result)
end
