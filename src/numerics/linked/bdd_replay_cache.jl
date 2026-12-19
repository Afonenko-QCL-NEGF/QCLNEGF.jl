import SHA
export LinkedBDDReplayCache

"""
    LinkedBDDReplayCache(;max_bytes, block_size=64)

Одно место для подготовленных операторов и нулевых линий
[`linked_bdd_replay`](@ref). Лимит задан в байтах удерживаемых данных.
Размер блока при повторе задан в строках Float64 свёртки. У каждого
одновременного вызова должен быть свой объект. При рестарте создайте новый.
"""
mutable struct LinkedBDDReplayCache
    const max_bytes::Int
    const block_size::Int
    const busy::Threads.Atomic{Bool}
    entry::Union{Nothing,NamedTuple}
    function LinkedBDDReplayCache(;max_bytes,block_size=64)
        max_bytes isa Int && max_bytes>=0 && block_size isa Int && block_size>0 ||
            throw(ArgumentError("неверный лимит или размер блока повтора БДД"))
        new(max_bytes,block_size,Threads.Atomic{Bool}(false),nothing)
    end
end

# hash(A) в Julia может читать лишь выборку элементов. Здесь последовательность
# типизирована и содержит все значения, включая внутренние узлы и редкие сдвиги.
# SHA.update! получает представление исходных байтов без полной копии.
function _bdd_replay_name!(h,k)
    SHA.update!(h,codeunits(String(k)))
    SHA.update!(h,(0x00,))
end

# Для двоичного блока записываем строение элемента, включая точность
# обеих компонент Complex. Печать полного типа кортежа в горячем пути
# многократно форматировала одни и те же имена вложенных массивов.
function _bdd_replay_layout!(h,T)
    _bdd_replay_name!(h,nameof(T))
    SHA.update!(h,reinterpret(UInt8,[sizeof(T),fieldcount(T)]))
    for k in 1:fieldcount(T)
        _bdd_replay_layout!(h,fieldtype(T,k))
    end
end

function _bdd_replay_hash!(h,x)
    _bdd_replay_name!(h,nameof(typeof(x)))
    if x isa Symbol
        _bdd_replay_name!(h,x)
    elseif x isa AbstractString
        SHA.update!(h,reinterpret(UInt8,[sizeof(x)]))
        SHA.update!(h,codeunits(x))
    elseif x isa SparseMatrixCSC
        _bdd_replay_hash!(h,(size(x),x.colptr,x.rowval,x.nzval))
    elseif x isa AbstractArray && !(x isa AbstractRange)
        Base.require_one_based_indexing(x)
        SHA.update!(h,reinterpret(UInt8,[ndims(x);size(x)...]))
        if x isa Array && isbitstype(eltype(x))
            _bdd_replay_layout!(h,eltype(x))
            SHA.update!(h,reinterpret(UInt8,vec(x)))
        else
            for y in x
                _bdd_replay_hash!(h,y)
            end
        end
    elseif x isa Number && isbitstype(typeof(x))
        _bdd_replay_layout!(h,typeof(x))
        SHA.update!(h,reinterpret(UInt8,[x]))
    else
        SHA.update!(h,reinterpret(UInt8,[fieldcount(typeof(x))]))
        for i in 1:fieldcount(typeof(x))
            x isa Tuple || _bdd_replay_name!(h,fieldname(typeof(x),i))
            _bdd_replay_hash!(h,getfield(x,i))
        end
    end
    return nothing
end

function _bdd_replay_hash(x)
    h = SHA.SHA2_256_CTX()
    _bdd_replay_hash!(h,x)
    return bytes2hex(SHA.digest!(h))
end

_bdd_tolerances(x) = x isa Real && !(x isa Bool) && isbitstype(typeof(x)) &&
    isfinite(x) && x>=0
_bdd_tolerances(x::Union{Tuple,NamedTuple}) = !isempty(x) && all(_bdd_tolerances,x)

function _bdd_replay_keys(p,chain,thermal,S,H,rule,electrostatics,kT,Ω,shift,grid,
        workers,operator,tolerances,block_size)
    isnothing(operator) || _bdd_replay_replacement(operator)
    # thermal.history и состояние текущей итерации не участвуют в подготовке.
    input = _bdd_replay_hash((:bdd_step_v1,p,chain,thermal.mu,thermal.potential,
        thermal.G,thermal.omega,thermal.moment,S,H,rule,electrostatics,
        kT,Ω,shift,grid,workers,BLAS.get_num_threads(),block_size))
    return (;input,operator=_bdd_replay_hash(operator),tolerances=_bdd_replay_hash(tolerances))
end

function _bdd_replay_reason(entry,keys,max_bytes)
    isnothing(entry) && return :cold
    entry.required_bytes<=max_bytes || return :memory
    entry.keys.tolerances==keys.tolerances || return :tolerances
    entry.keys.operator==keys.operator || return :operator
    entry.keys.input==keys.input || return :input
    _bdd_replay_hash((keys,entry.required_bytes,entry.buffers))==entry.seal || return :corrupt
    return :hit
end

function _bdd_replay_store!(cache,ctx,keys,operator)
    (;basis,w,op,scatter,disp,G,Y,a,b,outer_weights) = ctx
    # Не сохраняем ссылки на тепловой результат, рабочие области и текущий вход.
    buffers = (;basis,w,op,scatter=(;scatter...,work=nothing,odd=nothing),
        disp,G,Y,a,b,outer_weights)
    # Размер включает три ключа, печать, метаданные и сами массивы.
    entry = (;keys,buffers,seal=repeat("0",64),required_bytes=0)
    required_bytes = Base.summarysize(entry)
    if required_bytes<=cache.max_bytes
        # Прямой путь читает замену в исходном массиве. Только для
        # размещаемой записи нужно отделить её от памяти вызывающего.
        if !isnothing(operator)
            buffers = (;buffers...,op=merge(op,map(copy,operator)))
        end
        seal = _bdd_replay_hash((keys,required_bytes,buffers))
        cache.entry = (;entry...,buffers,seal,required_bytes)
    end
    return required_bytes
end

function _bdd_replay_reuse(entry,p,chain,thermal,S,H,rule,workers,block_size)
    (;basis,w,op,scatter,disp,G,Y,a,b,outer_weights) = entry.buffers
    work = Array{ComplexF64}(undef,length(w.lower),p.nk,length(scatter.pairs))
    scatter = (;scatter...,work,odd=similar(work),block_size)
    return (;p,chain,basis,w,op,scatter,disp,G,Y,a,b,workers,outer_weights,
        rule,thermal,S0=S,H0=H)
end

function _bdd_replay_prepared(cache,p,chain,thermal,S,H,rule,electrostatics,kT,Ω,shift,grid,
        workers,operator,tolerances,state,measure,observe_cache)
    Threads.atomic_cas!(cache.busy,false,true) &&
        throw(ArgumentError("одновременное использование одного кеша БДД"))
    try
        (;max_bytes,block_size) = cache
        keys = _bdd_replay_keys(p,chain,thermal,S,H,rule,electrostatics,kT,Ω,shift,grid,
            workers,operator,tolerances,block_size)
        reason = _bdd_replay_reason(cache.entry,keys,max_bytes)
        hit = reason===:hit
        if hit
            required_bytes = cache.entry.required_bytes
            ctx = _bdd_replay_reuse(cache.entry,p,chain,thermal,S,H,rule,workers,block_size)
        else
            cache.entry = nothing
            ctx = _bdd_replay_direct(p,chain,thermal,S,H,rule,kT,Ω,shift,grid,workers,operator)
            required_bytes = _bdd_replay_store!(cache,ctx,keys,operator)
            isnothing(cache.entry) && (reason=:memory)
        end
        result = _bdd_replay_step(ctx,state,electrostatics,operator,measure)
        observe_cache((;method=hit ? :prepared : :direct,reason,hit,key=_bdd_replay_hash(keys),
            required_bytes,max_bytes,block_size))
        return result
    catch
        cache.entry = nothing
        rethrow()
    finally
        cache.busy[] = false
    end
end
