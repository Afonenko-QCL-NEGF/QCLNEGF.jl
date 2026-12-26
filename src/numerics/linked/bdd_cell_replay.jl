# Интеграл Коши от постоянной на ячейке Γ. В единицах шага её грани
# равны j-1 и j. При y=0 сохраняем главное значение, скачок −iΓ/2
# добавляет _field_full_sigma. Коэффициенты общие для всех колец.
function _bdd_cell_segment!(dest,W,offset,y,workers)
    r,_,n,nk = size(W)
    count = size(dest,3)
    slots = _matsubara_resolvent_workers(workers,nk)
    work = Matrix{ComplexF64}(undef,n,min(count,128))
    for rows in Iterators.partition(1:count,128)
        x = complex.(rows .+ (offset-.5),y)
        K = _field_band_kernel!(view(work,:,1:length(rows)),x)
        iszero(y) && (K .= real.(K))
        N._production_worker_ranges!(nk,slots;nested=true) do _,lo,hi
            for k in lo:hi
                B = reshape(view(dest,:,:,rows,k),r*r,length(rows))
                mul!(B,reshape(selectdim(W,4,k),r*r,n),K)
            end
        end
    end
    all(isfinite,dest) || error("нечисловая самоэнергия постоянных ячеек")
    return dest
end

# Каждый вариант получает одни и те же центральные блоки, включая
# порядок суммирования. Наружные значения существуют только на высоте y.
function _bdd_cell_lines(n,p,y,depth,workers)
    depth isa Int && depth>=0 || throw(ArgumentError("неверная глубина продолжения"))
    _field_injection_axes(n,p,y,workers)
    rank,_,ne,nk = size(n)
    span = Base.checked_add(ne,Base.checked_mul(2,depth))
    W = n+p
    r = _bdd_cell_segment!(similar(W),W,0,0.,workers)
    for a in eachslice(r;dims=(3,4))
        a .= .5 .* (a .+ a')
    end
    h = _bdd_cell_segment!(similar(W),W,0,y,workers)
    iszero(depth) && return (;r,h,upper=h)
    upper = Array{ComplexF64}(undef,rank,rank,span,nk)
    view(upper,:,:,depth+1:depth+ne,:) .= h
    _bdd_cell_segment!(view(upper,:,:,1:depth,:),W,-depth,y,workers)
    _bdd_cell_segment!(view(upper,:,:,depth+ne+1:span,:),W,ne,y,workers)
    return (;r,h,upper)
end

function _bdd_cell_control(method,mode,state,cache,operator,measure)
    if method===:native
        hasproperty(state,:cell_continuation) &&
            throw(ArgumentError("состояние постоянных ячеек требует исходного режима"))
        return false
    end
    (method===:cut || method===:pad || method===:full) && mode===:step &&
        isnothing(cache) && isnothing(operator) && isnothing(measure) ||
        throw(ArgumentError("постоянные ячейки требуют прямого полного шага БДД"))
    state isa NamedTuple && keys(state) in ((:n,:p,:U),
        (:n,:p,:U,:cell_continuation,:input_sha256,:state_sha256)) ||
        throw(ArgumentError("нужны n, p, U или полный рестарт постоянных ячеек"))
    get(state,:cell_continuation,method)===method ||
        throw(ArgumentError("изменено продолжение при рестарте БДД"))
    return true
end

# Идентичность входа не зависит от числа вычислителей или истории
# итераций. Реальные грани, сдвинутые оси, тепловые линии и состав
# рассеяния входят в хеш вместе с режимом и радиальной квадратурой.
function _bdd_cell_key(ctx,el,kT,Ω,grid,radial,drive_boundary,method)
    (;p,chain,w,thermal,S0,H0,rule) = ctx
    signature = isnothing(radial) ? nothing : _radial_signature(radial)
    return _bdd_replay_hash((:bdd_cell_v1,p,chain,el,kT,Ω,grid,thermal.mu,
        thermal.potential,thermal.G,thermal.omega,thermal.moment,S0,H0,rule,
        w.stride,signature,drive_boundary,method))
end

function _bdd_cell_replay(ctx,el,kT,Ω,grid,radial,drive_boundary,cell_continuation,state)
    (;chain,w,rule,workers) = ctx
    (;n,p,U) = state
    n isa Array{ComplexF64,4} && p isa Array{ComplexF64,4} &&
        U isa Vector{Float64} && all(isfinite,U) ||
        throw(ArgumentError("неверный тип инжекций или потенциал БДД"))
    size(n)==size(p)==(ctx.p.r,ctx.p.r,rule.length,ctx.p.nk) && length(U)==ctx.p.nz ||
        throw(DimensionMismatch("оси состояния постоянных ячеек"))
    input_sha256 = _bdd_cell_key(ctx,el,kT,Ω,grid,radial,drive_boundary,cell_continuation)
    seal(x) = _bdd_replay_hash((input_sha256,x.n,x.p,x.U))
    if hasproperty(state,:input_sha256)
        isequal(state.input_sha256,input_sha256) && isequal(state.state_sha256,seal(state)) ||
            throw(ArgumentError("изменился вход или состояние рестарта БДД"))
    end
    complete_upper = cell_continuation===:full
    depth = complete_upper ? (_field_upper_span(length(w.upper),w.stride,chain.periods)-rule.length)÷2 :
        cell_continuation===:pad ? rule.pad : 0
    (;r,h,upper) = _bdd_cell_lines(n,p,rule.y,depth,workers)
    X = (;r,n,p,h,U)
    pair = isnothing(radial) ? _field_map_lines(ctx,X;upper,complete_upper) :
        _field_ring_pair(ctx,radial,X;upper,complete_upper)
    step = _field_direct_result(ctx,X,el,pair,radial;audit=true)
    iszero(step.transfer.amount) || error("неожиданный перенос заряда")
    # Сырые r',h' остаются в fresh. Повторный вход строит обе линии
    # заново по результатам кинетики, без изменения n',p' или U'.
    fresh = step.fresh
    h_next = _bdd_cell_segment!(similar(h),fresh.n+fresh.p,0,rule.y,workers)
    h_relative = _field_norm_ratio(h_next,fresh.h,ctx.p.wk)
    h_maximum = maximum(i->abs(h_next[i]-fresh.h[i]),eachindex(h_next))
    cell = (;depth,upper,green=pair.hi.green,h=h_next,h_relative,h_maximum)
    restart = (;fresh.n,fresh.p,fresh.U,cell_continuation,input_sha256,state_sha256=seal(fresh))
    return (;step...,changed=:cell_continuation,cell_continuation,cell,restart,
        drive_boundary,radial_order=isnothing(radial) ? 0 : radial.order,
        physical_validation=:pending)
end
