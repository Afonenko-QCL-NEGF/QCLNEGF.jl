# Наблюдатель живёт внутри одного вызова linked_matsubara_field. Ссылки на
# матрицы предыдущего шага заменяются при каждом сравнении двух соседей.
const _FIELD_GUARD_J = 1e-6
const _FIELD_GUARD_E = 1e-9

mutable struct _FieldWindow
    seed::Union{Nothing,NamedTuple}
    trace::Union{Nothing,NamedTuple}
    signatures::Vector{Vector{Vector{UInt8}}}
    reason::Symbol
end
_FieldWindow() = _FieldWindow(nothing,nothing,Vector{Vector{UInt8}}[],:ok)

function _field_window_signature(state,workers=1)
    (;fresh,currents,data) = state
    # Для точного повтора проверяем каждый выход и вход наблюдаемой.
    # Родители view включают оба внешних пояса.
    buffers = (fresh.r,fresh.n,fresh.p,fresh.h,fresh.U,data.G,data.Y,data.L,data.P,
        currents.current,currents.flux)
    n = length(buffers)
    signatures = Vector{Vector{UInt8}}(undef,n)
    N._production_worker_ranges!(n,_matsubara_resolvent_workers(workers,n);nested=true) do _,lo,hi
        for i in lo:hi
            signatures[i] = sha256(reinterpret(UInt8,vec(parent(buffers[i]))))
        end
    end
    return signatures
end

function _field_window_capture!(window,ctx,state,lo,hi)
    (;used,fresh,transfer,check,currents) = state
    iszero(transfer.amount) && !isnothing(check) || error("не свободный шаг поля")
    if isempty(window.signatures)
        window.seed = used
        if isnothing(_field_window_geometry(ctx))
            window.reason = :frame
        else
            blank() = zeros(length(ctx.w.lower),ctx.p.nk)
            distance = (;G=blank(),A=blank(),L=blank(),P=blank(),T=blank(),B=blank())
            residue = (;S=blank(),n=blank(),h=blank(),p=blank(),r=blank())
            window.trace = (;distance,residue,history=NamedTuple[],previous=nothing)
        end
    end
    push!(window.signatures,_field_window_signature(state,ctx.workers))
    isnothing(window.trace) && return
    (;history,previous,distance,residue) = window.trace
    taps = _field_window_data(lo,hi)
    isnothing(previous) || _field_window_rows(ctx,taps,previous,distance)
    for k in 1:ctx.p.nk,(j,e) in enumerate(ctx.w.centre)
        a = b = c = d = f = 0.
        @inbounds for l in 1:ctx.p.r,i in 1:ctx.p.r
            n = fresh.n[i,l,j,k]-used.n[i,l,j,k]
            p = fresh.p[i,l,j,k]-used.p[i,l,j,k]
            r = fresh.r[i,l,j,k]-used.r[i,l,j,k]
            a += abs2(r-.5im*(n+p))
            b += abs2(n)
            d += abs2(p)
            f += abs2(r)
            c += abs2(fresh.h[i,l,j,k]-used.h[i,l,j,k])
        end
        residue.S[e,k] = max(residue.S[e,k],sqrt(a))
        residue.n[e,k] = max(residue.n[e,k],sqrt(b))
        residue.p[e,k] = max(residue.p[e,k],sqrt(d))
        residue.r[e,k] = max(residue.r[e,k],sqrt(f))
        residue.h[e,k] = max(residue.h[e,k],sqrt(c))
    end
    push!(history,(;U=copy(used.U),check.r_identity,balance=currents.balance,
        J=first(currents.current),flux=first(currents.flux),
        dJ=diff(currents.current),dE=diff(currents.flux)))
    window.trace = (;distance,residue,history,previous=taps)
    return nothing
end

_field_window_j(b) = max(b.continuity_L1,b.seam_L1,abs(b.collision_fresh),abs(b.collision_used))
_field_window_e(b) = max(abs(b.seam_power),abs(b.energy_continuity),abs(b.field_plus_used),
    abs(b.field_plus_fresh))
_field_window_pass(j,e) = j<=.05 && e<=5e-5

# При последнем прямом измерении уже построены все нулевые строки.
function _field_window_references(ctx)
    g = zeros(length(ctx.w.lower),ctx.p.nk)
    return (;G=g,T=similar(g),M=zeros(length(ctx.thermal.omega),ctx.p.nk))
end

# Независимый контроль изменения БДД на всех внутренних гранях. Сумма
# разностей ∇БДД ограничена изменением D₁(used), включая упругие каналы.
# За n переходов изменение каждого источника не больше n max‖fresh−used‖.
@views function _field_window_bdd(ctx,history,blocks,used,rho)
    (;w,p) = ctx
    (;fixed,difference,residue) = blocks
    n = length(history)-1
    J = E = 0.
    for k=1:p.nk,(j,e) in enumerate(w.centre)
        a = rho*p.current_scale*p.spin_degeneracy*p.wk[k]*w.step/(2π)
        N = norm(used.n[:,:,j,k])
        P = norm(used.p[:,:,j,k])
        R = norm(used.r[:,:,j,k])
        H = norm(used.h[:,:,j,k])
        # Норма разности произведения на последнем и произвольном шаге.
        δ(v,d,f,g) = n*d[e,k]*(f[e,k]+g[e,k])+v*g[e,k]
        green(v,d) = δ(v,d,fixed.G,difference.G)+δ(v,d,fixed.A,difference.A)
        x = δ(N,residue.n,fixed.P,difference.P)+δ(P,residue.p,fixed.L,difference.L)+
            2δ(R,residue.r,fixed.L,difference.L)+green(N,residue.n)+
            2abs(w.F[e])*green(R+.5*(N+P),residue.S)
        y = 2abs(w.Fy[e])*(δ(H,residue.h,fixed.T,difference.T)+δ(H,residue.h,fixed.B,difference.B))
        J += a*(x+y)
        E += a*p.energy_scale_eV*(x*abs(w.lower[e]-w.voltage/2)+y*abs(w.upper[e]-w.voltage/2))
    end
    ref = last(history)
    return all(x->norm(x.dJ-ref.dJ,1)<=J+_FIELD_GUARD_J &&
        norm(x.dE-ref.dE,1)<=E+_FIELD_GUARD_E,history)
end

function _field_window_bound(ctx,trace,references,measurement,used)
    (;history,previous,distance,residue) = trace
    (;vertex,power) = measurement
    w,p = ctx.w,ctx.p
    anchor = last(history)
    base = _field_window_rows(ctx,previous,previous,map(zero,distance))
    du = maximum(norm(x.U-anchor.U,Inf) for x in history)
    expanded = _field_window_expand(ctx,base,distance,anchor.U,du)
    isnothing(expanded) && return :pole
    blocks = (;expanded.fixed,expanded.difference,residue)
    caps = _field_vertex_caps(ctx)
    _field_window_bdd(ctx,history,blocks,used,caps.rho) || return :bdd
    rows = _field_vertex_norms(ctx,references,blocks)
    dyn = _field_vertex_envelope(ctx,caps,rows)
    obs = _field_vertex_local(ctx,caps,blocks,maximum(x.r_identity for x in history))
    # Два возможных статических остатка на шаге и в опоре.
    move_J = dyn.current.bound+2obs.static_J
    move_E = dyn.energy.bound+2obs.static_E
    L1_J = norm(vertex.first_end-vertex.second_end,1)/2+move_J+obs.local_J+_FIELD_GUARD_J
    L1_E = obs.local_E+_FIELD_GUARD_E
    V = abs(p.energy_scale_eV*w.voltage)
    delta_J = move_J+2obs.local_J+_FIELD_GUARD_J
    delta_flux = move_E+2obs.local_E+_FIELD_GUARD_E
    worst_J = max(vertex.spread,norm(diff(vertex.current),1),abs(first(vertex.correction)),
                  abs(last(vertex.correction)))+_FIELD_GUARD_J
    worst_E = max(power.continuity_L1,abs(first(power.correction)),
                  abs(last(power.correction)))+_FIELD_GUARD_E
    flux_change = J_change = work = hartree = 0.
    for x in history
        b = x.balance
        c = abs(b.collision_fresh)
        # δJ_L=Cfresh и δJ_R=0 в соглашении суммирования справа.
        cut = c+.5*(L1_J+abs(b.collision_used-b.collision_fresh))
        work = max(work,max(abs(b.field_plus_used),abs(b.field_plus_fresh))+V*cut+_FIELD_GUARD_E)
        hartree = max(hartree,p.energy_scale_eV*maximum(abs,x.U.-(first(x.U)+last(x.U))/2)*L1_J)
        J_change = max(J_change,abs((x.J+b.collision_fresh)-
            (anchor.J+anchor.balance.collision_fresh))+delta_J)
        flux_change = max(flux_change,abs(x.flux-anchor.flux)+delta_flux)
        worst_J = max(worst_J,L1_J,_field_window_j(b)+_FIELD_GUARD_J)
        worst_E = max(worst_E,L1_E,_field_window_e(b)+_FIELD_GUARD_E,work)
    end
    return (;L1_J,L1_E,J_change,flux_change,work,hartree,worst_J,worst_E)
end

function _field_window_direct(state,measurement,anchor)
    (;vertex,power) = measurement
    b = state.currents.balance
    L1_J = norm(diff(vertex.current),1)
    L1_E = power.continuity_L1
    work = max(abs(power.work_total+b.used),abs(power.work_total+b.fresh))
    worst_J = max(vertex.spread,_field_window_j(b),abs(first(vertex.correction)),
        abs(last(vertex.correction)))
    worst_E = max(work,L1_E,_field_window_e(b),abs(first(power.correction)),
        abs(last(power.correction)))
    J_change = norm(vertex.current-anchor.vertex.current,Inf)
    flux_change = norm(power.flux-anchor.power.flux,Inf)
    return (;L1_J,L1_E,J_change,flux_change,work,hartree=abs(power.hartree_total),worst_J,worst_E)
end

# Если оценка слишком широка, повтор начинается с фактического первого
# свободного входа. Установка previous влияет только на три r в отчёте
# итератора. Подмешивание, подгонка, checkpoint и observe здесь исключены.
function _field_window_finish(ctx,window,electrostatics,final,measurement,references,steps)
    (;seed,trace,signatures,reason) = window
    window.seed = window.trace = nothing
    report = (;count=steps,guard_J=_FIELD_GUARD_J,guard_E=_FIELD_GUARD_E)
    unknown(i,why) = (;report...,status=:unknown,passed=false,direct_count=i,reason=why)
    steps>=8 && steps==length(signatures) || return unknown(1,:incomplete)
    peak = _field_window_direct(final,measurement,measurement)
    if !isnothing(trace)
        length(trace.history)==steps || return unknown(1,:incomplete)
        b = _field_window_bound(ctx,trace,references,measurement,final.used)
        if b isa NamedTuple && all(isfinite,values(b)) &&
                _field_window_pass(b.worst_J,b.worst_E) &&
                all(values(map(>=,b,peak)))
            return (;report...,status=:bounded,passed=true,direct_count=1,reason=:enclosed,b...)
        end
        reason = b isa Symbol ? b : :wide
    end
    trace = nothing
    X = seed
    for i in 1:steps-1
        state = _field_map(ctx,X,electrostatics;fit=false,audit=false)
        _field_window_signature(state,ctx.workers)==signatures[i] || return unknown(i,:mismatch)
        direct = _field_vertex_power(ctx,state)
        peak = map(max,peak,_field_window_direct(state,direct,measurement))
        X = state.fresh
    end
    isequal(X,final.used) || return unknown(steps,:mismatch)
    all(isfinite,values(peak)) || return unknown(steps,:nonfinite)
    passed = _field_window_pass(peak.worst_J+_FIELD_GUARD_J,peak.worst_E+_FIELD_GUARD_E)
    near = !passed && _field_window_pass(peak.worst_J,peak.worst_E)
    return (;report...,status=near ? :unknown : :direct,passed,direct_count=steps,
        reason=near ? :guard : reason,peak...)
end

function _field_window_measure(ctx,window,electrostatics,result,free_steps)
    if !(result.status in (:stationary,:unbalanced))
        window.seed = window.trace = nothing
        return (;vertex=nothing,vertex_power=nothing,vertex_window=nothing)
    end
    references = _field_window_references(ctx)
    measurement = _field_vertex_power(ctx,result.state;references)
    vertex_window = _field_window_finish(ctx,window,electrostatics,result.state,measurement,
        references,free_steps)
    return (;measurement.vertex,vertex_power=measurement.power,vertex_window)
end
