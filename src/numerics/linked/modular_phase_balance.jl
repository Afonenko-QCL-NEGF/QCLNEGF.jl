# Предобусловливание полевой подготовки. Суммируем стационарное
# уравнение выше каждого разреза энергии. Упругие каналы выпадают,
# а пары через разрез дают два неотрицательных встречных потока.
# Все величины здесь в общей мере без spin*step/(2π).
function _modular_phase_cuts(q)
    (;ne,terms) = q.op
    modes = filter(t->t.channel===:LO,terms)
    length(modes)==1 && length(only(modes).shifts)==1 ||
        throw(ArgumentError("для блоков энергии нужна одна передача LO"))
    m = only(only(modes).shifts)
    0<q.line.shift<=m && q.line.h>=1 && 2m<=ne &&
        all(t->all(s->0<=s<=m,t.shifts),terms) ||
        throw(ArgumentError("нужны положительный сдвиг, два блока и передачи до LO"))
    # Последний блок включает остаток. Ребро пересекает не более одного разреза.
    return m:m:ne-m
end

function _modular_phase_crossing!(up,down,cuts,q,data,weights,t)
    (;op,workers) = q
    (;nz,ne,nk,wk) = op
    (;L,P) = data
    (;covariance,shifts,emission,absorption,rings) = t
    g = length(rings.blocks)
    l = zeros(nz,ne,length(weights),g)
    p = zero(l)
    for k in 1:nk
        b = rings.group[k]
        @inbounds for a in eachindex(weights), e in 1:ne, i in 1:nz
            l[i,e,a,b] += wk[k]*L[i,e,k,a]
            p[i,e,a,b] += wk[k]*P[i,e,k,a]
        end
    end
    (;starts,active) = _modular_diagonal_schedule(op,t)
    slots = min(workers,Threads.nthreads(:default),length(cuts))
    N._production_worker_ranges!(length(cuts),slots;nested=true) do _,lo,hi
        for j in lo:hi
            head = cuts[j]
            u = d = 0.
            for left in 1:g, right in 1:g
                pair = _la_pair(left,right)
                for z in starts[pair]:starts[pair+1]-1
                    r = active[z]
                    m = shifts[r]
                    iszero(m) && continue
                    for a in eachindex(weights)
                        x = y = 0.
                        @inbounds for e in head-m+1:head
                            @simd for i in 1:nz
                                c = covariance[i,1,r,pair]
                                x += c*l[i,e,a,left]*p[i,e+m,a,right]
                                y += c*p[i,e,a,left]*l[i,e+m,a,right]
                            end
                        end
                        u += weights[a]*absorption[r]*x
                        d += weights[a]*emission[r]*y
                    end
                end
            end
            up[j] += u
            down[j] += d
        end
    end
end

function _modular_phase_flux(q,data,weights,seam)
    cuts = _modular_phase_cuts(q)
    up,down = zeros(length(cuts)),zeros(length(cuts))
    s = q.line.shift
    # Правый торец при e даёт левый при e+s. Сначала складываем
    # ток по фазам и кольцам, сохраняя физическую ориентацию.
    for (j,head) in enumerate(cuts), e in head-s+1:head
        current = 0.
        for a in eachindex(weights), k in 1:q.op.nk
            current += weights[a]*q.op.wk[k]*seam[e,k,a]
        end
        up[j] += max(0.,current)
        down[j] += max(0.,-current)
    end
    for t in q.op.terms
        any(>(0),t.shifts) && _modular_phase_crossing!(up,down,cuts,q,data,weights,t)
    end
    all(A->all(x->0<=x<Inf,A),(up,down)) || error("неверный поток между блоками энергии")
    return (;cuts,up,down)
end

# Единый множитель шансов для всего блока. При неизменных формах L,P
# внутри блоков отношение множителей справа и слева равно up/down.
# Оба направления сохраняются даже при малой доле одной линии.
function _modular_phase_odds!(q,data,weights,gain,offset;apply=false)
    (;op,units) = q
    (;L,P) = data
    scale = units.spin*op.step/(2π*units.target_dimless)
    n = dn = 0.
    z = exp(offset)
    for a in eachindex(weights), k in 1:op.nk
        y = dy = 0.
        @inbounds for e in 1:op.ne
            factor = isnothing(gain) ? z : z*gain[e]
            for i in 1:op.nz
                l,p = L[i,e,k,a],P[i,e,k,a]
                f = factor*l
                den = f+p
                iszero(den) && continue
                w = l+p
                y += w*(f/den)
                dy += w*(f/den)*(p/den)
                if apply
                    L[i,e,k,a] = w*(f/den)
                    P[i,e,k,a] = w*(p/den)
                end
            end
        end
        n += scale*weights[a]*op.wk[k]*y
        dn += scale*weights[a]*op.wk[k]*dy
    end
    return n,dn
end

function _modular_phase_balance!(q,data,weights,seam;overlap=nothing)
    (;cuts,up,down) = isnothing(overlap) ? _modular_phase_flux(q,data,weights,seam) :
        _modular_overlap_flux(q,data,seam,overlap)
    gain = ones(q.op.ne)
    peak = total = 0.
    skipped = 0
    for j in eachindex(cuts)
        if min(up[j],down[j])>0.
            ratio = log(up[j])-log(down[j])
            peak = max(peak,abs(ratio))
            total += clamp(ratio,-20.,20.)
        else
            skipped += 1
        end
        stop = j==length(cuts) ? q.op.ne : cuts[j+1]
        fill!(view(gain,cuts[j]+1:stop),exp(clamp(total,-180.,180.)))
    end
    # Только один скалярный корень на все фазы, кольца и координаты.
    lo,hi,b = -300.,300.,0.
    for _ in 1:80
        n,dn = _modular_phase_odds!(q,data,weights,gain,b)
        if abs(n-1.)<2.e-13
            _modular_phase_odds!(q,data,weights,gain,b;apply=true)
            return (;flux_peak=peak,flux_offset=b,flux_skipped=skipped,
                flux_up=sum(up),flux_down=sum(down))
        end
        if n>1.
            hi = b
        else
            lo = b
        end
        next = b+(1. - n)/dn
        b = lo<next<hi ? next : (lo+hi)/2
    end
    error("не удалось восстановить общее число при балансе блоков")
end

# Проба общего числа в поле при фиксированной диагонали L+P. При обоих
# знаках невязки меняются одни и те же шансы. Нулевая компонента остаётся
# нулевой, так что недостижимое число нельзя исправить созданием источника.
function _modular_phase_charge_odds!(q,data,weights,before)
    abs(before-1.)<=1.e-14 && return (;odds_offset=0.,odds_iterations=0)
    lo,hi,b = -300.,300.,0.
    for i in 1:80
        n,dn = _modular_phase_odds!(q,data,weights,nothing,b)
        isfinite(n) && isfinite(dn) && dn>=0. || error("нечисловая проба шансов")
        if abs(n-1.)<=1.e-14
            _modular_phase_odds!(q,data,weights,nothing,b;apply=true)
            return (;odds_offset=b,odds_iterations=i)
        end
        if n>1.
            hi = b
        else
            lo = b
        end
        next = dn>0 ? b+(1. - n)/dn : NaN
        trial = lo<next<hi ? next : (lo+hi)/2
        trial==b && break
        b = trial
    end
    throw(ArgumentError("не достигнуто общее число при сохранении нулей инжекций"))
end
