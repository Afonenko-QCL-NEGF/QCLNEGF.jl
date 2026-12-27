export linked_modular_window_plan

"""
    linked_modular_window_plan(nz::Int,ne::Int,nk::Int,history::Int,steps::Int,compact::Bool)

План сохранения и повторного входа с историей Андерсона. В каждом из
двух файлов не более min(history,steps) столбцов по packed значений
ComplexF64. В них последовательно записаны Γ, n, p и потенциал. В полной
задаче сохраняются верхние треугольники, в компактной — диагонали.

Объём extra_bytes добавляется к плану задачи. Учтены запас на плотную
упаковку сверх четырёх исходных матриц на шаг, рабочий столбец, обратная
распаковка, малые матрицы и буферы журнала. Передача окна в обе стороны
не требует второй копии ни одного длинного столбца.
"""
function linked_modular_window_plan(nz::Int,ne::Int,nk::Int,history::Int,steps::Int,compact::Bool)
    nz>0 && ne>0 && nk>0 && 2<=history<=24 && 1<=steps<=1049 ||
        throw(ArgumentError("неверные размеры окна Андерсона или число шагов подготовки"))
    z,k,h = big(nz),big(nk),history
    packed = 3*(compact ? z : z*(z+1)÷2)*ne*k+z
    matrix = 16z^2*ne*k
    state = compact ? 8z*ne*k : matrix
    disk = 32packed*min(h,steps)
    small = 8*(12h^2+2z*h+24h+k+z^2+8z)+2^17
    extra = max(0,(2h+1)*16packed-4h*matrix)+3state+small
    max(extra,disk)<=typemax(Int) || throw(ArgumentError("переполнение бюджета окна Андерсона"))
    return (;packed=Int(packed),capacity=h,extra_bytes=Int(extra),disk_bytes=Int(disk))
end

# Обработчик получает общие буферы в хронологическом порядке. Он
# записывает их сразу. Последующее продолжение вправе перезаписывать
# столбцы, начиная с вытесненного из окна.
function _modular_export_window(h,completed,coeff)
    (;residual,trial) = h
    m = length(trial)
    completed isa Int && 1<=m<=completed<=1049 && m<=24 ||
        throw(ArgumentError("неверное число подготовительных шагов в окне"))
    coeff isa Vector{Float64} && length(residual)==length(coeff)==m ||
        throw(DimensionMismatch("различаются длины истории и коэффициентов"))
    if h isa _FieldMix
        scale = collect(h.scale)
        dU,profile,number = Vector{Float64}[],Vector{Float64}[],Float64[]
    else
        length(h.defects)==m || throw(DimensionMismatch("неполная история совместных поправок"))
        scale = Float64[]
        dU = [d.dU for d in h.defects]
        profile = [d.profile for d in h.defects]
        number = [d.number for d in h.defects]
    end
    return (;completed,residual,trial,scale,dU,profile,number,coeff)
end

# ΔΓ вычислялась как (yn+yp)−(xn+xp). Поэтому при малой невязке
# точность тождества ΔΓ≈Δn+Δp ограничена и размером самой пробы.
# У трёх одноимённых элементов одинаковый множитель √2. Делить на
# него для сравнения не нужно. Потенциал идёт после всех трёх блоков.
function _modular_window_column(r,v,s,compact,nz,dU)
    span = (length(r)-nz)÷3
    @inbounds for i in 1:span
        a,b,c = r[i]*s[1],r[i+span]*s[2],r[i+2span]*s[3]
        x,y,z = v[i],v[i+span],v[i+2span]
        compact && !(isreal(a) && isreal(b) && isreal(c) && isreal(x) && isreal(y) && isreal(z)) &&
            return false
        scale = max(abs(a),abs(b),abs(c),abs(x),abs(y),abs(z),floatmin(Float64))
        isfinite(scale) && max(abs(a-b-c),abs(x-y-z))<=512eps(Float64)*scale || return false
    end
    @inbounds for i in 1:nz
        a,b = r[3span+i],v[3span+i]
        isreal(a) && isreal(b) && isfinite(a) && isfinite(b) || return false
        isnothing(dU) || real(a)==dU[i] || return false
    end
    return true
end

function _modular_window_input(q,x,w,metric)
    (;nz,ne,nk) = q.op
    metric in (:fixed,:joint,:joint_floor) && q.workers>0 ||
        throw(ArgumentError("неверная метрика или число работников для чтения окна"))
    fields = (:completed,:residual,:trial,:scale,:dU,:profile,:number,:coeff)
    w isa NamedTuple && all(s->hasproperty(w,s),fields) && w.completed isa Int &&
        w.residual isa Vector{Vector{ComplexF64}} && w.trial isa Vector{Vector{ComplexF64}} &&
        w.dU isa Vector{Vector{Float64}} && w.profile isa Vector{Vector{Float64}} &&
        w.scale isa Vector{Float64} && w.number isa Vector{Float64} && w.coeff isa Vector{Float64} ||
        throw(ArgumentError("неверный формат сохранённого окна Андерсона"))
    compact = ndims(x.n)==3
    plan = linked_modular_window_plan(nz,ne,nk,q.storage.history,w.completed,compact)
    m = min(w.completed,plan.capacity)
    fixed = metric===:fixed
    count = fixed ? 0 : m
    length(w.residual)==length(w.trial)==length(w.coeff)==m &&
        length(w.dU)==length(w.profile)==length(w.number)==count &&
        length(w.scale)==(fixed ? 5 : 0) &&
        all(i->length(w.dU[i])==length(w.profile[i])==nz,1:count) ||
        throw(DimensionMismatch("неполное окно невязок, проб или коэффициентов"))
    shape = compact ? (nz,ne,nk) : (nz,nz,ne,nk)
    Base.require_one_based_indexing(x.n,x.p,x.U)
    size(x.n)==size(x.p)==shape && eltype(x.n)==eltype(x.p)==(compact ? Float64 : ComplexF64) &&
        x.U isa AbstractVector{Float64} && length(x.U)==nz ||
        throw(DimensionMismatch("оси состояния не совпадают с окном Андерсона"))
    isfinite(x.mu) && all(isfinite,w.number) && all(v->all(isfinite,v),w.profile) ||
        throw(ArgumentError("нечисловые поправки в окне"))
    all(isfinite,w.coeff) && maximum(abs,w.coeff)<=50. && abs(sum(w.coeff)-1)<=1.e-10 ||
        throw(ArgumentError("нарушена нормировка или граница коэффициентов Андерсона"))
    if fixed
        all(t->1.e-22<=t<Inf,w.scale[1:3]) && w.scale[4]==1.e-22 &&
            w.scale[5]==.01sqrt(nz) || throw(ArgumentError("изменились масштабы истории поля"))
    else
        length(q.op.wk)==nk && all(t->0<t<Inf,q.op.wk) && 0<q.op.kT<Inf ||
            throw(ArgumentError("неверная мера совместной истории"))
    end
    # Комбинации переиспользуют старейшие буферы. Пересечение со
    # вторым столбцом испортило бы следующую строку при вытеснении.
    columns = vcat(w.residual,w.trial)
    all(a->length(a)==plan.packed,columns) ||
        throw(DimensionMismatch("неверная длина столбца истории Андерсона"))
    for j in 2:2m, i in 1:j-1
        Base.mightalias(columns[i],columns[j]) &&
            throw(ArgumentError("столбцы окна Андерсона перекрываются"))
    end
    s = fixed ? (w.scale[1],w.scale[2],w.scale[3]) : (1.,1.,1.)
    valid = fill(false,m)
    N._production_worker_ranges!(m,min(m,q.workers);nested=true) do _,lo,hi
        for j in lo:hi
            valid[j] = _modular_window_column(w.residual[j],w.trial[j],s,compact,nz,
                fixed ? nothing : w.dU[j])
        end
    end
    all(valid) || throw(ArgumentError("нарушены Γ=n+p или поправка U в столбце истории"))
    return m
end

# Пары считаются только по верхнему треугольнику в том же порядке
# аргументов dot, что и при добавлении более позднего столбца.
function _modular_window_pairs!(f,m,workers)
    count = m*(m+1)÷2
    N._production_worker_ranges!(count,min(workers,count);nested=true) do _,lo,hi
        for index in lo:hi
            i,j = _la_sites(index)
            f(i,j)
        end
    end
end

function _modular_window_fixed(q,w,m)
    G = zeros(m,m)
    _modular_window_pairs!(m,q.workers) do i,j
        G[i,j] = G[j,i] = real(dot(w.residual[i],w.residual[j]))
    end
    h = _FieldMix(w.residual,w.trial,G,Tuple(w.scale))
    return h,G,(;h.trial,out=similar(first(h.trial)))
end

function _modular_window_joint(q,X,w,metric,m)
    defect(j) = (;dU=w.dU[j],profile=w.profile[j],number=w.number[j])
    h = _modular_anderson_history(q,X,metric,defect(1))
    append!(h.residual,w.residual)
    append!(h.trial,w.trial)
    for j in 1:m
        push!(h.defects,defect(j))
    end
    (;raw,wk,ring) = h
    _modular_window_pairs!(m,q.workers) do i,j
        a,b = h.residual[i],h.residual[j]
        offset = 0
        for g in 1:3
            value = 0.
            for weight in wk
                rows = offset+1:offset+ring
                value += weight*real(dot(view(a,rows),view(b,rows)))
                offset += ring
            end
            raw[i,j,g] = raw[j,i,g] = value
        end
        raw[i,j,4] = raw[j,i,4] = dot(w.dU[i],w.dU[j])
        raw[i,j,5] = raw[j,i,5] = dot(w.profile[i],w.profile[j])
        raw[i,j,6] = raw[j,i,6] = w.number[i]*w.number[j]
    end
    G,_,_ = _modular_anderson_gram!(h,m)
    return h,G,h
end

# Сначала точное совпадение. При смене реализации BLAS последние
# разряды скалярных произведений и собственных векторов могут отличаться.
function _modular_window_equal(A,B,rtol)
    A==B && return all(isfinite,A)
    scale = error = 0.
    for i in eachindex(A,B)
        scale = max(scale,abs(A[i]),abs(B[i]))
        error = max(error,abs(A[i]-B[i]))
    end
    return isfinite(scale) && error<=128eps(Float64)+rtol*scale
end

# x — выход именно подготовки, ещё до первого свободного шага.
# Не используем сохранённые коэффициенты для получения пробы. Она
# обязана повториться из матрицы Грама после той же коррекции знака
# и, в тепловом режиме, восстановления населённостей при прежнем μ.
function _modular_restore_window(q,x,window,metric,thermal)
    m = _modular_window_input(q,x,window,metric)
    n,p = _modular_blocks(x.n),_modular_blocks(x.p)
    # _field_unpack нужны тип и форма Γ. Подставляем n как образец,
    # не выделяя ещё одну полную матрицу для суммы n+p.
    X = (;r=n,n,p,h=ComplexF64[],x.U)
    h,G,buffers = metric===:fixed ? _modular_window_fixed(q,window,m) :
        _modular_window_joint(q,X,window,metric,m)
    _,coeff,_ = _modular_anderson_combine!(buffers,G,q.workers)
    _modular_window_equal(coeff,window.coeff,1.e-10) ||
        throw(ArgumentError("коэффициенты не воспроизводятся из столбцов окна Андерсона"))
    trial = _field_unpack(buffers.out,X)
    _modular_clipper(x.n)(trial,q.workers)
    a,b = _modular_unmix(trial.n,x.n),_modular_unmix(trial.p,x.p)
    thermal && _modular_reoccupy!(q.op,a,b,x.mu)
    _modular_window_equal(a,x.n,1.e-11) && _modular_window_equal(b,x.p,1.e-11) &&
        _modular_window_equal(trial.U,x.U,1.e-11) ||
        throw(ArgumentError("из окна Андерсона не восстанавливается последняя проба n,p,U"))
    return h
end
