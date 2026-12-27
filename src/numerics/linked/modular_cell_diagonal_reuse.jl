# Постоянная часть одной компактной подстановки. Как у диагональной
# дисперсии, nz*nk независимых задач длины ne. Диапазон нужен только
# для формы плана и не хранит значения инжекций.
function _modular_cell_reuse_layout(q)
    (;nz,ne,nk) = q.op
    jobs = Base.checked_mul(nz,nk)
    ids = reshape(Base.OneTo(Base.checked_mul(ne,jobs)),1,1,ne,jobs)
    plan = _modular_sigma_plan(ids,ids,q.pad,q.workers,q.max_bytes)
    (;slots,d,spaces,counts,h,shift) = q.line
    h>=1 && -ne<shift<ne && d==(iszero(shift) ? ne : abs(shift)) &&
        1<=slots<=_matsubara_resolvent_workers(q.workers,d*nk) &&
        counts==unique([fld(ne,d),cld(ne,d)]) && length(spaces)==length(counts) ||
        throw(ArgumentError("неверные классы или число лент диагонального отклика"))
    for (s,m) in zip(spaces,counts)
        s.nz==nz && s.periods==m+2h && s.offsets==(-fld(m,2)-h:cld(m,2)-1+h) &&
            size(s.geometry.diagonal)==(nz,nk) && length(s.geometry.links)==nz-1 ||
            throw(ArgumentError("различаются торцы или оси БДД"))
    end
    # Ленты, H и обе кинетики учитывает общий план диагональной цепи.
    # Дополнительно остаются спектры Γ, по одному вектору на работника,
    # два ядра (центр и текущая фаза), Σ, снимок n,p и одна ось энергии.
    fft = sizeof(ComplexF64)*(big(plan.count)*(big(jobs)+plan.slots+2)+big(jobs)*plan.span)
    copies = sizeof(Float64)*(2big(jobs)+1)*ne
    tables = 1024*(big(plan.slots)+slots+big(nk)*length(spaces)+8)
    extra = _modular_diagonal_bytes(q)+fft+copies+tables
    required = big(q.storage.required_bytes)+extra
    required<=typemax(Int) || throw(ArgumentError("переполнение бюджета повторного отклика"))
    return (;plan,extra_bytes=Int(extra),required_bytes=Int(required))
end

_modular_cell_reuse_bytes(q) = _modular_cell_reuse_layout(q).extra_bytes

function _modular_cell_reuse_fft(plan,n,p)
    (;ne,count,span,slots) = plan
    nz,_,nk = size(n)
    (;kernel,forward,backward) = _modular_sigma_kernel(plan)
    work = [similar(kernel) for _ in 1:slots]
    spectrum = Matrix{ComplexF64}(undef,count,nz*nk)
    N._production_worker_ranges!(nz*nk,slots;nested=true) do slot,lo,hi
        y = work[slot]
        for job in lo:hi
            i,k = mod1(job,nz),cld(job,nz)
            @inbounds for e in 1:ne
                y[e] = n[i,e,k]+p[i,e,k]
            end
            fill!(view(y,ne+1:count),0.)
            forward*y
            copyto!(view(spectrum,:,job),y)
        end
    end
    sigma = Array{ComplexF64}(undef,nz,span,nk)
    return (;plan,forward,backward,centre=kernel,kernel=similar(kernel),work,spectrum,sigma)
end

# Как в _modular_diagonal_sigma, сначала Γ̂ * K̂, затем ненормированное
# обратное БПФ. Мнимую часть ставим из исходной Γ даже для пробной пары.
function _modular_cell_reuse_sigma!(ws,t::Float64)
    (;q,n,p,line,fft,phase) = ws
    (;spectrum,work,sigma,forward,backward) = fft
    phase[]==t && return sigma
    # Не оставляем отметку о прежней фазе при отказе посередине записи.
    phase[] = NaN
    (;nz,ne,nk,en,step) = q.op
    (;radius,count,slots,pad,span) = fft.plan
    z = line.z
    kernel = if iszero(t)
        copyto!(z,q.line.z)
        fft.centre
    else
        z .= en .+ t*step
        all(i->isfinite(z[i]) && z[i]!=en[i] && (i==1 || z[i]>z[i-1]),eachindex(z)) ||
            throw(ArgumentError("сдвиг энергетической сетки не представим с заданной точностью"))
        tmp = fft.kernel
        fill!(tmp,0.)
        _modular_cell_kernel!(tmp,radius,t)
        forward*tmp
        tmp ./= count
        tmp
    end
    N._production_worker_ranges!(nz*nk,slots;nested=true) do slot,lo,hi
        y = work[slot]
        for job in lo:hi
            i,k = mod1(job,nz),cld(job,nz)
            y .= view(spectrum,:,job) .* kernel
            backward*y
            @inbounds for row in 1:span
                e = row-pad
                h = y[e>0 ? e : count+e]
                width = 1<=e<=ne ? n[i,e,k]+p[i,e,k] : 0.
                sigma[i,row,k] = complex(real(h),-.5width)
            end
        end
    end
    all(isfinite,sigma) || throw(ArgumentError("неконечная диагональная самоэнергия"))
    phase[] = t
    return sigma
end

"""
    _modular_cell_reuse(q,x)

Зафиксировать одну компактную пару n,p и потенциал U в E₀ для всех
вещественных фаз этой подстановки. Оси и геометрия q должны оставаться
неизменными. При смене состояния требуется новый вызов. Сразу готова
дисперсия центра. Внешняя полоса и оба торца берутся из q.

В `required_bytes` входят основной план задачи и рабочие массивы.
Как у планировщика Σ, внутреннюю память FFTW и удерживаемые копии
результатов учитывает вызывающая сторона. Объект работает последовательно.
"""
function _modular_cell_reuse(q,x)
    _modular_cell_compact(q,x)
    _modular_cell_offset(q,0.)
    (;nz,nk,counts,slots,spaces,voltage) = q.line
    hasproperty(x,:U) && x.U isa AbstractVector{Float64} && length(x.U)==nz ||
        throw(DimensionMismatch("для повторного отклика нужен потенциал Float64 на периоде"))
    Base.require_one_based_indexing(x.n,x.p,x.U)
    (;plan,required_bytes) = _modular_cell_reuse_layout(q)
    required_bytes<=q.max_bytes ||
        throw(ArgumentError("рабочие массивы повторного отклика требуют $required_bytes байт"))
    all(isfinite,x.U) || throw(ArgumentError("неконечный потенциал"))
    _modular_diagonal_positive(x.n)
    _modular_diagonal_positive(x.p)
    n = copyto!(Array{Float64}(undef,size(x.n)),x.n)
    p = copyto!(similar(n),x.p)
    fft = _modular_cell_reuse_fft(plan,n,p)
    line = (;q.line...,z=copy(q.line.z))
    H = [_modular_open_hamiltonian(space,k,x.U,voltage) for space in spaces,k in 1:nk]
    tapes = [Vector{_ModularDiagonalEnd}(undef,nz*maximum(counts)) for _ in 1:slots]
    ws = (;q,n,p,line,H,fft,tapes,L=similar(n),P=similar(p),phase=Ref(NaN),required_bytes)
    sigma = _modular_cell_reuse_sigma!(ws,0.)
    _modular_diagonal_check(q,sigma,n,p,x.U)
    return ws
end

function _modular_cell_reuse_green!(ws,phase,n,p)
    (;q,L,P,tapes,line,H) = ws
    t = _modular_cell_offset(q,phase)
    sigma = _modular_cell_reuse_sigma!(ws,t)
    (;d,nk,slots) = line
    fill!(L,NaN)
    fill!(P,NaN)
    N._production_worker_ranges!(d*nk,slots;nested=true) do slot,lo,hi
        tape = tapes[slot]
        for index in lo:hi
            lane,k = mod1(index,d),cld(index,d)
            _modular_diagonal_class!(L,P,tape,line,H,sigma,n,p,q.pad,lane,k)
        end
    end
    all(isfinite,L) && all(isfinite,P) || error("неполный или нечисловой диагональный отклик")
    return (;L,P)
end

"""
    _modular_cell_reuse!(ws,phase)
    _modular_cell_reuse!(ws,phase,n,p)

Вернуть диагонали L,P на фазе внутри ячейки. Вторая форма меняет только
две правые части при той же исходной Γ и U. Следующий вызов затирает
оба массива ответа. Для отложенного использования, например в качестве
центра нескольких правил, сразу сохраните `map(copy,result)`.
"""
_modular_cell_reuse!(ws,phase) = _modular_cell_reuse_green!(ws,phase,ws.n,ws.p)

function _modular_cell_reuse!(ws,phase,n,p)
    _modular_cell_compact(ws.q,(;n,p))
    Base.require_one_based_indexing(n,p)
    for X in (n,p)
        !Base.mightalias(X,ws.L) && !Base.mightalias(X,ws.P) && all(isfinite,X) ||
            throw(ArgumentError("нужны конечные пробные инжекции отдельно от буферов ответа"))
    end
    return _modular_cell_reuse_green!(ws,phase,n,p)
end
