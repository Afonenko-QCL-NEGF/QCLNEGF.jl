# Полный физический отклик на вещественной фазе при диагональных
# источниках и БДД. Слева записываем одну поверхность на узел,
# справа идём в обратном порядке. Малые блоки служат и для проверки
# BG=I во внешних периодах, где измеряемых центров нет.
function _modular_cell_scalar_workspace(nz,periods)
    matrix() = Matrix{ComplexF64}(undef,nz,nz)
    vector() = Vector{ComplexF64}(undef,nz)
    return (;left=Vector{_ModularDiagonalEnd}(undef,nz*periods),
        transfer=Vector{Float64}(undef,nz*periods),G=matrix(),L=matrix(),P=matrix(),
        diagonal=vector(),f=vector(),bn=vector(),bp=vector(),gl=vector(),gr=vector(),
        n=Vector{Float64}(undef,nz),p=Vector{Float64}(undef,nz))
end

function _modular_cell_scalar_input(q,x,phase,sigma=nothing)
    shifted = _modular_cell_problem(q,phase)
    (;line,op) = shifted
    (;nz,ne,nk) = op
    (;h,d,shift,counts,spaces,slots) = line
    nz>=2 && h>=1 && -ne<shift<ne && d==(iszero(shift) ? ne : abs(shift)) &&
        counts==unique([fld(ne,d),cld(ne,d)]) && length(spaces)==length(counts) &&
        1<=slots<=min(q.workers,d*nk) && 0<line.step<Inf && all(isfinite,line.z) ||
        throw(ArgumentError("неверная сетка, классы или число исполнителей БДД"))
    for (s,m) in zip(spaces,counts)
        s.nz==nz && s.periods==m+2h && s.offsets==(-fld(m,2)-h:cld(m,2)-1+h) &&
            size(s.geometry.diagonal)==(nz,nk) && length(s.geometry.links)==nz-1 ||
            throw(ArgumentError("различаются торцы или оси БДД"))
    end
    # В line учтены три полных входных ленты и полосный план на слот.
    # Здесь остаётся одна однородная лента и малые матрицы периода.
    longest = maximum(s->s.periods,spaces)
    scratch = big(slots)*(big(nz)*longest*(sizeof(_ModularDiagonalEnd)+8+32)+
        16*(3big(nz)^2+12big(nz)))
    output = 8big(ne)*nk*(6big(nz)^2+4big(nz)+2)
    scratch+output<=line.required_bytes<=q.storage.required_bytes<=q.max_bytes ||
        throw(ArgumentError("недостаточно памяти для полного диагонального отклика"))
    x isa NamedTuple && all(k->hasproperty(x,k),(:n,:p,:U,:mu)) &&
        x.mu isa Float64 && isfinite(x.mu) && x.U isa AbstractVector{Float64} &&
        length(x.U)==nz && all(isfinite,x.U) ||
        throw(ArgumentError("неверная пара источников, потенциал или химический потенциал"))
    compact = if x.n isa _ModularDiagonalArray
        _modular_cell_compact(q,x)
        x
    else
        _modular_validate_state(q,x)
        # Проверяются обе матрицы порознь, включая все внедиагональные
        # элементы. Даже точная компенсация недиагоналей в Γ недостаточна.
        _modular_compact(q,x)
    end
    if isnothing(sigma)
        sigma = _modular_cell_diagonal_sigma(q,compact,phase)
    else
        _modular_diagonal_positive(compact.n)
        _modular_diagonal_positive(compact.p)
    end
    _modular_diagonal_check(shifted,sigma,compact.n,compact.p,compact.U)
    return shifted,compact,sigma
end

# Для левой поверхности gᵢ=uᵢ/vᵢ, uᵢ=vᵢ₋₁/sᵢ. Храним tᵢ₋₁/sᵢ.
# В произведениях по столбцу промежуточные v сокращаются, поэтому
# даже при vᵢ=0 нет деления на нуль. Масштаб тот же, что в extend.
@inline function _modular_cell_scalar_extend(y,a,t,n,p)
    u = y.v
    v = a*u-abs2(t)*y.u
    s = max(abs(real(u)),abs(imag(u)),abs(real(v)),abs(imag(v)))
    next = _modular_diagonal_extend(y,a,abs2(t),n,p)
    return next,t/s
end

# Два независимых генератора по сторонам шва. Возвращаем именно
# L[слева,справа], чтобы использовать одну ориентацию на обоих торцах.
@inline function _modular_cell_scalar_seam(l,r,t)
    d = abs2(l.v*r.v-abs2(t)*l.u*r.u)
    isfinite(d) && d>0 || error("вырожденный шов открытой БДД")
    return t*(l.n*r.v*conj(r.u)+r.n*l.u*conj(l.v))/d
end

# В столбце j представляем Gᵢⱼ=uᵢ Fᵢⱼ при i≤j. Источники до i
# включительно дают в Lᵢⱼ ровно nᶫᵢ Fᵢᵢ conj(Fᵢⱼ). Остальные
# дают uᵢ Bᵢⱼ. Сдвигая i влево, переносим в B очередную локальную
# инжекцию, без вычитания соседних поверхностей. Для P идёт свой B.
function _modular_cell_scalar_columns!(ws,base,nz,right_factor)
    (;left,transfer,G,L,P,f,bn,bp,n,p,gl,gr) = ws
    sum_f = 0.
    @inbounds for j in nz:-1:1
        a = base+j
        gr[j] = left[a].u*right_factor
        right_factor *= transfer[a]
        h,b,c = f[j],bn[j],bp[j]
        for i in j-1:-1:1
            r = base+i
            scale = transfer[r+1]
            g = conj(G[i+1,j])
            b = scale*(b+n[i+1]*f[i+1]*g)
            c = scale*(c+p[i+1]*f[i+1]*g)
            h *= scale
            l = left[r]
            G[i,j] = G[j,i] = l.u*h
            factor = f[i]*conj(h)
            L[i,j] = l.n*factor+l.u*b
            P[i,j] = l.p*factor+l.u*c
            L[j,i] = conj(L[i,j])
            P[j,i] = conj(P[i,j])
        end
        gl[j] = base==0 ? zero(ComplexF64) : left[base].u*(transfer[base+1]*h)
        sum_f += abs2(h)
    end
    # Соседний блок G имеет ранг один. Для знаменателя невязки
    # используем его полную норму, не сохраняя второй квадратный блок.
    base==0 && return 0.
    scale = transfer[base+1]
    total = 0.
    @inbounds for i in base:-1:base-nz+1
        total += abs2(left[i].u*scale)
        scale *= transfer[i]
    end
    return sqrt(total)*sqrt(sum_f)
end

function _modular_cell_scalar_dyson(ws,H,base,tleft,tright,norm_left,norm_right)
    (;G,gl,gr,diagonal) = ws
    nz = length(diagonal)
    defect = normB = normG = 0.
    @inbounds for i in 1:nz
        normB += abs2(diagonal[i])
        i<nz && (normB+=2abs2(H.ev[base+i]))
        for j in 1:nz
            g = G[i,j]
            v = diagonal[i]*g-(i==j)
            v -= i==1 ? tleft*gl[j] : H.ev[base+i-1]*G[i-1,j]
            v -= i==nz ? tright*gr[j] : H.ev[base+i]*G[i+1,j]
            defect += abs2(v)
            normG += abs2(g)
        end
    end
    scale = sqrt(normB)*sqrt(normG)+abs(tleft)*norm_left+abs(tright)*norm_right
    isfinite(scale) && isfinite(defect) || error("нечисловая невязка диагональной БДД")
    return sqrt(defect)/max(scale,1.)
end

function _modular_cell_scalar_store!(out,ws,H,base,sigma,row,e,k,lo,hi)
    (;G,L,P,n) = ws
    nz = length(n)
    copyto!(view(out.G,:,:,e,k),G)
    copyto!(view(out.L,:,:,e,k),L)
    copyto!(view(out.P,:,:,e,k),P)
    J = out.face_current
    J[1,e,k] = 2*(H.ev[base]*imag(lo))
    J[nz+1,e,k] = 2*(H.ev[base+nz]*imag(hi))
    @inbounds for i in 1:nz-1
        J[i+1,e,k] = 2*(H.ev[base+i]*imag(L[i,i+1]))
    end
    # Полная координатная рама. Считаем и физическую и проектированную
    # части на швах, как в _modular_coordinate_balance. Тождественный
    # проектор должен дать нуль с точностью округления.
    @inbounds for i in 1:nz
        collision = 2imag(sigma[i,row,k]*L[i,i]+n[i]*conj(G[i,i]))
        local_term = H.dv[base+i]*L[i,i]
        i>1 && (local_term+=H.ev[base+i-1]*L[i-1,i])
        i<nz && (local_term+=H.ev[base+i]*L[i+1,i])
        projected = local_term
        i==1 && (projected+=H.ev[base]*lo)
        i==nz && (projected+=H.ev[base+nz]*conj(hi))
        excluded = 2imag(local_term-projected)
        i==1 && (excluded+=J[1,e,k])
        i==nz && (excluded-=J[nz+1,e,k])
        out.collision[i,e,k] = collision
        out.excluded[i,e,k] = excluded
        out.continuity[i,e,k] = J[i,e,k]-J[i+1,e,k]+collision-excluded
    end
    return nothing
end

function _modular_cell_scalar_class!(out,ws,line,H,sigma,x,pad,lane,k)
    (;M,nz,shift,h,counts,spaces,voltage,z) = line
    (;origin,centres) = _modular_class(M,shift,lane)
    space = spaces[length(centres)-first(counts)+1]
    E = z[origin]
    (;left,transfer,diagonal,f,G,L,P,bn,bp) = ws
    y = _MODULAR_DIAGONAL_FREE
    for (j,m) in enumerate(space.offsets)
        e = origin+m*shift
        for i in 1:nz
            a = (j-1)*nz+i
            s,n,p = _modular_diagonal_source(sigma,x.n,x.p,i,e,k,pad)
            t = a==1 ? 0. : H.ev[a-1]
            y,transfer[a] = _modular_cell_scalar_extend(y,(E-H.dv[a])-s,t,n,p)
            left[a] = y
        end
    end
    right = _MODULAR_DIAGONAL_FREE
    norm_right = residual = 0.
    # Σ диагональна, поэтому Gᵀ=G. У двух соседних блоков проверяем
    # (BG)ᵢ,ᵢ₊₁ и (BG)ᵢ₊₁,ᵢ по обе стороны физической связи i.
    next_diag = next_row = 0.0im
    next_scale = 0.
    for j in space.periods:-1:1
        m = space.offsets[j]
        e = origin+m*shift
        base = (j-1)*nz
        observe = h<j<=space.periods-h
        tleft = j==1 ? 0. : H.ev[base]
        tright = j==space.periods ? 0. : H.ev[base+nz]
        hi = observe ? _modular_cell_scalar_seam(left[base+nz],right,tright) : zero(ComplexF64)
        right_factor = zero(ComplexF64)
        for i in nz:-1:1
            a = base+i
            s,n,p = _modular_diagonal_source(sigma,x.n,x.p,i,e,k,pad)
            ws.n[i],ws.p[i] = n,p
            diagonal[i] = (E-H.dv[a])-s
            t = i==nz ? tright : H.ev[a]
            t2 = abs2(t)
            l = left[a]
            denom = l.v*right.v-t2*l.u*right.u
            L[i,i],P[i,i] = _modular_diagonal_join(l,right,t2)
            f[i] = right.v/denom
            G[i,i] = l.u*f[i]
            factor = (t2*conj(l.u))/abs2(denom)
            bn[i],bp[i] = factor*right.n,factor*right.p
            i==nz && (right_factor=t*right.u/denom)
            right = _modular_diagonal_extend(right,diagonal[i],t2,n,p)
        end
        norm_left = _modular_cell_scalar_columns!(ws,base,nz,right_factor)
        err = _modular_cell_scalar_dyson(ws,H,base,tleft,tright,norm_left,norm_right)
        residual = max(residual,err)
        if j<space.periods
            a,b = diagonal[end]*ws.gr[end],H.ev[base+nz-1]*ws.gr[end-1]
            c,d = tright*next_diag,tright*G[end,end]
            seam = max(abs(a-b-c)/max(1.,abs(a)+abs(b)+abs(c)),
                abs(next_row-d)/max(1.,next_scale+abs(d)))
            isfinite(seam) || error("нечисловая невязка шва БДД")
            residual = max(residual,seam)
        end
        a,b = diagonal[1]*ws.gl[1],H.ev[base+1]*ws.gl[2]
        next_diag,next_row,next_scale = G[1,1],a-b,abs(a)+abs(b)
        norm_right = norm_left
        if observe
            1<=e<=M && abs(E+m*voltage-z[e])<=256eps(Float64)*max(1.,abs(z[e]),abs(E)) ||
                error("неверный сдвиг энергетического класса")
            lo = _modular_cell_scalar_seam(left[base],right,tleft)
            _modular_cell_scalar_store!(out,ws,H,base,sigma,e+pad,e,k,lo,hi)
        end
    end
    for m in centres
        out.residual[origin+m*shift,k] = residual
    end
    return nothing
end

# x может быть полным состоянием или результатом _modular_compact(q,x).
# Результат имеет все поля linked_modular_cell_phase(...;balance=true).
function _modular_cell_diagonal_green(q,x,phase;sigma=nothing)
    shifted,compact,sigma = _modular_cell_scalar_input(q,x,phase,sigma)
    (;line,pad) = shifted
    (;nz,M,nk,slots,d,counts,spaces,shift,voltage) = line
    matrix() = Array{ComplexF64}(undef,nz,nz,M,nk)
    profile() = Array{Float64}(undef,nz,M,nk)
    out = (;G=matrix(),L=matrix(),P=matrix(),face_current=Array{Float64}(undef,nz+1,M,nk),
        residual=fill(NaN,M,nk),collision=profile(),excluded=profile(),continuity=profile())
    N._production_worker_ranges!(d*nk,slots;nested=true) do _,lo,hi
        ws = _modular_cell_scalar_workspace(nz,maximum(s->s.periods,spaces))
        previous = (0,0)
        H = nothing
        for job in lo:hi
            lane,k = mod1(job,d),cld(job,d)
            block = length(_modular_class(M,shift,lane).centres)-first(counts)+1
            if (block,k)!=previous
                H = _modular_open_hamiltonian(spaces[block],k,compact.U,voltage)
                previous = (block,k)
            end
            _modular_cell_scalar_class!(out,ws,line,H,sigma,compact,pad,lane,k)
        end
    end
    all(A->all(isfinite,A),out) || error("неполный или нечисловой отклик БДД")
    return out
end
