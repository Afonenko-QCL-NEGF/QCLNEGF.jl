# Исследовательский вариант. Объёмный деформационный потенциал, одна
# продольная ветвь, без подгоночной ширины или добавочного упругого канала.
export InelasticLA, linked_inelastic_la, scatter_la_packed!, la_storage

"""Парные пространственные ядра LA с параметрами исходной сетки и правила интегрирования."""
struct InelasticLA
    frame::Matrix{ComplexF64}
    weights_k::Vector{Float64}
    energy::Vector{Float64}
    sites::Vector{Float64}
    widths::Vector{Float64}
    radii::Vector{Float64}
    # Ξ [J], ρ [kg/m³], v [m/s], T [K], E₀ [J], L₀ [m], ħω_LO [J].
    physical::NTuple{7,Float64}
    nangle::Int
    order::Int
    phase_limit::Float64
    stride::Int
    workers::Int
    kT::Float64
    step::Float64
    cutoff::Float64
    vertex::Symbol
    emission::Vector{Float64}
    absorption::Vector{Float64}
    # Один блок на неупорядоченную пару колец и сдвиг, без индекса энергии.
    covariance::Array{Float64,4}
end

_la_pair(i,j) = min(i,j) + (max(i,j)-1)*max(i,j)÷2

function _la_sites(pair)
    j = (isqrt(8pair-7)+1)÷2
    return pair-j*(j-1)÷2,j
end

function _la_physical(p,s)
    return (Float64(ustrip(u"J",p.Ξ)),Float64(ustrip(u"kg/m^3",p.ρ_m)),
        Float64(ustrip(u"m/s",p.v_s)),Float64(ustrip(u"K",p.Tᴸ)),
        s.E₀_J,s.L₀_m,Float64(ustrip(u"J",p.ħωᴸᴼ)))
end

function _check_linked_period(p,s,g,nz)
    hasproperty(g,:x) && hasproperty(g,:wˣ) ||
        throw(ArgumentError("provide actual cell centers and widths for the linked period"))
    length(g.x)==length(g.wˣ)==nz>0 ||
        throw(DimensionMismatch("spatial grid does not match the coordinate frame"))
    faces,_,tolerance = RefOps._required_spatial_faces(p,s)
    RefOps._check_spatial_grid_faces(g.x,g.wˣ,(;faces,tolerance))
    abs(first(g.x)-first(g.wˣ)/2)≤tolerance &&
        abs(last(g.x)+last(g.wˣ)/2-last(faces))≤tolerance ||
        throw(ArgumentError("the grid must cover exactly one physical period"))
    return nothing
end

function _check_la_model(la,p,s,g)
    la.physical==_la_physical(p,s) && la.radii==g.κ && la.weights_k==g.wᵏ &&
        la.sites==g.x && la.widths==g.wˣ && la.energy==g.ε ||
        throw(ArgumentError("rebuild LA after changing physical inputs or axes"))
    return _check_linked_period(p,s,g,size(la.frame,1))
end

function _la_parameters(p,s,step,cutoff)
    L,E = s.L₀_m,s.E₀_J
    D = ustrip(u"J",p.Ξ)
    ρ = ustrip(u"kg/m^3",p.ρ_m)
    v = ustrip(u"m/s",p.v_s)
    hv = ustrip(u"J*s",CODATA.ħ)*v/(L*E)
    kT = ustrip(u"J",CODATA.kᴮ*p.Tᴸ)/E
    cap = ustrip(u"J",cutoff)/E
    scale = D^2*kT/(ρ*v^2*L^3*E)
    all(x->isfinite(x) && x>0,(step,cap,hv,kT,ρ,scale)) ||
        throw(ArgumentError("nonpositive or invalid LA parameter"))
    shifts = ceil(Int,cap/step)
    return (;step,hv,kT,cap,scale,shifts,qmax=cap/hv)
end

# В scale уже вынесено kBT. Предел x/(1−e^-x) непрерывен.
function _la_bose(a)
    emission = [j==0 ? 0.5 : (x=j*a.step/a.kT; x/(-2expm1(-x))) for j in 0:a.shifts]
    absorption = [emission[j+1]*exp(-j*a.step/a.kT) for j in 0:a.shifts]
    return emission,absorption
end

# Цены основных массивов, отдельно от входа, результата, BLAS и рантайма.
"""
    la_storage(nz,r,nk,ne,shifts,workers=1)

Основные массивы в байтах для парных ядер LA, рабочего пространства и их пика.
Число положительных сдвигов равно ceil(cutoff/ΔE). Оперативную память
вызывающей задачи, вход, выход, рантайм и служебные буферы библиотек
учитывайте сверх этой оценки.
"""
function la_storage(nz,r,nk,ne,shifts,workers=1)
    all(n->n isa Integer && n>0,(nz,r,nk,ne,shifts,workers)) ||
        throw(ArgumentError("positive grid sizes and workers required"))
    z,b,k,e,j,w = big.((nz,big(r)^2,nk,ne,big(shifts)+1,workers))
    kernel = 8z^2*j*(k*(k+1)÷2)
    transform = 16z*b
    # Один G=B'CB и действительная упакованная вершина на работника.
    workspace = w*(16z^2 + 16z*b + 24b^2 + 16b*e)
    init = w*8z*256
    metadata = 16z*r+8(2k+e+2j+2z)
    return (;kernel,workspace,peak=kernel+metadata+max(init,transform+workspace))
end

function _la_input(p,s,g,frame,cutoff,workers,max_bytes,vertex)
    nz,r = size(frame)
    nk,ne = length(g.κ),length(g.ε)
    nz==length(g.x)==length(g.wˣ)>0 && nk==length(g.wᵏ)>0 && 0<r≤nz ||
        throw(DimensionMismatch("invalid LA dimensions"))
    all(x->isfinite(x)&&x≥0,g.κ) && all(i->g.κ[i]>g.κ[i-1],2:nk) &&
        all(x->isfinite(x)&&x>0,g.wᵏ) ||
        throw(ArgumentError("LA requires ordered radii and positive ring weights"))
    workers>0 && max_bytes>0 && vertex in (:cell,:point) ||
        throw(ArgumentError("invalid LA resources or vertex"))
    step,stride = _thermal_spacing(g.ε,N.scaled_value(p.ħωᴸᴼ,s,:energy))
    a = _la_parameters(p,s,step,cutoff)
    a.shifts<ne || throw(ArgumentError("LA cutoff exceeds the represented energy band"))
    nthreads = min(workers,Threads.nthreads(:default),nk)
    storage = la_storage(nz,r,nk,ne,a.shifts,nthreads)
    storage.peak≤max_bytes || throw(ArgumentError("LA needs $(storage.peak) bytes for main arrays, budget $max_bytes"))
    norm(frame'*frame-I)/sqrt(r)<1e-10 ||
        throw(ArgumentError("LA frame must be orthonormal"))
    _check_linked_period(p,s,g,nz)
    return a,stride,nthreads
end

function _la_flush!(out,Y,n)
    n>0 || return
    F = @view Y[:,1:n]
    mul!(out,F,transpose(F),1.,1.)
    return nothing
end

# Binning in true qz, not in Q. The square-root singularity of the Q
# Jacobian at Q=q never appears. ±qz share one positive cos/sin Gram sum.
function _la_shell!(out,Y,x,widths,k,kp,m,a,rule,nangle,phase_limit,angles=nothing)
    fill!(out,0.)
    n = 0
    span = last(x)-first(x)+(isnothing(widths) ? 0. : maximum(widths))
    knots = (max(0,m-1)*a.step, min(m*a.step,a.cap), min((m+1)*a.step,a.cap))
    count = iszero(k*kp) ? 1 : nangle
    for j in 1:count
        # Симметричная средняя по φ от 0 до π, при нуле k угол несущественен.
        independent = !isnothing(angles) && !iszero(k*kp)
        sine = independent ? sin(angles.nodes[j]/2) : sinpi((j-0.5)/(2count))
        q = hypot(k-kp,2sqrt(k*kp)*sine)
        q<a.qmax || continue
        for knot in 1:2
            qlo,qhi = knots[knot]/a.hv,knots[knot+1]/a.hv
            qhi>max(q,qlo) || continue
            lo = sqrt(max(0.,(qlo-q)*(qlo+q)))
            hi = sqrt(max(0.,(qhi-q)*(qhi+q)))
            # Densify long oscillatory panels and resolve the narrow bend
            # hypot(q,qz) near qz=0 at small but nonzero q.
            while lo<hi
                right = min(hi, lo+phase_limit/max(span,eps()), q>0 ? 2lo+q : hi)
                right>lo || error("LA shell subdivision reached machine precision")
                d = (right-lo)/2
                for l in eachindex(rule.nodes)
                    z = lo+d*(1+rule.nodes[l])
                    hat = max(0.,1-abs(a.hv*hypot(q,z)/a.step-m))
                    amp = independent ? sqrt(a.scale*hat*d*rule.weights[l]*angles.weights[j]/π) :
                        sqrt(a.scale*hat*d*rule.weights[l]/(π*count))
                    @inbounds for i in eachindex(x)
                        sn,cs = sincos(z*x[i])
                        f = isnothing(widths) ? amp : amp*sinc(z*widths[i]/(2π))
                        Y[i,n+1] = f*cs
                        Y[i,n+2] = f*sn
                    end
                    n += 2
                    if n==size(Y,2)
                        _la_flush!(out,Y,n)
                        n = 0
                    end
                end
                lo = right
            end
        end
    end
    _la_flush!(out,Y,n)
    return out
end

"""
    linked_inelastic_la(p,s,grids,frame; max_bytes, cutoff=19u"meV", vertex=:cell,
                        order=16, nangle=32, phase_limit=8., workers=1)

Предвычисляет парные ядра LA. Общая сетка состоит из ячеек одинаковой
ширины с точным целым сдвигом LO. Вершина :cell усредняет фазу по ячейке,
:point оставляет фазу центра. Бюджет ограничивает основные массивы этого
оператора сверх входов и выхода. Резервы Julia и BLAS учитывает вызывающий.
Вне энергетического окна вклады в прямую сумму сдвигов равны нулю.
"""
function linked_inelastic_la(p,s,g,frame;max_bytes::Integer,cutoff=19u"meV",
        vertex::Symbol=:cell,order::Int=16,nangle::Int=32,phase_limit::Real=8.,workers::Int=1)
    2≤order≤128 && nangle>0 && isfinite(phase_limit) && phase_limit>0 ||
        throw(ArgumentError("invalid LA quadrature"))
    a,stride,nthreads = _la_input(p,s,g,frame,cutoff,workers,max_bytes,vertex)
    nz,nk = length(g.x),length(g.κ)
    emission,absorption = _la_bose(a)
    rule = gauss_rule(order)
    Y = [Matrix{Float64}(undef,nz,256) for _ in 1:nthreads]
    C = Array{Float64}(undef,nz,nz,a.shifts+1,nk*(nk+1)÷2)
    widths = vertex===:point ? nothing : g.wˣ
    N._production_worker_ranges!(size(C,4),nthreads;nested=true) do slot,lo,hi
        for pair in lo:hi
            i,j = _la_sites(pair)
            for m in 0:a.shifts
                _la_shell!(view(C,:,:,m+1,pair),Y[slot],g.x,widths,g.κ[i],g.κ[j],
                    m,a,rule,nangle,phase_limit)
            end
        end
    end
    return InelasticLA(Matrix{ComplexF64}(frame),collect(Float64,g.wᵏ),collect(Float64,g.ε),
        collect(Float64,g.x),collect(Float64,g.wˣ),collect(Float64,g.κ),_la_physical(p,s),
        nangle,order,phase_limit,stride,nthreads,a.kT,a.step,a.cap,
        vertex,emission,absorption,C)
end
# Формат pack_hermitian!: диагональ, затем пары Re,Im верхнего треугольника.
# Для пары колец и оболочки один раз проецируем B' C B и применяем к L и U
# всех входных энергий. Вектор сдвига не материализуется.
function _la_workspace(nz,b,ne)
    return (;C=Matrix{ComplexF64}(undef,nz,nz),tmp=Matrix{ComplexF64}(undef,nz,b),
        G=Matrix{ComplexF64}(undef,b,b),T=Matrix{Float64}(undef,b,b),
        acted=Array{Float64}(undef,b,2,ne))
end

function _la_kernels!(dest,green,la,B,ws,kout,factors)
    r = size(la.frame,2)
    b,_,ne,nk = size(green)
    fill!(dest,0.)
    @views for kin in 1:nk
        pair = _la_pair(kin,kout)
        g = reshape(green[:,:,:,kin],b,2ne)
        for t in eachindex(la.emission)
            ws.C .= la.covariance[:,:,t,pair]
            mul!(ws.tmp,ws.C,B)
            mul!(ws.G,B',ws.tmp)
            _packed_vertex!(ws.T,reshape(ws.G,r,r,r,r),r)
            if isnothing(factors)
                mul!(reshape(ws.acted,b,2ne),ws.T,g)
            else
                mul!(ws.acted[:,1,:],ws.T,green[:,1,:,kin])
                for e in 1:ne
                    f,u = factors[e]
                    @inbounds @simd for i in 1:b
                        ws.acted[i,2,e] = u*ws.acted[i,1,e]
                        ws.acted[i,1,e] *= f
                    end
                end
            end
            m = t-1
            em = la.weights_k[kin]*la.emission[t]
            ab = la.weights_k[kin]*la.absorption[t]
            @inbounds for low in 1:ne-m
                high = low+m
                @simd for i in 1:b
                    dest[i,1,low] += em*ws.acted[i,1,high]
                    dest[i,2,high] += em*ws.acted[i,2,low]
                    dest[i,1,high] += ab*ws.acted[i,1,low]
                    dest[i,2,low] += ab*ws.acted[i,2,high]
                end
            end
        end
    end
    return nothing
end

"""
    scatter_la_packed!(dest,green,la; workers=la.workers)

Пересчитать только LA на общих ячейках энергии. Обе матрицы имеют форму
r² × 2 × E × k. Порядок компонент −iG<, iG>. За окном нулевое продолжение.
При строго вещественной матрице базиса ранга больше единицы вещественный
симметричный и мнимый кососимметричный блоки обрабатываются отдельно.
Потоки делят диапазон выходных пар (k, E), включая границы соседних колец.
При ненулевой мнимой части любого элемента базиса используется полная
проекция. Оценка `la_storage` покрывает рабочие массивы обеих ветвей.
"""
function scatter_la_packed!(dest,green,la::InelasticLA;workers::Integer=la.workers)
    return _scatter_la_packed!(dest,green,la,workers,nothing)
end

# При строго вещественной Q столбцы B_ia и B_ai совпадают. Храним каждое
# произведение один раз в порядке диагоналей и верхнего треугольника.
function _la_real_products(q)
    nz,r = size(q)
    m = r*(r+1)÷2
    B = Matrix{Float64}(undef,nz,m)
    pair = Matrix{Int}(undef,r,r)
    index = r
    @inbounds for j in 1:r, i in 1:j
        i==j || (index+=1)
        pos = i==j ? i : index
        pair[i,j] = pair[j,i] = pos
        for z in 1:nz
            B[z,pos] = real(q[z,i])*real(q[z,j])
        end
    end
    return B,pair
end

function _la_real_workspace(nz,r,ne)
    d = r^2
    m = r*(r+1)÷2
    # X и Y занимают столько же, сколько acted старого маршрута.
    return (;m,tmp=Matrix{Float64}(undef,nz,m),G=Matrix{Float64}(undef,m,m),
        sym=Matrix{Float64}(undef,m,m),skew=Matrix{Float64}(undef,d-m,d-m),
        X=Matrix{Float64}(undef,d,ne),Y=Matrix{Float64}(undef,d,ne),
        scratch=Vector{Float64}(undef,d))
end

function _la_real_vertex!(w,pair)
    r = size(pair,1)
    G = w.G
    @inbounds for j in 1:r, i in 1:j
        row = pair[i,j]
        for a in 1:r
            w.sym[row,a] = G[pair[i,a],pair[j,a]]
        end
        for b in 2:r, a in 1:b-1
            col = pair[a,b]
            u = G[pair[i,a],pair[j,b]]
            v = G[pair[i,b],pair[j,a]]
            w.sym[row,col] = u+v
            i==j || (w.skew[row-r,col-r] = u-v)
        end
    end
    return nothing
end

function _la_pack_columns!(w,green,span,c,kin,r)
    @inbounds for e in span
        for i in 1:r
            w.X[i,e] = green[i,c,e,kin]
        end
        for i in 1:w.m-r
            w.X[r+i,e] = green[r+2i-1,c,e,kin]
            w.X[w.m+i,e] = green[r+2i,c,e,kin]
        end
    end
end

function _la_unpack_columns!(dest,w,lo,hi,r)
    @inbounds for e in lo:hi, c in 1:2
        for i in 1:2(w.m-r)
            w.scratch[i] = dest[r+i,c,e]
        end
        for i in 1:w.m-r
            dest[r+2i-1,c,e] = w.scratch[i]
            dest[r+2i,c,e] = w.scratch[w.m-r+i]
        end
    end
end

# Для каждого выхода сначала идёт вклад снизу, затем сверху. При m=0
# коэффициенты испускания и поглощения совпадают. Факторы Ферми берутся
# от входной энергии. Малый хвост сохраняется независимо для L и U.
function _la_real_shift!(dest,Y,lo,hi,m,em,ab,c,factors)
    d,ne = size(Y)
    weight_low,weight_high = c==1 ? (ab,em) : (em,ab)
    @inbounds for high in max(lo,1+m):hi
        low = high-m
        if isnothing(factors)
            @simd for i in 1:d
                dest[i,c,high] += weight_low*Y[i,low]
            end
        else
            f,u = factors[low]
            @simd for i in 1:d
                dest[i,1,high] += ab*(f*Y[i,low])
                dest[i,2,high] += em*(u*Y[i,low])
            end
        end
    end
    @inbounds for low in lo:min(hi,ne-m)
        high = low+m
        if isnothing(factors)
            @simd for i in 1:d
                dest[i,c,low] += weight_high*Y[i,high]
            end
        else
            f,u = factors[high]
            @simd for i in 1:d
                dest[i,1,low] += em*(f*Y[i,high])
                dest[i,2,low] += ab*(u*Y[i,high])
            end
        end
    end
    return nothing
end

function _la_real_segment!(dest,green,la,B,pair,w,kout,lo,hi,factors)
    d,_,ne,nk = size(green)
    r = size(pair,1)
    sym,skew = 1:w.m,w.m+1:d
    M = length(la.emission)-1
    span = max(1,lo-M):min(ne,hi+M)
    fill!(view(dest,:,:,lo:hi),0.)
    # На свободном шаге две независимые компоненты не делят занятие.
    components = isnothing(factors) ? 2 : 1
    @views for kin in 1:nk
        p = _la_pair(kin,kout)
        for c in 1:components
            _la_pack_columns!(w,green,span,c,kin,r)
            for t in eachindex(la.emission)
                mul!(w.tmp,la.covariance[:,:,t,p],B)
                mul!(w.G,B',w.tmp)
                _la_real_vertex!(w,pair)
                m = t-1
                columns = max(1,lo-m):min(ne,hi+m)
                mul!(w.Y[sym,columns],w.sym,w.X[sym,columns])
                mul!(w.Y[skew,columns],w.skew,w.X[skew,columns])
                em = la.weights_k[kin]*la.emission[t]
                ab = la.weights_k[kin]*la.absorption[t]
                _la_real_shift!(dest,w.Y,lo,hi,m,em,ab,c,factors)
            end
        end
    end
    _la_unpack_columns!(dest,w,lo,hi,r)
    return nothing
end

function _la_real_scatter!(dest,green,la,slots,factors)
    nz,r = size(la.frame)
    ne,nk = length(la.energy),length(la.weights_k)
    B,pair = _la_real_products(la.frame)
    # Каждый выход (k,E) принадлежит одному потоку. На разрезе кольца
    # оба читают соседние входы, но не суммируют частичные результаты.
    N._production_worker_ranges!(nk*ne,slots;nested=true) do _,lo,hi
        w = _la_real_workspace(nz,r,ne)
        for k in cld(lo,ne):cld(hi,ne)
            offset = (k-1)*ne
            first_e,last_e = max(lo-offset,1),min(hi-offset,ne)
            _la_real_segment!(view(dest,:,:,:,k),green,la,B,pair,w,k,first_e,last_e,factors)
        end
    end
    return dest
end

function _scatter_la_packed!(dest,green,la,workers,factors; split=true)
    q = la.frame
    nz,r = size(q)
    nk,ne = length(la.weights_k),length(la.energy)
    size(green)==size(dest)==(r^2,2,ne,nk) ||
        throw(DimensionMismatch("invalid LA occupation arrays"))
    !Base.mightalias(dest,green) && workers>0 ||
        throw(ArgumentError("LA requires distinct arrays and positive workers"))
    slots = min(workers,la.workers,Threads.nthreads(:default))
    if split && r>1 && all(isreal,q)
        return _la_real_scatter!(dest,green,la,slots,factors)
    end
    B = reshape([q[z,i]*conj(q[z,a]) for z in 1:nz,i in 1:r,a in 1:r],nz,r^2)
    N._production_worker_ranges!(nk,slots;nested=true) do slot,lo,hi
        ws = _la_workspace(nz,r^2,ne)
        for kout in lo:hi
            _la_kernels!(view(dest,:,:,:,kout),green,la,B,ws,kout,factors)
        end
    end
    return dest
end
