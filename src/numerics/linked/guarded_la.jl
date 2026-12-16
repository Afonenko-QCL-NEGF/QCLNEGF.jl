export la_guard_storage

const _LA_GUARD_TRIGGER = 5e-13
const _LA_GUARD_LIMIT = 2e-12
const _LA_GUARD_KMS = 1e-10

"""
    la_guard_storage(nz,r,nk,ne,shifts,workers=1; nfft=nothing)

Дополнительные основные массивы защищённой БПФ для неупругой LA в байтах.
`peak` ограничивает пик сверх входов, выхода и [`la_storage`](@ref), без
накладных расходов Julia, FFTW и BLAS. `workers` — число исполнителей LA.
`shifts` — максимальный сдвиг M в шагах энергии. Чётная длина `nfft` больше
2M, по умолчанию выбирается гладкая длина от 3M. Каждый блок выдаёт
`width = nfft - 2M` ячеек. `blocks` учитывает второе разбиение со сдвигом
на половину ширины, включая его последний неполный блок.
"""
function la_guard_storage(nz,r,nk,ne,shifts,workers=1; nfft=nothing)
    all(n->n isa Integer && 0<n≤typemax(Int),(nz,r,nk,ne,shifts,workers)) &&
        1<r≤nz && shifts<ne && shifts<typemax(Cint)÷2 ||
        throw(ArgumentError("invalid guarded LA dimensions"))
    M = Int(shifts)
    isnothing(nfft) && (nfft = 2nextprod((2,3,5),cld(3M,2)))
    nfft isa Integer && iseven(nfft) && 2M<nfft≤typemax(Cint) ||
        throw(ArgumentError("guarded LA needs an even FFT length greater than 2M"))
    nfft = Int(nfft)
    width = nfft-2M
    blocks = Int(cld(big(ne)+width÷2,width))
    z,r,k,e,w,f = big.((nz,r,nk,ne,workers,nfft÷2+1))
    d,m = r^2,r*(r+1)÷2
    h = d-m
    # Вершины чётного и нечётного подпространств на всех парах колец.
    kernel = 8(m^2+h^2)*f*(k*(k+1)÷2)
    build = 8(M+1)*(f+w*(m^2+h^2))
    # B, индексы пар и _la_real_workspace для сборки и прямых замен.
    repair = 8(z*m+d+w*(z*m+2m^2+h^2+2d*e+d))
    # X, Y, комплексные буферы, локальные масштабы и перестановка упаковки.
    fft = 64d*blocks*k*f+32d*nfft*w+16big(nfft)+8d
    # Второй ответ, признаки замен, веса Фробениуса, факторы на перепроверку.
    check = 16d*e*k + e*k + 8d + 16*e + 40w
    return (; nfft,width,blocks,kernel,build,repair,fft,check,
        peak=kernel+repair+max(build,fft+check))
end

# Для L коэффициенты eₘ и aₘ умножают входы при E+mΔE и E−mΔE,
# для U наоборот. Из eₘ/aₘ = exp(mΔE/kT) после локального масштабирования
# обе стороны получают √(eₘ aₘ). Множитель 2 учитывает обе половины m=0,
# а 1/N нормирует обратное ненормированное преобразование.
function _guarded_la_kernel(la,B,pair,work,nfft)
    M = length(la.emission)-1
    nf = nfft÷2+1
    m,h = size(B,2),length(pair)-size(B,2)
    pairs = size(la.covariance,4)
    coeff = [2sqrt(la.emission[t]*la.absorption[t])*cospi(2.0*(t-1)*(j-1)/nfft)/nfft
        for t in 1:M+1, j in 1:nf]
    even = Array{Float64}(undef,m,m,nf,pairs)
    odd = Array{Float64}(undef,h,h,nf,pairs)
    N._production_worker_ranges!(pairs,length(work);nested=true) do slot,lo,hi
        w = work[slot]
        Te = Matrix{Float64}(undef,m^2,M+1)
        To = Matrix{Float64}(undef,h^2,M+1)
        @views for p in lo:hi
            for t in 1:M+1
                mul!(w.tmp,la.covariance[:,:,t,p],B)
                mul!(w.G,B',w.tmp)
                _la_real_vertex!(w,pair)
                copyto!(Te[:,t],vec(w.sym))
                copyto!(To[:,t],vec(w.skew))
            end
            mul!(reshape(even[:,:,:,p],m^2,nf),Te,coeff)
            mul!(reshape(odd[:,:,:,p],h^2,nf),To,coeff)
        end
    end
    return even,odd
end

_guarded_la_row(mode,suspect=0,repaired=0,weighted=0.) =
    (;mode,suspect,repaired,relative=0.,kms=0.,weighted,unresolved=0)

Base.@kwdef mutable struct _GuardedLAStats
    calls::Int = 0
    audits::Int = 0
    direct::Int = 0
    suspect::Int = 0
    repaired::Int = 0
    max_relative::Float64 = 0.
    max_kms::Float64 = 0.
    max_weighted::Float64 = 0.
    shutdown::Bool = false
    direct_only::Bool = false
    last::Union{typeof(_guarded_la_row(:none)),typeof(_guarded_la_row(:none,0,0,nothing))} =
        _guarded_la_row(:none)
end

struct _GuardedLAPlan{C,W}
    la::InelasticLA
    measure::Matrix{Float64}
    cache::C
    repair::W
    weights::Vector{Float64}
    other::Array{Float64,4}
    flags::Matrix{Bool}
    peak_bytes::BigInt
    audit_period::Int
    stats::_GuardedLAStats
end

function _guarded_la_info(g::_GuardedLAPlan)
    (;nfft,width,blocks,workers) = g.cache
    (;peak_bytes,audit_period) = g
    (;calls,audits,direct,suspect,repaired,max_relative,max_kms,max_weighted,
        shutdown,direct_only,last) = g.stats
    return (;nfft,width,blocks,workers,peak_bytes,audit_period,calls,audits,direct,
        suspect,repaired,max_relative,max_kms,max_weighted,shutdown,direct_only,last)
end

function _guarded_la_plan(p;max_bytes::Integer,nfft=nothing,audit_period::Int=24)
    la = p.v.la
    la isa InelasticLA && all(isreal,la.frame) ||
        throw(ArgumentError("guarded LA needs inelastic LA with a real frame"))
    1≤audit_period≤24 || throw(ArgumentError("LA audit interval must be in 1:24"))
    (;nz,r,ne,nk) = p
    M = length(la.emission)-1
    size(la.frame)==(nz,r) && length(la.energy)==ne && length(la.weights_k)==nk &&
        size(p.weights)==(ne,nk) && length(la.absorption)==M+1 &&
        size(la.covariance)==(nz,nz,M+1,nk*(nk+1)÷2) ||
        throw(DimensionMismatch("inconsistent thermal LA model"))
    workers = min(la.workers,Threads.nthreads(:default),ne)
    storage = la_guard_storage(nz,r,nk,ne,M,workers;nfft)
    storage.peak≤min(max_bytes,typemax(Int)) ||
        throw(ArgumentError("guarded LA needs $(storage.peak) extra bytes, budget $max_bytes"))
    (;nfft,width,blocks) = storage
    # Не допускаем потерю малой компоненты при создании самого ядра.
    all(x->isfinite(x) && x≥floatmin(Float64),la.absorption) &&
        all(x->isfinite(x) && x>0,la.emission) &&
        (nfft-1)*la.step/(4la.kT) ≤ -log(floatmin(Float64)) ||
        throw(ArgumentError("guarded LA scaling exceeds normal Float64 range"))
    d,m,nf = r^2,r*(r+1)÷2,nfft÷2+1
    B,pair = _la_real_products(la.frame)
    work = [_la_real_workspace(nz,r,ne) for _ in 1:workers]
    even,odd = _guarded_la_kernel(la,B,pair,work,nfft)
    scale = [exp((c==1 ? 1 : -1)*(t-(nfft+1)/2)*la.step/(2la.kT))
        for t in 1:nfft,c in 1:2]
    packed = [1:r; r+1:2:d; r+2:2:d]
    buffers = [Array{ComplexF64}(undef,nfft,d,2) for _ in 1:workers]
    opts = (;flags=N.FFTW.ESTIMATE|N.FFTW.UNALIGNED,num_threads=1)
    forward = N.FFTW.plan_fft!(first(buffers),1;opts...)
    backward = N.FFTW.plan_bfft!(first(buffers),1;opts...)
    X = Array{Float64}(undef,d,4blocks,nk,nf)
    Y = similar(X)
    cache = (;d,m,ne,nk,M,nfft,width,blocks,nf,workers,scale,packed,buffers,
        forward,backward,even,odd,X,Y)
    other = Array{Float64}(undef,d,2,ne,nk)
    return _GuardedLAPlan(la,p.weights,cache,(;B,pair,work),pack_fro_weights(r),
        other,Matrix{Bool}(undef,ne,nk),storage.peak,audit_period,_GuardedLAStats())
end

# У равновесного спектра заданы множители Ферми. В поле обе матрицы независимы.
@inline _la_input(g, factors, i, c, e, k) = g[i,1,e,k]*factors[e][c]
@inline _la_input(g, ::Nothing, i, c, e, k) = g[i,c,e,k]

# Реальная и мнимая части БПФ, L и U — четыре столбца каждого блока.
# Шаг по t непрерывен в буфере, а в X и Y непрерывен индекс матрицы.
function _guarded_la_forward!(cache,green,factors,offset)
    (;X,ne,nk,d,nfft,M,blocks,width,nf,scale,buffers,workers,forward,packed) = cache
    N._production_worker_ranges!(blocks*nk,workers;nested=true) do slot,lo,hi
        tmp = buffers[slot]
        @inbounds for task in lo:hi
            k,block = cld(task,blocks),mod1(task,blocks)
            shift = (block-1)*width-M-offset
            for c in 1:2,tile in 1:8:nfft,i in 1:d,t in tile:min(nfft,tile+7)
                e = shift+t
                x = 1≤e≤ne ? _la_input(green,factors,packed[i],c,e,k) : 0.
                tmp[t,i,c] = complex(x*scale[t,c],0.)
            end
            forward*tmp
            for c in 1:2
                j = 4(block-1)+2c-1
                for tile in 1:8:nf,i in 1:d,f in tile:min(nf,tile+7)
                    X[i,j,k,f] = real(tmp[f,i,c])
                    X[i,j+1,k,f] = imag(tmp[f,i,c])
                end
            end
        end
    end
    return nothing
end

function _guarded_la_backward!(out,cache,offset)
    (;Y,ne,nk,d,nfft,M,blocks,width,nf,scale,buffers,workers,backward,packed) = cache
    N._production_worker_ranges!(blocks*nk,workers;nested=true) do slot,lo,hi
        tmp = buffers[slot]
        @inbounds for task in lo:hi
            k,block = cld(task,blocks),mod1(task,blocks)
            shift = (block-1)*width-M-offset
            for c in 1:2
                j = 4(block-1)+2c-1
                for tile in 1:8:nf,i in 1:d,f in tile:min(nf,tile+7)
                    z = complex(Y[i,j,k,f],Y[i,j+1,k,f])
                    tmp[f,i,c] = z
                    if 1<f<nf
                        tmp[nfft-f+2,i,c] = conj(z)
                    end
                end
            end
            backward*tmp
            # По M входов с каждой стороны защищают от циклического переноса.
            last = min(nfft-M,ne-shift)
            for c in 1:2,tile in max(M+1,1-shift):8:last,i in 1:d,t in tile:min(last,tile+7)
                out[packed[i],c,shift+t,k] = real(tmp[t,i,c])*scale[t,3-c]
            end
        end
    end
    return nothing
end

function _guarded_la_fft!(out,green,g,factors,offset)
    (;X,Y,even,odd,nk,nf,m,d,workers) = g.cache
    _guarded_la_forward!(g.cache,green,factors,offset)
    sym,skew = 1:m,m+1:d
    N._production_worker_ranges!(nf,min(workers,nf);nested=true) do _,lo,hi
        @views for f in lo:hi,k in 1:nk,l in 1:nk
            pair = _la_pair(l,k)
            beta = l==1 ? 0. : 1.
            mul!(Y[sym,:,k,f],even[:,:,f,pair],X[sym,:,l,f],g.la.weights_k[l],beta)
            mul!(Y[skew,:,k,f],odd[:,:,f,pair],X[skew,:,l,f],g.la.weights_k[l],beta)
        end
    end
    return _guarded_la_backward!(out,g.cache,offset)
end

# Нормы каждой из двух матриц сравниваются отдельно, включая малые хвосты.
# Контроль gL−fU не используется для восстановления L или U.
function _guarded_la_inspect!(g,out,factors,threshold)
    (;weights,measure,other,flags) = g
    (;d,ne,nk,workers) = g.cache
    results = Vector{Tuple{Float64,Float64,Float64,Float64,Int}}(undef,workers)
    # Даже квадрат ошибки на уровне порога должен быть нормализован.
    floor2 = d*floatmin(Float64)/threshold^2
    N._production_worker_ranges!(ne*nk,workers;nested=true) do slot,lo,hi
        worst = kms = numerator = denominator = 0.
        unresolved = 0
        @inbounds for j in lo:hi
            e,k = mod1(j,ne),cld(j,ne)
            f,u = factors[e]
            ll = uu = dl = du = kt = base = 0.
            @simd for i in 1:d
                a,b = out[i,1,e,k],out[i,2,e,k]
                x,y = other[i,1,e,k],other[i,2,e,k]
                w = weights[i]
                ll += w*x*x
                uu += w*y*y
                dl += w*abs2(a-x)
                du += w*abs2(b-y)
                kt += w*abs2(u*a-f*b)
                base += w*abs2(f*(a+b))
            end
            numerator += measure[e,k]*kt
            denominator += measure[e,k]*base
            if min(ll,uu,f*f*uu)≤floor2 || !isfinite(ll+uu+dl+du+kt+base)
                unresolved += 1
                flags[e,k] = true
            else
                relative = max(dl/ll,du/uu)
                kms2 = kt/(f*f*uu)
                if !isfinite(relative+kms2)
                    unresolved += 1
                    flags[e,k] = true
                    continue
                end
                flags[e,k] = max(relative,kms2)>threshold^2
                worst = max(worst,relative)
                kms = max(kms,kms2)
            end
        end
        results[slot] = (worst,kms,numerator,denominator,unresolved)
    end
    num,den = sum(x->x[3],results),sum(x->x[4],results)
    unresolved = sum(last,results)
    weighted = isfinite(num+den) && den>floor2 ? sqrt(num)/sqrt(den) : nothing
    isnothing(weighted) && (unresolved = max(1,unresolved))
    return (;relative=sqrt(maximum(first,results)),kms=sqrt(maximum(x->x[2],results)),
        weighted,unresolved)
end

# Соседние тревоги объединяем: повторная сборка проекции для коротких
# фрагментов дороже прямой суммы на промежуточных энергиях.
function _guarded_la_repair!(out,green,g,factors)
    (;ne,nk,M,workers) = g.cache
    (;B,pair,work) = g.repair
    counts = zeros(Int,workers)
    N._production_worker_ranges!(nk,workers;nested=true) do slot,lo,hi
        for k in lo:hi
            left = right = 0
            for e in 1:ne+1
                e≤ne && !g.flags[e,k] && continue
                if left>0 && (e>ne || e-right>M+64)
                    _la_real_segment!(view(out,:,:,:,k),green,g.la,B,pair,work[slot],
                        k,left,right,factors)
                    counts[slot] += right-left+1
                    left = 0
                end
                left==0 && (left = e)
                right = e
            end
        end
    end
    return sum(counts)
end

function _guarded_la_direct!(dest,green,g,factors)
    _scatter_la_packed!(dest,green,g.la,g.cache.workers,factors)
    all(isfinite,dest) || error("nonfinite direct LA result")
    g.stats.direct += 1
    return nothing
end

function _guarded_la_check!(g,out,green,factors,mode)
    _guarded_la_direct!(g.other,green,g,factors)
    test = _guarded_la_inspect!(g,out,factors,_LA_GUARD_LIMIT)
    # На каждом полном контроле дальше идёт прямой ответ независимо от ошибки.
    copyto!(out,g.other)
    st = g.stats
    st.audits += 1
    st.last = merge(st.last,(;mode),test)
    st.max_relative = max(st.max_relative,test.relative)
    st.max_kms = max(st.max_kms,test.kms)
    if !isnothing(test.weighted)
        st.max_weighted = max(st.max_weighted,test.weighted)
    end
    if test.unresolved>0 || test.relative>_LA_GUARD_LIMIT ||
            test.kms>_LA_GUARD_KMS || test.weighted>_LA_GUARD_KMS
        st.shutdown = st.direct_only = true
    end
    return nothing
end

function (g::_GuardedLAPlan)(out,green,model,workers,factors)
    model===g.la && workers≥g.cache.workers && !isnothing(factors) ||
        throw(ArgumentError("guarded LA needs its own thermal model and workers"))
    size(out)==size(green)==size(g.other) && length(factors)==g.cache.ne ||
        throw(DimensionMismatch("invalid guarded LA arrays"))
    !Base.mightalias(out,green) || throw(ArgumentError("aliased LA arrays"))
    all(isfinite,view(green,:,1,:,:)) && all(t->all(isfinite,t),factors) ||
        throw(ArgumentError("nonfinite thermal LA input"))
    st = g.stats
    st.calls += 1
    if st.direct_only
        _guarded_la_direct!(out,green,g,factors)
        st.last = _guarded_la_row(:direct)
        return nothing
    end
    _guarded_la_fft!(out,green,g,factors,0)
    _guarded_la_fft!(g.other,green,g,factors,g.cache.width÷2)
    raw = _guarded_la_inspect!(g,out,factors,_LA_GUARD_TRIGGER)
    if raw.unresolved>0 && !(all(isfinite,out) && all(isfinite,g.other))
        error("nonfinite guarded LA candidate")
    end
    suspect = count(g.flags)
    fixed = suspect==0 ? 0 : _guarded_la_repair!(out,green,g,factors)
    st.suspect += suspect
    st.repaired += fixed
    st.last = merge(_guarded_la_row(:fft,suspect,fixed),raw)
    if st.calls==1 || st.calls%g.audit_period==0 || raw.unresolved>0
        _guarded_la_check!(g,out,green,factors,:audit)
    elseif fixed>0 && !all(isfinite,out)
        error("nonfinite repaired LA result")
    end
    return nothing
end

# На первом кандидате на сходимость прямой путь фиксируется до конца.
# true требует пересчитать все невязки с заменённым ответом LA.
function _guarded_la_commit!(g::_GuardedLAPlan,out,green,μ,kT)
    st = g.stats
    st.direct_only = true
    st.last.mode===:fft || return false
    factors = [_thermal_pair(E,μ,kT) for E in g.la.energy]
    _guarded_la_check!(g,out,green,factors,:freeze)
    return true
end
