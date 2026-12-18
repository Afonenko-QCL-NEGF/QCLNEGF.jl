# Односторонняя полоса интеграла Коши в единицах шага по энергии.
# Предел при нулевом аргументе берётся до деления.
function _field_band(a,b,q)
    z = complex(a,b)
    iszero(z) && return complex(q/(2π))
    if q==Float64(π) && isinteger(b)
        return (1-cospi(b)*exp(-π*a))/(2π*z)
    end
    return -expm1(-q*z)/(2π*z)
end

# phase — положение вещественной сетки относительно верхней в шагах.
# Свёртка линейная. У тепловой части есть два комплексных берега, у
# неравновесного D берётся полный скачок на вещественной прямой.
function _field_dispersion_plan(n,y;phase=0.,cutoff=Float64(π))
    n isa Int && n>0 && isfinite(y) && y>0 && isfinite(phase) && 0<cutoff<=π ||
        throw(ArgumentError("неверная сетка для интеграла Коши"))
    count = nextpow(2,Base.checked_mul(n,2)-1)
    K = zeros(ComplexF64,count,3,2)
    for (b,(a,s)) in enumerate(((0.,Float64(phase)),(Float64(y),0.)))
        for j in 1-n:n-1
            t = mod(j,count)+1
            K[t,1,b] = -_field_band(y-a,j+s,cutoff)
            K[t,2,b] = -_field_band(y+a,-j-s,cutoff)
            K[t,3,b] = -im*_field_band(a,phase-s-j,Float64(π))
        end
    end
    N.FFTW.fft!(K,1)
    K ./= count
    return (;n,K,count)
end

# X=F_y(G_y−G⁰_y), D=Gⁿ−fA+(f−F)(A−A⁰). Перестановка индексов
# относится только к матричному сопряжению, а не к смене знака энергии.
function _field_dispersion(plan,X,D,workers)
    (;n,K,count) = plan
    r,_,_,nk = size(D)
    r>0 && nk>0 && size(X)==size(D)==(r,r,n,nk) ||
        throw(DimensionMismatch("матрицы двух контуров"))
    all(isfinite,X) && all(isfinite,D) || throw(ArgumentError("нечисловая матрица контура"))
    out = (similar(D,ComplexF64),similar(D,ComplexF64))
    # Разбиение по парам (строка, столбец) ограничивает память исполнителя.
    block = min(32,r*r)
    tile = cld(r*r,block)
    prototype = zeros(ComplexF64,count,block)
    flags = N.FFTW.ESTIMATE | N.FFTW.UNALIGNED
    forward = N.FFTW.plan_fft!(prototype,1;flags,num_threads=1)
    backward = N.FFTW.plan_bfft!(prototype,1;flags,num_threads=1)
    jobs = tile*nk
    slots = _matsubara_resolvent_workers(workers,jobs)
    N._production_worker_ranges!(jobs,slots;nested=true) do _,lo,hi
        x,y,d,b = ntuple(_->zero(prototype),4)
        for job in lo:hi
            first_pair = mod(job-1,tile)*block
            cols = min(block,r*r-first_pair)
            k = cld(job,tile)
            for l in 1:cols
                i,j = mod1(first_pair+l,r),cld(first_pair+l,r)
                for e in 1:n
                    x[e,l] = X[i,j,e,k]
                    y[e,l] = conj(X[j,i,e,k])
                    d[e,l] = D[i,j,e,k]
                end
            end
            for A in (x,y,d)
                fill!(view(A,n+1:count,:),0.)
                forward*A
            end
            for p in 1:2
                @inbounds for l in 1:cols, q in 1:count
                    b[q,l] = K[q,1,p]*x[q,l]+K[q,2,p]*y[q,l]+K[q,3,p]*d[q,l]
                end
                backward*b
                for l in 1:cols
                    i,j = mod1(first_pair+l,r),cld(first_pair+l,r)
                    for e in 1:n
                        out[p][i,j,e,k] = b[e,l]
                    end
                end
            end
        end
    end
    jump_error = 0.
    A = first(out)
    for k in 1:nk, e in 1:n, j in 1:r, i in 1:r
        delta = im*(A[i,j,e,k]-conj(A[j,i,e,k]))-D[i,j,e,k]
        jump_error = max(jump_error,abs(delta)/max(1.,abs(D[i,j,e,k])))
    end
    isfinite(jump_error) && jump_error<=1e-10 ||
        throw(ArgumentError("скачок интеграла Коши расходится с D"))
    return (;real_axis=out[1],upper=out[2],jump_error)
end
