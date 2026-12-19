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
function _field_dispersion(plan,X,D,workers;zero_upper=false)
    (;n,K,count) = plan
    r,_,_,nk = size(D)
    admitted = zero_upper ? isnothing(X) : !isnothing(X) && size(X)==size(D)
    r>0 && nk>0 && size(D)==(r,r,n,nk) && admitted ||
        throw(DimensionMismatch("матрицы двух контуров"))
    # Проверки выполняются до вызова FFTW. У каждого диапазона отдельный
    # элемент Vector{Bool}, соседние флаги не делят один битовый блок.
    parts = _matsubara_resolvent_workers(workers,n*nk)
    valid = fill(true,parts)
    N._production_worker_ranges!(n*nk,parts;nested=true) do slot,lo,hi
        ok = true
        for row in lo:hi
            k,e = cld(row,n),mod1(row,n)
            for j in 1:r, i in 1:r
                ok &= isfinite(D[i,j,e,k])
                isnothing(X) || (ok &= isfinite(X[i,j,e,k]))
            end
        end
        valid[slot] = ok
    end
    all(valid) || throw(ArgumentError("нечисловая матрица контура"))
    out = (similar(D,ComplexF64),similar(D,ComplexF64))
    block = min(32,r*r)
    tile = cld(r*r,block)
    prototype = zeros(ComplexF64,count,block)
    flags = N.FFTW.ESTIMATE | N.FFTW.UNALIGNED
    forward = N.FFTW.plan_fft!(prototype,1;flags,num_threads=1)
    backward = N.FFTW.plan_bfft!(prototype,1;flags,num_threads=1)
    outer = isnothing(X) ? _field_zero_banks(prototype,forward,K,n) : nothing
    jobs = tile*nk
    slots = _matsubara_resolvent_workers(workers,jobs)
    N._production_worker_ranges!(jobs,slots;nested=true) do _,lo,hi
        x,y = isnothing(X) ? (nothing,nothing) : (zero(prototype),zero(prototype))
        d,b = zero(prototype),zero(prototype)
        for job in lo:hi
            first_pair = mod(job-1,tile)*block
            cols = min(block,r*r-first_pair)
            k = cld(job,tile)
            @inbounds for start in 1:32:n
                stop = min(start+31,n)
                for l in 1:cols
                    i,j = mod1(first_pair+l,r),cld(first_pair+l,r)
                    for e in start:stop
                        if !isnothing(X)
                            x[e,l] = X[i,j,e,k]
                            y[e,l] = conj(X[j,i,e,k])
                        end
                        d[e,l] = D[i,j,e,k]
                    end
                end
            end
            for A in (isnothing(X) ? (d,) : (x,y,d))
                fill!(view(A,n+1:count,:),0.)
                forward*A
            end
            for p in 1:2
                @inbounds for l in 1:cols, q in 1:count
                    term = isnothing(X) ? outer[p][q,l] : K[q,1,p]*x[q,l]+K[q,2,p]*y[q,l]
                    b[q,l] = term+K[q,3,p]*d[q,l]
                end
                backward*b
                @inbounds for start in 1:32:n
                    stop = min(start+31,n)
                    for l in 1:cols
                        i,j = mod1(first_pair+l,r),cld(first_pair+l,r)
                        for e in start:stop
                            out[p][i,j,e,k] = b[e,l]
                        end
                    end
                end
            end
        end
    end
    errors = zeros(parts)
    A = first(out)
    N._production_worker_ranges!(n*nk,parts;nested=true) do slot,lo,hi
        err = 0.
        for row in lo:hi
            k,e = cld(row,n),mod1(row,n)
            @inbounds for j in 1:r, i in 1:r
                delta = im*(A[i,j,e,k]-conj(A[j,i,e,k]))-D[i,j,e,k]
                err = max(err,abs(delta)/max(1.,abs(D[i,j,e,k])))
            end
        end
        errors[slot] = err
    end
    jump_error = maximum(errors)
    isfinite(jump_error) && jump_error<=1e-10 ||
        throw(ArgumentError("скачок интеграла Коши расходится с D"))
    return (;real_axis=out[1],upper=out[2],jump_error)
end

# У граничной поправки X тождественно нулевой. Обе преобразованные
# нулевые линии общие для всех блоков. Оставляем исходные знаки нуля,
# тот же план FFTW и исходный порядок трёх слагаемых.
function _field_zero_banks(prototype,forward,K,n)
    x,y = zero(prototype),zero(prototype)
    fill!(view(y,1:n,:),conj(zero(ComplexF64)))
    forward*x
    forward*y
    for l in axes(x,2), q in axes(x,1)
        a,b = x[q,l],y[q,l]
        x[q,l] = K[q,1,1]*a+K[q,2,1]*b
        y[q,l] = K[q,1,2]*a+K[q,2,2]*b
    end
    return (x,y)
end
