# Три базиса Эрмита на [-1,1]. Производные — по номеру узла.
# Центр — PV, полувычет -iΓ/2 хранится отдельно в n,p.
function _smooth_kernels(n,y;order=24)
    q = gauss_rule(order)
    g = (q.nodes .+ 1)./2
    v = q.weights ./ 2
    # Циклическая свёртка длины 2n с нулевым дополнением хранит
    # полную разность индексов. Реальная часть ядра содержит PV.
    K = zeros(ComplexF64,2n,3,2)
    for j in 1-n:n-1
        e = mod1(j+1,2n)
        for t in 1:2
            if j==0 && t==1
                K[e,2,1] = -.8/(2π)
                continue
            end
            z = complex(j,t==1 ? 0.0 : y)
            for i in eachindex(g),s in (-1,1)
                u = g[i]
                w = v[i]*(1-u)^3/(2π*(z-s*u))
                K[e,1,t] += w*(1+3u+6u^2)
                K[e,2,t] += w*s*u*(1+3u)
                K[e,3,t] += w*.5u^2
            end
        end
    end
    return K
end

function _smooth_guards!(W,D,F,Z,λ)
    for s in (-1,1)
        @. Z = W + (s*λ/5)*D
        issuccess(cholesky!(Hermitian(Z);check=false)) || return false
        @. Z = W + (s*2λ/5)*D + (λ/20)*F
        issuccess(cholesky!(Hermitian(Z);check=false)) || return false
    end
    return true
end

# Четыре матрицы аффинны по одному λ. У положительной ширины
# допустимое множество — интервал от нуля. Ищем правую границу
# снизу и проверяем фактически применённый множитель с запасом.
function _bdd_hermite_factor(admissible,limiter)
    limiter in (:dyadic,:continuous) || throw(ArgumentError("неизвестный ограничитель Γ"))
    admissible(1.) && return 1.
    if limiter===:dyadic
        λ=.5
        while λ>=1/64
            admissible(λ) && return λ
            λ*=.5
        end
        return 0.
    end
    low,high=0.,1.
    for _ in 1:45
        mid=(low+high)/2
        if admissible(mid)
            low=mid
        else
            high=mid
        end
    end
    λ=low*(1-1.e-10)
    # Как и у прежнего правила, у вырожденной ширины обе
    # производные могут потребовать полного зануления.
    λ>0 && !admissible(λ) && error("нет положительного запаса матриц Безье")
    return λ
end

# На каждом отрезке шесть контрольных матриц Безье положительны.
# Множитель для двух соседних интервалов один, поэтому сохраняется C².
@views function _smooth_width!(D,F,W,λ;limiter=:dyadic)
    r,_,n = size(W)
    Z = zeros(ComplexF64,r,r)
    edge = zero(Z)
    for j in 1:n
        b = W[:,:,j]
        a = j>1 ? W[:,:,j-1] : edge
        c = j<n ? W[:,:,j+1] : edge
        g = j>2 ? W[:,:,j-2] : edge
        h = j<n-1 ? W[:,:,j+2] : edge
        d,q = D[:,:,j],F[:,:,j]
        @. d = (g-h+8*(c-a))/12
        @. q = (16*(a+c)-30*b-g-h)/12
        l = _bdd_hermite_factor(t->_smooth_guards!(b,d,q,Z,t),limiter)
        λ[j] = l
        d .*= l
        q .*= l
    end
end

function _smooth_causal(n,p,y,workers;order=24,limiter=:dyadic)
    _field_injection_axes(n,p,y,workers)
    rank,_,ne,nk = size(n)
    K = _smooth_kernels(ne,y;order)
    N.FFTW.fft!(K,1)
    K ./= 2ne
    slots = _matsubara_resolvent_workers(workers,nk)
    flags = N.FFTW.ESTIMATE | N.FFTW.UNALIGNED
    z = zeros(ComplexF64,2ne)
    forward = N.FFTW.plan_fft!(z;flags,num_threads=1)
    backward = N.FFTW.plan_bfft!(z;flags,num_threads=1)
    r,h = similar(n),similar(n)
    weight = ones(ne,nk)
    N._production_worker_ranges!(nk,slots;nested=true) do _,lo,hi
        W,D,F = ntuple(_->zeros(ComplexF64,rank,rank,ne),3)
        v,a,b = ntuple(_->similar(z),3)
        for k in lo:hi
            @views W .= n[:,:,:,k].+p[:,:,:,k]
            _smooth_width!(D,F,W,view(weight,:,k);limiter)
            for j in 1:rank, i in 1:rank
                fill!(a,0.)
                fill!(b,0.)
                for (u,Y) in enumerate((W,D,F))
                    @inbounds for e in 1:ne
                        v[e] = Y[i,j,e]
                        v[ne+e] = 0.
                    end
                    forward*v
                    @inbounds for e in eachindex(v)
                        a[e] += K[e,u,1]*v[e]
                        b[e] += K[e,u,2]*v[e]
                    end
                end
                backward*a
                backward*b
                @inbounds for e in 1:ne
                    r[i,j,e,k] = a[e]
                    h[i,j,e,k] = b[e]
                end
            end
        end
    end
    # Удаляем лишь асимметрию округления БПФ, не меняя n,p.
    for A in eachslice(r;dims=(3,4))
        norm(A-A')<=1.e-11*max(1.,norm(A)) || error("асимметрия PV")
        A .= (A + A') .* .5
    end
    return (;r,n,p,h,weight)
end
