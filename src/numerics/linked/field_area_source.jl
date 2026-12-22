# Полуинтервалы произвольного комплексного аргумента, независимо от GL
# и БПФ на узлах. M_d(z)=∫₀¹ u^d/(z-u) du.
function _smooth_half(z)
    a = log(z)-log(z-1)
    b = z*a-1
    c = z*b-.5
    d = z*c-1/3
    e = z*d-.25
    f = z*e-.2
    return (a-10*d+15*e-6*f,b-6*d+8*e-3*f,.5*(c-3*d+3*e-f))
end
function _smooth_table(order)
    out = zeros(3,order)
    for d=0:order-1
        g(q) = 6/((q+1.)*(q+2.)*(q+3.)*(q+4.))
        out[1,d+1] = iseven(d) ? (g(d)+3g(d+1)+6g(d+2))/π : 0.
        out[2,d+1] = isodd(d) ? (g(d+1)+3g(d+2))/π : 0.
        out[3,d+1] = iseven(d) ? .5g(d+2)/π : 0.
    end
    return out
end
function _smooth_kernel(z,table)
    if abs2(z)<4
        a,b = _smooth_half(z),_smooth_half(-z)
        return ((a[1]-b[1])/(2π),(a[2]+b[2])/(2π),(a[3]-b[3])/(2π))
    end
    limit = abs2(z)>1.e6 ? 6 : abs2(z)>4096 ? 10 : abs2(z)>64 ? 18 : size(table,2)
    a=b=c=zero(z)
    r = inv(z)
    @inbounds for j in limit:-1:1
        a = (a+table[1,j])*r
        b = (b+table[2,j])*r
        c = (c+table[3,j])*r
    end
    return a,b,c
end
function _area_rule(order)
    q=gauss_rule(order)
    x=[s*(t+1)/4 for s in (-1,1) for t in q.nodes]
    g=repeat(q.weights/4,2)
    ix=sortperm(x)
    minimum(g)>0 && abs(sum(g)-1)<1.e-13 || error("неположительная площадь")
    return [(;phase=x[i],weight=g[i]) for i in ix]
end

function _area_kernels(ne,y,δ)
    abs(δ)<.5 || throw(ArgumentError("неверная доля ячейки"))
    if iszero(δ)
        K=_smooth_kernels(ne,y)
        K[1,1,1]-=.5im
    else
        table=_smooth_table(60)
        K=zeros(ComplexF64,2ne,3,2)
        for j in 1-ne:ne-1,t in 1:2
            e=mod1(j+1,2ne)
            K[e,1,t],K[e,2,t],K[e,3,t]=_smooth_kernel(complex(j+δ,t==1 ? 0. : y),table)
        end
    end
    N.FFTW.fft!(K,1)
    K ./= 2ne
    return K
end

# Вдали от занятой полосы скачок может исчезнуть точно. Вычитание
# двух больших дисперсионных частей после БПФ не разрешает такой скачок.
# Независимо вычисляем его из шести положительных матриц Безье.
@views function _area_width!(G,W,D,F,δ)
    if iszero(δ)
        copyto!(G,W)
        return
    end
    n=size(W,3)
    v=abs(δ)
    s=sign(δ)
    b=ntuple(i->binomial(5,i-1)*v^(i-1)*(1-v)^(6-i),6)
    for j in 1:n
        g=G[:,:,j]
        a,d,f=W[:,:,j],D[:,:,j],F[:,:,j]
        @. g=b[1]*a+b[2]*(a+s*d/5)+b[3]*(a+s*2d/5+f/20)
        l=j+Int(s)
        if 1<=l<=n
            a,d,f=W[:,:,l],D[:,:,l],F[:,:,l]
            @. g+=b[6]*a+b[5]*(a-s*d/5)+b[4]*(a-s*2d/5+f/20)
        end
    end
end

function _area_sigma(raw,y,δ,workers;limiter=:dyadic)
    (;n,p)=raw
    rank,_,ne,nk=size(n)
    K=_area_kernels(ne,y,δ)
    slots=_matsubara_resolvent_workers(workers,nk)
    flags=N.FFTW.ESTIMATE | N.FFTW.UNALIGNED
    z=zeros(ComplexF64,2ne)
    forward=N.FFTW.plan_fft!(z;flags,num_threads=1)
    backward=N.FFTW.plan_bfft!(z;flags,num_threads=1)
    S,H,G=similar(n),similar(n),similar(n)
    N._production_worker_ranges!(nk,slots;nested=true) do _,lo,hi
        W,D,F=ntuple(_->zeros(ComplexF64,rank,rank,ne),3)
        v,a,b=ntuple(_->similar(z),3)
        for k in lo:hi
            @views W .= n[:,:,:,k].+p[:,:,:,k]
            _smooth_width!(D,F,W,zeros(ne);limiter)
            _area_width!(view(G,:,:,:,k),W,D,F,δ)
            for j=1:rank, i=1:rank
                fill!(a,0.)
                fill!(b,0.)
                for (u,Y) in enumerate((W,D,F))
                    @inbounds for e=1:ne
                        v[e]=Y[i,j,e]
                        v[ne+e]=0.
                    end
                    forward*v
                    @inbounds for e in eachindex(v)
                        a[e]+=K[e,u,1]*v[e]
                        b[e]+=K[e,u,2]*v[e]
                    end
                end
                backward*a
                backward*b
                @inbounds for e=1:ne
                    S[i,j,e,k]=a[e]
                    H[i,j,e,k]=b[e]
                end
            end
        end
    end
    err=0.

    for k=1:nk,j=1:ne
        a=view(S,:,:,j,k)
        w=view(G,:,:,j,k)
        x=im.*(a.-a')
        err=max(err,norm(x-w)/max(norm(w),1.))
        a .= .5 .* (a+a')
    end
    err<1.e-10 || error("не согласованы скачок и положительное продолжение: $err")
    return S,H,G
end

"""
    linked_bdd_causal_nodes(order; area_rule=:gauss)

Позиции общей квадратуры для планирования нулевой подстановки БДД.
Порядок Гаусса на каждой половине ячейки равен 2, 4, 6 или 8.
В режиме `:midpoint` на каждой половине столько же равных участков,
допустимы также 12, 16 и 24. На каждом участке берётся его середина.
Сдвиги `phase` от центра даны в долях шага, веса `weight` в сумме
равны единице. Умножение на длину ячейки учитывается в кинетике.
"""
function linked_bdd_causal_nodes(order;area_rule=:gauss)
    (area_rule===:gauss || area_rule===:midpoint) &&
        order isa Int && (order in (2,4,6,8) || (area_rule===:midpoint && order in (12,16,24))) ||
        throw(ArgumentError("неизвестный порядок энергетической квадратуры"))
    if area_rule===:midpoint
        q=2order
        return [(;phase=(i-.5)/q-.5,weight=1/q) for i in 1:q]
    end
    return _area_rule(order)
end
