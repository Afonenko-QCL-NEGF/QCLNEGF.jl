# Неравномерные отсчёты на общей периодической лестнице. На каждом
# исходном шаге h повторена одна и та же положительная квадратура.
# Реальные ширины хранятся по всем узлам, без свёртки внутри ячейки.
function _area_lattice(nodes,stencil=5)
    stencil isa Int && stencil in (5,7) || throw(ArgumentError("число соседей сплайна"))
    phase=[v.phase for v in nodes]
    q=length(nodes)
    issorted(phase) && allunique(phase) && minimum(phase)>-.5 && maximum(phase)<.5 ||
        throw(ArgumentError("неверные сдвиги квадратуры"))
    all(v->v.weight>0,nodes) && abs(sum(v->v.weight,nodes)-1)<1e-12 ||
        throw(ArgumentError("веса энергетической меры"))
    knot(i)=phase[mod1(i,q)]+fld(i-1,q)
    dt=[knot(i+1)-knot(i) for i in 1:q]
    m=stencil÷2
    diff=zeros(stencil,2,q)
    rhs=zeros(stencil,2)
    rhs[2,1]=1.
    rhs[3,2]=2.
    for i in 1:q
        x=[knot(i+t)-knot(i) for t=-m:m]
        V=[u^p for p=0:2m,u in x]
        diff[:,:,i] .= V\rhs
    end
    return (;q,phase,dt,diff)
end

# Непрерывная вторая производная при неравных расстояниях справа и слева.
function _area_controls!(Z,A,B,C,L,R,λ)
    for h in (-L,R)
        @. Z=A+(h*λ/5)*B
        issuccess(cholesky!(Hermitian(Z);check=false)) || return false
        @. Z=A+(2h*λ/5)*B+(h*h*λ/20)*C
        issuccess(cholesky!(Hermitian(Z);check=false)) || return false
    end
    return true
end
@views function _area_derivatives(W,g;limiter=:dyadic)
    (;q,dt,diff)=g
    m=size(diff,1)÷2
    n=size(W,3)
    n%q==0 || throw(DimensionMismatch("узлы энергетической лестницы"))
    factors=ones(n)
    D,F=similar(W),similar(W)
    Z=zeros(ComplexF64,size(W,1),size(W,2))
    for j in 1:n
        b,c=D[:,:,j],F[:,:,j]
        fill!(b,0.)
        fill!(c,0.)
        i=mod1(j,q)
        for t in -m:m
            1<=j+t<=n || continue
            B=W[:,:,j+t]
            α,β=diff[t+m+1,1,i],diff[t+m+1,2,i]
            b .+= α .* B
            c .+= β .* B
        end
        l=_bdd_hermite_factor(limiter) do t
            _area_controls!(Z,W[:,:,j],b,c,dt[mod1(i-1,q)],dt[i],t)
        end
        factors[j]=l
        b .*= l
        c .*= l
    end
    return (;D,F,factors)
end

# Коши по правой и левой половине узлового носителя Эрмита.
# В вершине нулевое главное значение b0 для симметричного носителя
# заменяется на log(L/R). Скачок матрицы в точке точно равен Γ.
function _area_basis_integral(z,L,R,nodes,weights)
    if iszero(z)
        return log(L/R)/(2π),-.4*(L+R)/(2π),.025*(L^2-R^2)/(2π)
    end
    a=b=c=zero(z)
    for i in eachindex(nodes)
        u=nodes[i]
        t=weights[i]*(1-u)^3/(2π)
        x=R*t/(z-R*u)
        y=L*t/(z+L*u)
        a+=(x+y)*(1+3u+6u^2)
        b+=(R*x-L*y)*u*(1+3u)
        c+=(R^2*x+L^2*y)*.5u^2
    end
    return a,b,c
end
function _area_lattice_kernel(g,n,height;order=32)
    (;q,phase,dt)=g
    K=zeros(ComplexF64,3q,3q,2n)
    v=gauss_rule(order)
    nodes=(v.nodes .+ 1)/2
    weights=v.weights/2
    for s in 1:q,t in 1:q
        L,R=dt[mod1(s-1,q)],dt[s]
        for j in 1-n:n-1
            u=j+(phase[t]-phase[s])
            e=mod1(j+1,2n)
            a=_area_basis_integral(u,L,R,nodes,weights)
            b=_area_basis_integral(complex(u,height),L,R,nodes,weights)
            for d=0:2
                K[t,d*q+s,e]=a[d+1]
                K[t+q,d*q+s,e]=real(b[d+1])
                K[t+2q,d*q+s,e]=imag(b[d+1])
            end
        end
    end
    N.FFTW.fft!(K,3)
    K ./= 2n
    return K
end
function _area_lattice_fft(g,n;block=16)
    q=g.q
    flags=N.FFTW.ESTIMATE | N.FFTW.UNALIGNED
    z=zeros(ComplexF64,3q,block,2n)
    forward=N.FFTW.plan_fft!(z,3;flags,num_threads=1)
    backward=N.FFTW.plan_bfft!(z,3;flags,num_threads=1)
    return (;forward,backward,block)
end

function _area_lattice_lines(W,g,K,fft,workers;limiter=:dyadic)
    (;D,F,factors)=_area_derivatives(W,g;limiter)
    R,H=_area_transform(W,D,F,g,K,fft,workers)
    return (;R,H,factors)
end

function _area_transform(W,D,F,g,K,fft,workers)
    (;forward,backward,block)=fft
    q=g.q
    r=size(W,1)
    n=div(size(W,3),q)
    size(K)==(3q,3q,2n) || throw(DimensionMismatch("ядро дисперсии"))
    R,H=similar(W),similar(W)
    entries=[(i,j) for j in 1:r for i in 1:j]
    groups=cld(length(entries),block)
    N._production_worker_ranges!(groups,min(groups,workers);nested=true) do _,lo,hi
        X=zeros(ComplexF64,3q,block,2n)
        Y=similar(X)
        for start in lo:hi
            first=(start-1)*block
            cols=min(block,length(entries)-first)
            for b in 1:cols
                i,j=entries[first+b]
                @inbounds for e in 1:n,l in 1:q
                    u=(e-1)*q+l
                    X[l,b,e]=W[i,j,u]
                    X[q+l,b,e]=D[i,j,u]
                    X[2q+l,b,e]=F[i,j,u]
                end
            end
            fill!(view(X,:,:,n+1:2n),0.)
            forward*X
            @views for e in 1:2n
                mul!(Y[:,:,e],K[:,:,e],X[:,:,e])
            end
            backward*Y
            for b in 1:cols
                i,j=entries[first+b]
                @inbounds for e in 1:n,l in 1:q
                    u=q*(e-1)+l
                    a,x,y=Y[l,b,e],Y[l+q,b,e],Y[l+2q,b,e]
                    if i==j
                        R[i,j,u]=real(a)
                        H[i,j,u]=complex(real(x),real(y))
                    else
                        R[i,j,u]=a
                        R[j,i,u]=conj(a)
                        H[i,j,u]=x+im*y
                        H[j,i,u]=conj(x)+im*conj(y)
                    end
                end
            end
        end
    end
    return R,H
end
