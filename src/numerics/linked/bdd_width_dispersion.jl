# При равновесии и вещественной раме храним симметричную Γ по
# верхнему треугольнику. Первая ось — вся равномерная сетка энергий.
function _width_compress!(W,k,phase,q,A;scale=1.,add=false)
    n,b,nk=size(W)
    r=size(A,1)
    n%q==0 && size(A)==(r,r,n÷q) && 1<=k<=nk &&
        1<=phase<=q && b==r*(r+1)÷2 || throw(DimensionMismatch("узлы Γ"))
    error=0.
    @inbounds for e=1:n÷q
        idx=phase+(e-1)*q
        a=0
        norm2=err2=0.
        for j in 1:r,i in 1:j
            a+=1
            u,v=A[i,j,e],A[j,i,e]
            w=.5*(real(u)+real(v))
            W[idx,a,k]=add ? W[idx,a,k]+scale*w : scale*w
            norm2+=abs2(u)+abs2(v)
            err2+=abs2(u-w)+abs2(v-w)
        end
        error=max(error,err2/max(norm2,1.))
    end
    error<=1.e-20 || throw(ArgumentError("невещественная или несимметричная ширина"))
    return sqrt(error)
end

function _width_restore!(A,W,k,phase,q)
    n,b,nk=size(W)
    r=size(A,1)
    n%q==0 && size(A)==(r,r,n÷q) && 1<=k<=nk &&
        1<=phase<=q && b==r*(r+1)÷2 || throw(DimensionMismatch("узлы Γ"))
    @inbounds for e in 1:n÷q
        idx=phase+(e-1)*q
        a=0
        for j in 1:r,i in 1:j
            a+=1
            A[i,j,e]=A[j,i,e]=W[idx,a,k]
        end
    end
    return A
end

function _width_dispersion_plan(n,stencil)
    g=_area_lattice([(;phase=0.,weight=1.)],stencil)
    rules=gauss_rule(32)
    nodes=(rules.nodes .+ 1)/2
    weights=rules.weights/2
    X=zeros(Float64,2n,3)
    for lag in 1-n:n-1
        e=mod1(lag+1,2n)
        X[e,1],X[e,2],X[e,3]=_area_basis_integral(Float64(lag),1.,1.,nodes,weights)
    end
    K=N.FFTW.rfft(X,1)/(2n)
    flags=N.FFTW.ESTIMATE | N.FFTW.UNALIGNED
    forward=N.FFTW.plan_rfft(zeros(2n);flags,num_threads=1)
    backward=N.FFTW.plan_brfft(zeros(ComplexF64,n+1),2n;flags,num_threads=1)
    return (;K,n,diff=g.diff[:,:,1],forward,backward)
end

@views function _width_derivatives!(D,F,W,diff)
    n,b=size(W)
    m=size(diff,1)÷2
    fill!(D,0.)
    fill!(F,0.)
    for a in 1:b,t in -m:m
        d,f=diff[t+m+1,1],diff[t+m+1,2]
        @inbounds @simd for i in max(1,1-t):min(n,n-t)
            D[i,a]+=d*W[i+t,a]
            F[i,a]+=f*W[i+t,a]
        end
    end
    return nothing
end

# На каждом фиксированном узле множество допустимых λ выпукло.
# Оцениваем границу снизу, сохраняя проверку всех четырёх матриц.
function _width_margin(Z,B,D,F,e,λ)
    for (p,s) in ((-.2,0.),(-.4,.05),(.2,0.),(.4,.05))
        a=0
        for j in axes(Z,2),i in 1:j
            a+=1
            Z[i,j]=B[e,a]+p*λ*D[e,a]+s*λ*F[e,a]
        end
        issuccess(cholesky!(Symmetric(Z);check=false)) || return false
    end
    return true
end

function _width_limit!(Z,W,D,F,kind)
    limited=0
    for e in axes(W,1)
        λ=_bdd_hermite_factor(t->_width_margin(Z,W,D,F,e,t),kind)
        if λ<1
            limited+=1
            @inbounds for j in axes(W,2)
                D[e,j]*=λ
                F[e,j]*=λ
            end
        end
    end
    return limited
end

function _width_dispersion!(R,W,plan,r,workers;contour=nothing)
    (;K,n,diff,forward,backward)=plan
    nk=size(W,3)
    size(W)==size(R)==(n,r*(r+1)÷2,nk) || throw(DimensionMismatch("полоса Γ"))
    limited=zeros(Int,nk)
    N._production_worker_ranges!(nk,min(nk,workers);nested=true) do _,lo,hi
        D,F=ntuple(_->Matrix{Float64}(undef,n,size(W,2)),2)
        X=zeros(2n)
        Y=zeros(ComplexF64,n+1)
        Z=similar(Y)
        acc=isnothing(contour) ? () : (similar(Y),similar(Y))
        coeff=zeros(r,r)
        for k in lo:hi
            block=view(W,:,:,k)
            _width_derivatives!(D,F,block,diff)
            limited[k]=_width_limit!(coeff,block,D,F,plan.kind)
            isnothing(contour) || _bdd_contour_triangle!(contour.sides,block,D,F,k)
            a=0
            for col in 1:r,row in 1:col
                a+=1
                fill!(Z,0.)
                for C in acc
                    fill!(C,0.)
                end
                fill!(view(X,n+1:2n),0.)
                for (j,T) in enumerate((block,D,F))
                    @views X[1:n].=T[:,a]
                    mul!(Y,forward,X)
                    @views Z.+=Y.*K[:,j]
                    for (l,C) in enumerate(acc)
                        @views C.+=Y.*contour.fft[:,j,l]
                    end
                end
                mul!(X,backward,Z)
                @views R[:,a,k].=X[1:n]
                isnothing(contour) || _width_contour_column!(contour.upper,k,row,col,
                    X,backward,acc,contour.q)
            end
        end
    end
    all(isfinite,R) || error("нечисловая дисперсия")
    return limited
end
