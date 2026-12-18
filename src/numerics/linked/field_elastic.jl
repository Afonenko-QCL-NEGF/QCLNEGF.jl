# Все кольца при одной энергии. Межпериодные торцы и вклады со сдвигами
# заморожены только внутри предиктора. На следующем шаге они вычисляются вновь.
function _field_elastic_kernel(ctx)
    s = ctx.scatter
    first(s.shifts)==0 && all(>(0),s.shifts[2:end]) ||
        throw(ArgumentError("не найден единственный статический канал"))
    Q,P = Matrix{ComplexF64}(s.Q),Matrix{ComplexF64}(s.P)
    W = _field_vertex_weights(s,ctx.op)
    nk = ctx.p.nk
    weight = zeros(size(Q,1),size(Q,1),nk,nk)
    for k in 1:nk, l in 1:nk, (t,(i,j)) in enumerate(s.pairs)
        weight[i,j,l,k] = weight[j,i,l,k] = W[t,l,k,1]
    end
    return (;Q,P,weight,probe=W[length(s.pairs)+1:end,:,:,1])
end

# Временные произведения нужны только до возврата K(X). Буфер принадлежит
# одной задаче, не зависит от энергии и не хранит векторы Арнольди.
function _field_elastic_workspace(kernel,n)
    (;Q,P) = kernel
    nz,r = size(Q)
    np = size(P,1)
    g = similar(Q,nz,nz,n)
    v = similar(P,np,n)
    y = similar(Q,nz,nz)
    u = similar(P,np)
    return (;g,v,y,u,wide=similar(Q),back=similar(Q,r,nz),
        probes=similar(P),faces=similar(P,r,r))
end

# Здесь аргумент произвольный комплексный. Нельзя восстанавливать нижний
# треугольник из верхнего или симметризовать матрицы при подъёме в БДД.
@views function _field_elastic_action(kernel,H,ks,work=_field_elastic_workspace(kernel,length(ks)))
    (;Q,P,weight,probe) = kernel
    A = similar(H)
    (;g,v,y,u,wide,back,probes,faces) = work
    for a in eachindex(ks)
        mul!(wide,Q,H[:,:,a])
        mul!(g[:,:,a],wide,transpose(Q))
        mul!(probes,P,H[:,:,a])
        for j in axes(P,1)
            v[j,a] = dot(P[j,:],probes[j,:])
        end
    end
    for (a,k) in enumerate(ks)
        fill!(y,0)
        fill!(u,0)
        for (b,l) in enumerate(ks)
            @. y += weight[:,:,l,k]*g[:,:,b]
            @. u += probe[:,l,k]*v[:,b]
        end
        mul!(back,transpose(Q),y)
        mul!(A[:,:,a],back,Q)
        probes .= u.*P
        mul!(faces,transpose(P),probes)
        A[:,:,a] .+= faces
    end
    return A
end

# Короткий GMRES без перезапуска. Внешняя проверка использует прямую
# невязку именно исходной задачи, а не норму малой задачи Арнольди.
function _field_local_linear(M,b,tol,dim)
    beta = norm(b)
    beta<=tol && return zero(b),0
    V = Vector{typeof(b)}(undef,dim+1)
    H = zeros(ComplexF64,dim+1,dim)
    e = zeros(ComplexF64,dim+1)
    e[1] = beta
    V[1] = b./beta
    for j in 1:dim
        w = M(V[j])
        for pass in 1:2, i in 1:j
            a = dot(V[i],w)
            H[i,j] += a
            axpy!(-a,V[i],w)
        end
        t = norm(w)
        H[j+1,j] = t
        B = view(H,1:j+1,1:j)
        rhs = view(e,1:j+1)
        y = B\rhs
        if norm(B*y-rhs)<=tol || j==dim || t<1e-14
            x = zero(b)
            for i in 1:j
                axpy!(y[i],V[i],x)
            end
            return x,j
        end
        V[j+1] = w./t
    end
    throw(ArgumentError("нужен хотя бы один шаг GMRES"))
end

@views function _field_local_product(A,X;adjoint_right=false)
    out = similar(X)
    for k in axes(A,3)
        B = A[:,:,k]
        out[:,:,k] .= B*X[:,:,k]*(adjoint_right ? B' : B)
    end
    return out
end

@views function _field_local_green(G0,d)
    A,V = similar(G0),similar(G0)
    for k in axes(G0,3)
        V[:,:,k] .= inv(I-G0[:,:,k]*d[:,:,k])
        A[:,:,k] .= V[:,:,k]*G0[:,:,k]
    end
    return A,V
end

_field_local_herm(A) = 0.5 .* (A.+conj.(permutedims(A,(2,1,3))))
_field_local_width(A) = im .* (A.-conj.(permutedims(A,(2,1,3))))
_field_local_min(A) = minimum(M->eigmin(Hermitian(M)),eachslice(A;dims=3))

function _field_local_dyson(K,G0,S0,F,tol,budget,dim)
    S = copy(S0)
    steps = inner = 0
    for outer in 1:budget
        G,_ = _field_local_green(G0,S-S0)
        b = F+K(G-G0)-S
        gap = norm(b)
        gap<=tol && break
        limit = max(.1tol,min(.04,.5sqrt(gap))*gap)
        step,num = _field_local_linear(x->x-K(_field_local_product(G,x)),b,limit,dim)
        steps += 1
        inner += num
        accepted = false
        for cut in 0:6
            a = 2.0^(-cut)
            trial = S+a*step
            _field_local_min(_field_local_width(trial))>=-min(5e-14,tol) || continue
            Y,_ = _field_local_green(G0,trial-S0)
            if norm(F+K(Y-G0)-trial)<=(1-.05a)*gap
                S = trial
                accepted = true
                break
            end
        end
        accepted || (S .+= 0.5 .* b)
    end
    G,V = _field_local_green(G0,S-S0)
    return (;S,G,V,gap=norm(F+K(G-G0)-S),steps,inner)
end

# ΔGⁿ = V Gⁿ₀ V† − Gⁿ₀ + G ΔΣⁿ G†. Независимый расчёт дырок
# позволяет проверить Γ=Σⁿ+Σᵖ после решения, без принудительного равенства.
function _field_local_source(K,G,V,A0,X0,F0,tol,dim)
    rhs = F0-X0+K(_field_local_product(V,A0;adjoint_right=true)-A0)
    M(x) = x-K(_field_local_product(G,x;adjoint_right=true))
    y,count = _field_local_linear(M,rhs,.15tol,dim)
    y = _field_local_herm(y)
    return X0+y,norm(M(y)-rhs),count
end

function _field_local_solution(kernel,state,t,ks;tol=2e-12,budget=16,dim=22,
        work=_field_elastic_workspace(kernel,length(ks)))
    (;used,fresh,data) = state
    take(X) = X[:,:,t,ks]
    S0,G0 = take(data.S),take(data.G)
    F = take(fresh.r)-.5im*(take(fresh.n)+take(fresh.p))
    K(X) = _field_elastic_action(kernel,X,ks,work)
    (;S,G,V,gap,steps,inner) = _field_local_dyson(K,G0,S0,F,tol,budget,dim)
    n,en,ni = _field_local_source(K,G,V,take(data.L),take(used.n),take(fresh.n),tol,dim)
    p,ep,pi = _field_local_source(K,G,V,take(data.P),take(used.p),take(fresh.p),tol,dim)
    closure = norm(_field_local_width(S)-n-p)
    psd = min(_field_local_min(n),_field_local_min(p))
    error = maximum((gap,en,ep,closure))
    return (;r=_field_local_herm(S),n,p,error,psd,steps,inner=inner+ni+pi)
end
