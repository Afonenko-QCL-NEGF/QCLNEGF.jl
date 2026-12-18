# Предиктор для комплексного источника в подпространстве Γ z.
# В самом отображении остаются все фононы, дисперсия и оба контакта.
function _field_fill(gamma,L,P)
    n = real(dot(gamma,L))
    p = real(dot(gamma,P))
    s = n+p
    s>1e-70 || return (Inf,0.,0.)
    return (s,clamp(n/s,0.,1.),clamp(p/s,0.,1.))
end

# Для неэрмитовой V нужны два треугольника. У диагонали и у зондов
# мнимая часть задаётся отдельно и не отбрасывается.
@views function _field_spectral_columns!(X,Y,plan,A,V)
    (;Q,P,pairs) = plan
    a = Q*A*transpose(Q)
    v = Q*V*transpose(Q)
    for (l,(i,j)) in enumerate(pairs)
        X[l] = a[i,j]
        Y[l,1] = v[i,j]
        Y[l,2] = i==j ? 0. : v[j,i]
    end
    for (l,row) in enumerate(eachrow(P))
        i = l+length(pairs)
        X[i] = dot(row,A,row)
        Y[i,1] = dot(row,V,row)
        Y[i,2] = 0.
    end
end

@views function _field_spectral_block(ctx,state,W,energies)
    (;scatter,p) = ctx
    (;used,data) = state
    n,nk = length(energies),p.nk
    m = n*nk
    X = Matrix{ComplexF64}(undef,size(W,1),m)
    Y = Array{ComplexF64}(undef,size(W,1),2,m)
    den,f = zeros(m),zeros(m)
    for (q,e) in enumerate(energies), k in 1:nk
        i = k+(q-1)*nk
        gamma = used.n[:,:,e,k]+used.p[:,:,e,k]
        G = data.G[:,:,e,k]
        L,P = data.L[:,:,e,k],data.P[:,:,e,k]
        normalization,portion,_ = _field_fill(gamma,L,P)
        den[i] = normalization
        f[i] = portion
        _field_spectral_columns!(X[:,i],Y[:,:,i],scatter,L+P,G*gamma*G)
    end
    B = Matrix{ComplexF64}(I,m,m)
    top = length(scatter.shifts)
    for q in 1:n, t in max(1,q-1):min(n,q+1), k in 1:nk, l in 1:nk
        i,j = k+(q-1)*nk,l+(t-1)*nk
        g = q==t ? 1 : top
        weight = q==t ? 1. : .5+(t-q)*scatter.t[g]*(f[j]-.5)
        v = 0.0im
        @inbounds for a in axes(W,1)
            v += W[a,l,k,g]*(conj(X[a,i])*Y[a,1,j]+X[a,i]*Y[a,2,j])
        end
        B[i,j] -= weight*v/den[i]
    end
    return B
end

function _field_spectral_factor(ctx,state)
    (;p,workers,scatter,op,w) = ctx
    W = _field_vertex_weights(scatter,op)
    h,n = last(scatter.shifts),length(w.centre)
    issorted(scatter.shifts) && h>0 || throw(ArgumentError("не найден старший сдвиг LO"))
    blocks = Vector{Matrix{ComplexF64}}(undef,min(h,n))
    N._production_worker_ranges!(length(blocks),min(workers,length(blocks));nested=true) do _,lo,hi
        for e in lo:hi
            block = _field_spectral_block(ctx,state,W,e:h:n)
            blocks[e] = inv(block)
            norm(blocks[e]*block-I,Inf)<1e-9 && norm(block*blocks[e]-I,Inf)<1e-9 ||
                error("неверное обращение спектрального блока")
        end
    end
    return (;blocks,h)
end

@views function _field_spectral_update!(Y,ctx,state,pre)
    (;p,w) = ctx
    (;used,data) = state
    (;blocks,h) = pre
    nk,n = p.nk,length(w.centre)
    peak = 0.
    for e in eachindex(blocks)
        rows = e:h:n
        b = Vector{ComplexF64}(undef,nk*length(rows))
        f,g = zeros(length(b)),zeros(length(b))
        for (t,q) in enumerate(rows), k in 1:nk
            i = k+(t-1)*nk
            a,d = used.n[:,:,q,k],used.p[:,:,q,k]
            L,P = data.L[:,:,q,k],data.P[:,:,q,k]
            den,left,right = _field_fill(a+d,L,P)
            f[i] = left
            g[i] = right
            v = (Y.r[:,:,q,k]-used.r[:,:,q,k])-.5im*((Y.n[:,:,q,k]-a)+(Y.p[:,:,q,k]-d))
            b[i] = dot(L+P,v)/den
        end
        delta = blocks[e]*b-b
        peak = max(peak,maximum(abs,delta))
        for (t,q) in enumerate(rows), k in 1:nk
            l = k+(t-1)*nk
            v = delta[l]
            for j in 1:p.r, i in 1:p.r
                a = used.n[i,j,q,k]+used.p[i,j,q,k]
                Y.r[i,j,q,k] += real(v)*a
                Y.n[i,j,q,k] -= 2imag(v)*f[l]*a
                Y.p[i,j,q,k] -= 2imag(v)*g[l]*a
            end
        end
    end
    return peak
end
