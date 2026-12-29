# Малая диагностическая задача. Нормировки задаются интегралами, не числами фаз.
module PhaseExchangeProbe
using LinearAlgebra

"""Первая ось таблицы переходов — фаза источника. Веса уже включены."""
function reduce_exchange(L,P,R;tol=1e-13,steps=4096)
    b = length(L)
    @assert b>1 && length(P)==b && all(>(0),L) && all(>(0),P)
    @assert size(R)==(b,b,2,2) && all(isfinite,R) && minimum(R)>=0
    S = L+P
    sum(S)>1 || return (;status="capacity")
    function flux(x,y)
        T = zeros(b,b)
        for j in 1:2, k in 1:2
            T .+= R[:,:,j,k] .* (x[:,j]*y[:,k]')
        end
        return T
    end
    function data(z;right=z.>L)
        h = hcat((.!right)./L,right./P)
        # В точках z=L разрешена любая из двух односторонних производных.
        x = hcat(min.(z./L,1.),max.((z.-L)./P,0.))
        y = 1 .- x
        T = flux(x,y)
        J = vec(sum(T.-T';dims=1))
        G = flux(h,y)' + flux(x,h)
        G[diagind(G)] .= 0
        G[diagind(G)] .= -vec(sum(G;dims=1))
        return (;x,J,G)
    end
    mask = .!Matrix{Bool}(I,b,b)
    deriv = [data(z;right).G for z in (zero(L),L,S) for right in (trues(b),falses(b))]
    m = minimum(minimum(g[mask]) for g in deriv)
    d = maximum(sum(reduce((u,v)->max.(u,v),deriv).*mask;dims=1))
    m>0 && d>0 || return (;status="zero_lower_bound",m,d)
    eta = .5/d
    factor = 1-b*eta*m
    I0 = sum(L)
    z0 = I0>=1 ? L/I0 : L+P*((1-I0)/sum(P))
    z = copy(z0)
    accelerations = 0
    for i in 0:steps
        (;x,J,G) = data(z)
        @assert all(0 .< z .< S) && abs(sum(z)-1)<1.e-13
        error = norm(J,1)/(b*m)
        if error<=tol
            # Безразмерные строки притоков делим на d, строка числа нормирована.
            sv = svdvals(vcat(G/d,ones(1,b)/sqrt(b)))
            return (;status="verified",m,d,eta,factor,sv,error,iterations=i,accelerations,z,z0,
                initial_flow=norm(data(L).J,1),scalar_flow=norm(data(z0).J,1),
                final_flow=norm(J,1),occupied=x[:,1],added=x[:,2])
        end
        # Проверяем ускоренную пробу в том же срезе. При неудаче остаётся
        # доказанное сжатие. Критерий окончания определяется самим J.
        K = vcat(G/d,ones(1,b))
        delta = K\vcat(-J/d,1-sum(z))
        trial = z + delta
        if all(0 .< trial .< S) && norm(data(trial).J,1)<.5*norm(J,1)
            z = trial
            accelerations += 1
        else
            z .+= eta .* J
        end
        z ./= sum(z)
    end
    return (;status="budget",m,d,eta,factor,z)
end
end
