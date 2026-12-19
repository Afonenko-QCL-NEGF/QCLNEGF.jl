# Одни узлы спектра для всех вариантов переноса L и P.
# Матрицы кинетики содержат исходный левый и правый узлы ровно один раз.
function _cell_refinement(plan,G,kinetics)
    all(p->p.q isa Int && p.q>=1 &&
        length(p.L)==length(p.P)==1+p.q*(length(G)-1),kinetics) ||
        throw(DimensionMismatch("узлы уточнения кинетики"))
    inputs = map(kinetics) do t
        (;L,P,q) = t
        all(x->isfinite(x) && x>0,L) && all(x->isfinite(x) && x>0,P) ||
            throw(ArgumentError("неположительная кинетика уточнения"))
        return (;q,logratio=log.(P).-log.(L),fill=L./(L.+P))
    end
    moments = _cell_moments(plan,G)
    bin = zeros(3,length(G),length(inputs))
    loss = negative = 0.
    for j in axes(moments,2)
        quadrature = _cell_rule(plan,view(moments,:,j))
        centre = plan.pad+j+plan.phase
        loss += quadrature.gap
        negative += max(0.,-quadrature.mass)
        for (u,mass) in zip(quadrature.nodes,quadrature.weights)
            x = centre+plan.σ*u
            if !(1<=x<=length(G))
                loss += mass
                continue
            end
            for (r,t) in enumerate(inputs)
                f = _cell_fill(t.logratio,t.fill,1+t.q*(x-1))
                for b in 1:3
                    bin[b,round(Int,x),r] += mass*f[b]
                end
            end
        end
    end
    return (;bin,loss,negative)
end
