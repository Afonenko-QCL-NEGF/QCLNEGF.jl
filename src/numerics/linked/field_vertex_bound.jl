# В скалярной мажоранте колонка 1 содержит норму на опорном состоянии.
# Колонка 2 ограничивает норму РАЗНОСТИ строк. Разность двух норм непригодна.
function _field_vertex_caps(ctx)
    (;scatter,p,op) = ctx
    (;C,P,Q,shifts) = scatter
    ng = length(shifts)
    first(shifts)==0 && all(>(0),shifts[2:end]) || error("порядок сдвигов")
    K = zeros(p.nk,p.nk,ng)
    for k=1:p.nk,l=1:p.nk,g=1:ng
        K[l,k,g] = maximum(abs,view(C,(l-1)*ng+g,k,:))
    end
    # Для IFR норма оператора равна норме матрицы Грама ранговых проекторов.
    if !isempty(P)
        K[:,:,1] .+= opnorm(abs2.(P*P')) .* (abs.(op.interfaces).*op.wk)
    end
    # Две крайние проекции и подъём с обратной проекцией в середине.
    rho = max(1.,opnorm(Q))
    K .*= rho^4
    return (;K,rho)
end

function _field_vertex_norms(ctx,reference,blocks)
    (;p,rule,w,thermal) = ctx
    (;fixed,difference) = blocks
    pair(key) = cat(getproperty(fixed,key),getproperty(difference,key);dims=3)
    G,A,L,P,T,B = map(pair,(:G,:A,:L,:P,:T,:B))
    n = length(w.lower)
    q = min(Float64(π),2rule.y*rule.step/rule.tau)
    bank(y,t) = [abs(_field_band(y,j-i,t)) for i=1:n,j=1:n]
    push(D,X) = reshape(D*reshape(X,n,:),size(X))
    d,e = bank(0.,Float64(π)),bank(rule.y,Float64(π))
    pole(z) = [abs(thermal.moment[j])/2*(1/abs(u-thermal.mu-im*v)+1/abs(u-thermal.mu+im*v))
               for u in z, (j,v) in enumerate(thermal.omega)]
    # Сумма норм обеих ориентаций. Для вычисления D1 достаточно одной.
    X,Xa = abs.(w.Fy).*T,abs.(w.Fy).*B
    D = (w.fb.+abs.(w.B)).*L .+ abs.(w.F).*P
    for v in (X,Xa)
        v[:,:,1] .+= abs.(w.Fy).*reference.T
    end
    D[:,:,1] .+= 2abs.(w.B).*reference.G
    function line(a,z,f,b,V,R,Ra,hh)
        c,h = bank(rule.y-a,q),bank(rule.y+a,q)
        common = push(hh,D)
        common[:,:,1] .+= abs.(b).*V .+ pole(z)*reference.M
        Z = common .+ abs.(f.-.5).*R .+ push(c,X) .+ push(h,Xa)
        Za = common .+ abs.(f.-.5).*Ra .+ push(c,Xa) .+ push(h,X)
        return Z,Za
    end
    W,Wa = line(0.,w.lower,w.F,w.B,reference.G,G,A,d)
    V,Va = line(rule.y,w.upper,w.Fy,w.By,reference.T,T,B,e)
    return (;G,A,L,P,T,B,W,Wa,V,Va,d,e)
end

function _field_vertex_envelope(ctx,caps,rows)
    (;w,p,scatter) = ctx
    (;G,A,L,P,T,B,W,Wa,V,Va,d,e) = rows
    (;K) = caps
    n = length(w.lower)
    I = zeros(n)
    I[w.centre] .= 1.
    O = 1 .- I
    α = transpose((p.spin_degeneracy*p.current_scale*w.step/(2π)).*p.wk)
    # Неотрицательный аналог свёртки. K уже содержит вес входного кольца.
    function move(X,which)
        Y = zero(X)
        for g in 2:length(scatter.shifts)
            s,t = scatter.shifts[g],scatter.t[g]
            b,a = which==:even ? (.5,.5) : which==:odd ? (abs(t),abs(t)) :
                  which==:n ? (.5abs(1-t),.5abs(1+t)) :
                  which==:p ? (.5abs(1+t),.5abs(1-t)) : error("неверный сдвиг")
            for h in 1:2
                @views mul!(Y[1:n-s,:,h],X[1+s:n,:,h],K[:,:,g],a,1.)
                @views mul!(Y[1+s:n,:,h],X[1:n-s,:,h],K[:,:,g],b,1.)
            end
        end
        return Y
    end
    function delta(X,Y)
        @views return sum(α.*(X[:,:,2].*(Y[:,:,1].+Y[:,:,2]).+X[:,:,1].*Y[:,:,2]))
    end
    mapbank(M,X) = reshape(M*reshape(X,n,:),size(X))
    F,H = abs.(w.F),abs.(w.Fy)
    R,Z = G+A,T+B
    N,U = move(I.*L,:n),move(I.*P,:p)
    outer = I.*(move(O.*L,:n).+move(O.*P,:p))
    r = move(G,:even)+move(W,:odd)+mapbank(d,outer)
    S = r .+ .5 .*(N.+U)
    h = move(T,:even)+move(V,:odd)+mapbank(e,outer)
    function moment(power)
        E = power ? p.energy_scale_eV.*abs.(w.lower.-w.voltage/2).*I : I
        y = power ? p.energy_scale_eV.*abs.(w.upper.-w.voltage/2).*I : I
        # Прямой конец, включая удалённые пары и причинное вычитание.
        first = 2delta(E.*r,L)+delta(E.*N,R)+2delta((F.*E).*S,R)+2delta((H.*y).*h,Z)
        # Второй конец. Умножение на энергию предшествует сдвигу.
        x0 = E.*(F.*G.+.5 .*L)
        xy = (y.*H).*T
        edge = 2 .* I.*(mapbank(transpose(d),x0).+mapbank(transpose(e),xy))
        second = 2*(delta(move(E.*G,:p),I.*L)+delta(move(x0,:even),R)+
            delta(move(xy,:even),Z)+delta(move(x0,:odd),W+Wa)+delta(move(xy,:odd),V+Va)+
            delta(move(edge,:p),O.*L)+delta(move(edge,:n),O.*P))
        # У невзвешенного тока эти два слагаемых совпадают и выпадают из разности.
        if power
            first += delta(E.*N,P)+delta(E.*U,L)
            second += delta(move(E.*L,:n),I.*P)+delta(move(E.*P,:p),I.*L)
        end
        return (;first,second,bound=.5*(first+second))
    end
    return (;current=moment(false),energy=moment(true))
end

function _field_vertex_local(ctx,caps,blocks,identity)
    (;p,w) = ctx
    (;fixed,difference,residue) = blocks
    row(key) = getproperty(fixed,key).+getproperty(difference,key)
    G,A,L,P,T,B = map(row,(:G,:A,:L,:P,:T,:B))
    F,H = abs.(w.F),abs.(w.Fy)
    α = transpose((p.spin_degeneracy*p.current_scale*w.step/(2π)).*p.wk)
    # D1(used)−D1(fresh) для обеих линий. Достаточны нормы невязок Σ и n.
    x = 2caps.rho.*(residue.S.*L.+residue.n.*G.+F.*residue.S.*(G.+A))
    y = 2caps.rho.*H.*residue.h.*(T.+B)
    # Статическая часть D1−D2 исчезает точно при A=L+P.
    I = zeros(length(F))
    I[w.centre] .= 1.
    jump = identity.*max.(1.,caps.rho.*max.(L.+P,G.+A))
    s = I.*F.*(jump*caps.K[:,:,1]).*(G.+A)
    E = p.energy_scale_eV.*abs.(w.lower.-w.voltage/2)
    Y = p.energy_scale_eV.*abs.(w.upper.-w.voltage/2)
    return (;local_J=sum(α.*(x.+y)),local_E=sum(α.*(x.*E.+y.*Y)),
             static_J=.5sum(α.*s),static_E=.5sum(α.*s.*E))
end
