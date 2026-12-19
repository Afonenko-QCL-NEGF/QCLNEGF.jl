# Локальные моменты спектральной меры в переменной E/h.
# Нормированный гаусс ширины σ с центрами через единицу образует
# разбиение единицы с ошибкой <= 2q/(1-q), q=exp(-2π²σ²).
# В построении узлов нет ни дозы, ни химического потенциала, ни L.
function _cell_plan(y,σ,n,phase)
    n isa Int && 1<=n<=12 && isfinite(y) && 0<y<=6 &&
        isfinite(σ) && 2<=σ<=6 && isfinite(phase) && 0<=phase<1 ||
        throw(ArgumentError("неверная проба спектральной меры"))
    pad = ceil(Int,14σ)+1
    count = 2pad+1
    map = zeros(n*(n+1),2count)
    for (j,m) in enumerate(-pad:pad)
        u = complex(m-phase,y)/σ
        w = -exp(-.5*u^2)/(sqrt(2π)*π*σ)
        # Ортонормированные относительно стандартной гауссовой меры He.
        p = zeros(ComplexF64,n)
        p[1] = 1
        for a in 2:n
            p[a] = (u*p[a-1]-(a>2 ? sqrt(a-2)*p[a-2] : 0.))/sqrt(a-1)
        end
        l = 0
        for b in 1:n, a in 1:b
            v = w*p[a]*p[b]
            map[l+1,j],map[l+1,j+count] = imag(v),real(v)
            map[l+2,j],map[l+2,j+count] = imag(u*v),real(u*v)
            l += 2
        end
    end
    return (;y,σ,n,phase,pad,count,map)
end

# Одна физическая диагональ hG со всеми энергиями на высоте yh.
function _cell_moments(plan,G)
    (;pad,count,map) = plan
    length(G)>2pad && all(isfinite,G) ||
        throw(ArgumentError("нечисловая или короткая верхняя линия"))
    width = length(G)-2pad
    blocks = Matrix{Float64}(undef,2count,width)
    for j in 1:width, i in 1:count
        v = G[i+j-1]
        blocks[i,j] = real(v)
        blocks[i+count,j] = imag(v)
    end
    return map*blocks
end

# Если мера положительна, M и B — матрицы формы и умножения на u.
# Обобщённая задача Bv=x Mv даёт узлы. Нормировки задаются проекцией
# константы на собственные векторы. При снижении порядка сохраняем
# потерю положительности и полную массу затронутой пробы.
function _cell_rule(plan,moments)
    (;n) = plan
    length(moments)==n*(n+1) && all(isfinite,moments) ||
        throw(ArgumentError("неверный вектор локальных моментов"))
    M,B = (Matrix{Float64}(undef,n,n) for _ in 1:2)
    l = 0
    for b in 1:n, a in 1:b
        M[b,a] = M[a,b] = moments[l+1]
        B[b,a] = B[a,b] = moments[l+2]
        l += 2
    end
    mass = M[1,1]
    least = 0.
    for rank in n:-1:1
        m = Symmetric(view(M,1:rank,1:rank))
        test = cholesky(m;check=false)
        if !issuccess(test)
            least = min(least,eigmin(m))
            continue
        end
        b = Symmetric(view(B,1:rank,1:rank))
        sol = eigen(b,m)
        nodes = sol.values
        weights = (sol.vectors' * view(M,1:rank,1)).^2
        gap = abs(sum(weights)-mass)
        if all(isfinite,nodes) && all(isfinite,weights) &&
                gap<=1e-10*mass && maximum(abs,nodes)<=14
            return (;nodes,weights,mass,rank,least,gap)
        end
    end
    return (;nodes=Float64[],weights=Float64[],mass,rank=0,least,gap=abs(mass))
end

# На положительных узлах L и P задают долю заполнения независимо
# от спектральной меры. При постоянном наклоне log(P/L) воспроизводим
# заполнение Ферми без знания температуры или μ. Линейное заполнение
# и кубическая интерполяция логарифма служат проверками чувствительности.
function _cell_fill(logratio,occupation,x)
    n = length(occupation)
    1<=x<=n || throw(ArgumentError("вне кинетического окна"))
    j = min(floor(Int,x),n-1)
    t = x-j
    a = (1-t)*logratio[j]+t*logratio[j+1]
    b = (1-t)*occupation[j]+t*occupation[j+1]
    if 1<j<n-1
        d0 = logratio[j-1]-2logratio[j]+logratio[j+1]
        d1 = logratio[j]-2logratio[j+1]+logratio[j+2]
        c = a+.5*t*(t-1)*((2-t)*d0+(1+t)*d1)/3
    else
        c = a
    end
    return _contour_fermi(a),b,_contour_fermi(c)
end

# Три способа переноса кинетики измеряются на одних положительных
# массах. Дополнительные функции тестируют эти массы после построения.
function _cell_diagonal(plan,G,L,P,tests)
    length(G)==length(L)==length(P) && all(v->isfinite(v) && v>0,L) &&
        all(v->isfinite(v) && v>0,P) || throw(ArgumentError("неположительная кинетика"))
    logratio = log.(P).-log.(L)
    fill = L./(L.+P)
    moments = _cell_moments(plan,G)
    acc = zeros(3+length(tests))
    counts = zeros(Int,plan.n+1)
    amounts = zeros(plan.n+1)
    least = missing_mass = weight_error = negative = reduced = 0.
    for j in axes(moments,2)
        q = _cell_rule(plan,view(moments,:,j))
        centre = plan.pad+j+plan.phase
        counts[q.rank+1] += 1
        amounts[q.rank+1] += q.mass
        least = min(least,q.least)
        negative += max(0.,-q.mass)
        weight_error += q.gap
        q.rank==plan.n || (reduced += abs(q.mass))
        q.rank==0 && (missing_mass += abs(q.mass))
        for a in eachindex(q.nodes)
            x = centre+plan.σ*q.nodes[a]
            w = q.weights[a]
            if !(1<=x<=length(G))
                missing_mass += w
                continue
            end
            f = _cell_fill(logratio,fill,x)
            for b in 1:3
                acc[b] += w*f[b]
            end
            for b in eachindex(tests)
                acc[b+3] += w*tests[b](x)
            end
        end
    end
    return (;acc,counts,amounts,least,missing_mass,weight_error,negative,reduced)
end
