# То же пространство, что у :krylov. На u и трёх столбцах, затем
# на собранном шаге нужны по две касательные в x и F(x).
const _MODULAR_DRIFT_PLAN =
    (;max_columns=3,raw_calls=2,tangent_calls=10,tolerance=1.e-11,reserve=.05)

# Ранг физических направлений WP после обеих проекций проверяем
# отдельно от ранга K. В координатах W постоянная мода U направлена
# вдоль вектора metric.U. Его квадрат пропорционален длине ячейки.
# После сборки шага массивы V свободны для QR с повторной ортогонализацией.
function _modular_drift_basis!(V,coeff,Wu,gauge)
    m = length(V)
    R = zeros(m,m)
    for j in 1:m
        z = V[j]
        if !isempty(gauge)
            potential = view(z,length(z)-length(gauge)+1:length(z))
            axpy!(-dot(gauge,potential),gauge,potential)
        end
        axpy!(-coeff[j],Wu,z)
        for pass in 1:2, i in 1:j-1
            c = dot(V[i],z)
            R[i,j] += c
            axpy!(-c,V[i],z)
        end
        h = R[j,j] = norm(z)
        isfinite(h) || error("нечисловая проекция столбца Крылова")
        h>0 && (z ./= h)
    end
    s = svdvals(R)
    basis_limit = sqrt(eps())*max(1.,first(s))
    return (;basis_R=vec(R),basis_singular_values=s,basis_limit,basis_rank=count(>(basis_limit),s))
end

# Для люфта числа t добавляем t WA u / DI u. Сохраняем координаты
# в базисе Арнольди и норму ортогонального остатка. Последний вектор
# z ещё не нормирован. При точном замыкании его координата нулевая.
function _modular_drift_column(Au,DIu,V,z,h)
    a = Au./DIu
    j = length(V)
    column = zeros(j+2)
    h>0 && (z ./= h)
    for pass in 1:2, i in 1:j+1
        w = i<=j ? V[i] : z
        c = dot(w,a)
        column[i] += c
        axpy!(-c,w,a)
    end
    column[end] = norm(a)
    return column
end

# При Q=t после минимизации по нейтральным столбцам остаются вектор
# e+t w и дрейф D*+t λ. От центра допустимый разброс дрейфа равен
# τ √(R₀²−‖e+t w‖²). Экстремумы на эллипсе ограничиваем полосой
# |t|≤η. Это только диагностика, выбираемый шаг всегда имеет Q=0.
function _modular_drift_slack(e,w,D,lambda,tau,R0,eta)
    empty = (;drift_slack_feasible=false)
    a = norm(w)
    if iszero(a)
        norm(e)<=R0 || return empty
        upper,lower = sign(lambda)*eta,-sign(lambda)*eta
    else
        mid = -dot(e,w/a)/a
        closest = clamp(mid,-eta,eta)
        norm(e+closest*w)<=R0 || return empty
        r = norm(e+mid*w)
        radius = sqrt(max(0.,(R0-r)*(R0+r)))/a
        shift = iszero(lambda) ? 0. : radius*(lambda/hypot(lambda,tau*a))
        upper,lower = clamp(mid+shift,-eta,eta),clamp(mid-shift,-eta,eta)
    end
    function edge(t,side)
        r = norm(e+t*w)
        return D+t*lambda+side*tau*sqrt(max(0.,(R0-r)*(R0+r)))
    end
    return (;drift_slack_feasible=true,drift_slack_low=edge(lower,-1),
        drift_slack_high=edge(upper,1))
end

# H=UΣVᵀ. В координатах y=ΣVᵀ(c−c*) квадрат нормы равен ρ*²+‖y‖²,
# D=D*+(Σ⁻¹Vᵀd)ᵀy. Ни матрица Грама, ни квадрат её обусловленности
# здесь не нужны. При потере ранга сохраняем потерянную проекцию d.
function _modular_drift_fit(H,f,beta,rank,limit,drift,slack_column)
    (;DDu,DIu,drift_offset,drift_columns,column_seconds,R0) = drift
    plan = _MODULAR_DRIFT_PLAN
    eta = plan.tolerance
    d = f.Vt*drift_columns
    drift_lost = norm(view(d,rank+1:length(d)))
    log = (;hessenberg=vec(H),beta,DDu,drift_offset,drift_columns,column_seconds,
        slack_column,singular_values=f.S,rank_limit=limit,drift_lost)
    rank==length(d) || return nothing,(;log...,reason=:rank_deficient)

    rhs = [beta; zeros(length(d))]
    c = f \ -rhs
    e = rhs+H*c
    linear_minimum = norm(e)
    minimum_D = drift_offset+dot(c,drift_columns)
    s = d./f.S
    drift_gain = norm(s)
    drift_floor = 256eps()*max(1.,norm(drift_columns))/last(f.S)
    # Модель при разрешённом отклонении числа. Последняя компонента
    # столбца люфта ортогональна и H, и правой части.
    h = slack_column[1:end-1]
    cQ = f \ -h
    w = [h+H*cQ; slack_column[end]]
    lambda = DDu/DIu+dot(cQ,drift_columns)
    all(isfinite,(linear_minimum,minimum_D,drift_gain,drift_floor,lambda,norm(w))) ||
        return nothing,(;log...,reason=:nonfinite_prediction)
    slack = _modular_drift_slack([e;0.],w,minimum_D,lambda,drift_gain,R0,eta)
    log = (;log...,linear_minimum,minimum_D,drift_gain,drift_floor,slack...)
    linear_minimum<=R0 || return nothing,(;log...,reason=:residual_infeasible)
    radius = sqrt((R0-linear_minimum)*(R0+linear_minimum))
    drift_radius = drift_gain*radius
    log = (;log...,drift_radius,drift_low=minimum_D-drift_radius,
        drift_high=minimum_D+drift_radius)
    if abs(minimum_D)<=eta
        drift_mode,drift_target = :minimum,minimum_D
    else
        drift_gain>drift_floor || return nothing,(;log...,reason=:drift_rank)
        distance = abs(minimum_D)-eta
        if distance<=drift_radius
            drift_mode,drift_target = :band,copysign(eta,minimum_D)
            length_y = distance/drift_gain
        else
            drift_mode = :reserve
            length_y = (1-plan.reserve)*radius
            drift_target = minimum_D-copysign(length_y*drift_gain,minimum_D)
        end
        y = -copysign(length_y,minimum_D).*(s./drift_gain)
        c .+= f.V*(y./f.S)
    end
    drift_residual = norm(rhs+H*c)
    all(isfinite,c) && all(isfinite,(drift_target,drift_residual)) ||
        return nothing,(;log...,reason=:nonfinite_prediction)
    return c,(;log...,drift_mode,drift_target,drift_residual)
end

# Радиус касательной ограничивает линейную траекторию. Прямые
# отклики в F(x) и F(x+δ) нелинейны. Сравниваем именно маски ветвей
# Бернштейна, так как два переключения могут оставить счётчик прежним.
function _modular_drift_mask_changes(x,z,fft)
    hasproperty(fft,:bernstein) || return 0
    nz,ne,nk,na = size(x.n)
    n = ne*na
    y = Vector{Float64}(undef,n)
    C = Matrix{Float64}(undef,n-1,size(fft.bernstein,1))
    before,after = falses(n-1),falses(n-1)
    changed = 0
    for k in 1:nk, i in 1:nz
        for (state,mask) in ((x,before),(z,after))
            for e in 1:ne, a in 1:na
                y[(e-1)*na+a] = state.n[i,e,k,a]+state.p[i,e,k,a]
            end
            _modular_bernstein_coeff!(C,y,fft.bernstein,mask)
        end
        changed += count(j->before[j]!=after[j],eachindex(before))
    end
    return changed
end
