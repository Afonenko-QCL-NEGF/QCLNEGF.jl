export linked_bdd_window_bound

# Нижняя оценка меры вне окна из первых двух моментов. Если m > hi,
# то ∫(E-hi)₊ ≥ m-hi. По Коши квадрат слева не больше произведения
# массы выше hi и ∫(E-hi)². Левый край проверяем тем же способом.
function _bdd_outside_mass(m,v,lo,hi)
    d = max(m-hi,lo-m,0.)
    iszero(d) && return 0.
    # Не теряем точечную меру при очень малом ненулевом d.
    return (d/hypot(d,sqrt(v)))^2
end

function _bdd_window_moment(sigma,r,nk)
    isnothing(sigma) && return
    size(sigma)==(r,r,nk) ||
        throw(DimensionMismatch("ожидался момент Σ в раме Q для каждого кольца"))
    for C in eachslice(sigma;dims=3)
        all(isfinite,C) || throw(ArgumentError("нечисловой момент Σ"))
        tol = 128eps(Float64)*norm(C)
        norm(C-C')<=tol && eigmin(Hermitian(C))>=-tol ||
            throw(ArgumentError("момент Σ должен быть эрмитовым и неотрицательным"))
    end
end

function _bdd_window_ring(chain,U,V,a,t,var_t,lo,hi,C)
    (;frame,x,links,hop,diagonal) = chain
    H = SymTridiagonal(diagonal[:,1]+t*a+U+V*(.5 .- x),links)
    F = eigen(Hermitian(frame'*(H*frame)))
    q = frame*F.vectors
    y = H*q
    q2 = sum(abs2,q;dims=1)
    means = vec(real.(sum(conj.(q).*y;dims=1))./q2)
    internal = vec(sum(abs2,y.-q.*transpose(means);dims=1)./q2)
    # H действует на вектор в центральном периоде. В соседних периодах
    # остаются две амплитуды, по одной через каждую грань.
    seams = abs2(hop).*(abs2.(q[1,:])+abs2.(q[end,:]))./vec(q2)
    radial = var_t.*vec(sum(abs2,a.*q;dims=1)./q2)
    extra = isnothing(C) ? zero(means) :
        max.(0.,real.(diag(F.vectors'*C*F.vectors))./vec(q2))
    variance = internal+seams+radial+extra
    all(isfinite,means) && all(isfinite,variance) ||
        throw(ArgumentError("нечисловая оценка моментов БДД"))
    outside = _bdd_outside_mass.(means,variance,lo,hi)
    bound = norm(outside)/sqrt(length(outside))
    return (;t,var_t,basis=F.vectors,means,internal,seams,radial,extra,variance,outside,bound)
end

"""
    linked_bdd_window_bound(chain,κ,wk; potential,voltage,window,
                            measure=:annular,sigma_moment=nothing)

Нижняя граница `‖I-S‖_F/√r` на каждом кольце для положительной
нормированной спектральной меры в ортонормированной раме Q центрального
периода. S — масса внутри замкнутого `window=(lo,hi)`. Границы, потенциал
и падение энергии за период задаются в E₀. `κ` в 1/L₀, `wk` содержит
Δ(κ²)/(4π). Режим `:node` берёт исходный радиус, `:annular` среднее по κ².

Используются моменты I, H и H²+C, где H включает поле, U и обе связи
с соседними периодами. По умолчанию C=0 соответствует свободной цепи.
В `sigma_moment` можно передать эрмитов коэффициент при 1/z в Σ(z)
в раме Q, размера (r,r,nk) в E₀². При `:annular` это его среднее по
κ². Постоянная часть собственной энергии должна уже входить в H.

`bounds[k]` относится к норме **средней матрицы** на кольце. В `rings[k]`
вернутся выбранный базис, средние, части дисперсии и оценки по направлениям.
Для произвольного приближения G сначала проверяют гипотезы о моментах и
положительности. Граница не оценивает ошибку тока или заселённости.
"""
function linked_bdd_window_bound(chain,κ,wk;potential,voltage,window,
        measure=:annular,sigma_moment=nothing)
    measure in (:node,:annular) || throw(ArgumentError("неизвестная радиальная мера"))
    nz,r = size(chain.frame)
    nk = length(κ)
    size(chain.diagonal)==(nz,nk) && size(potential)==size(chain.x)==(nz,) &&
        length(chain.links)==nz-1 && nz>=2 && 1<=r<=nz ||
        throw(DimensionMismatch("несогласованная цепь БДД"))
    chain.periods isa Integer && isodd(chain.periods) && chain.periods>=3 ||
        throw(ArgumentError("нужен центральный период между двумя соседями"))
    (window isa Tuple || window isa AbstractVector) && length(window)==2 ||
        throw(ArgumentError("нужны два края окна"))
    lo,hi = window
    valid(x) = x isa Real && isfinite(x)
    all(valid,(lo,hi,voltage,chain.hop)) && lo<hi &&
        all(v->all(valid,v),(potential,chain.x,chain.links,chain.diagonal)) ||
        throw(ArgumentError("неверное окно, поле или матрица БДД"))
    Q = chain.frame
    norm(Q'*Q-I)<=1.e-11 || throw(ArgumentError("неортонормированная рама БДД"))
    _bdd_window_moment(sigma_moment,r,nk)
    rule = _field_annular_rule(chain,κ,wk,0)
    a = (chain.diagonal[:,end]-chain.diagonal[:,1])./last(κ)^2
    rings = map(1:nk) do k
        x,y = rule.faces[k]^2,rule.faces[k+1]^2
        t,var_t = measure===:node ? (κ[k]^2,0.) : ((x+y)/2,(y-x)^2/12)
        C = isnothing(sigma_moment) ? nothing : view(sigma_moment,:,:,k)
        _bdd_window_ring(chain,potential,voltage,a,t,var_t,lo,hi,C)
    end
    return (;lo,hi,measure,rings,bounds=[v.bound for v in rings])
end
