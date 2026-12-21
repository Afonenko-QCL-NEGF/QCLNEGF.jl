export linked_impurity_debye_nm_inv

"""
    linked_impurity_debye_nm_inv(p)

Обратная длина Дебая в нм⁻¹ для однородной трёхмерной плотности
ионизованных доноров одного периода при температуре решётки.
Параметры `q_s`, `qᴸᴼ_s` и температура LO сюда не входят.
"""
function linked_impurity_debye_nm_inv(p)
    sheet = RefOps.ionized_sheet_density(p)
    period = RefOps.period_length(p)
    kT = CODATA.kᴮ*p.Tᴸ
    all(x->isfinite(x) && x>zero(x),(sheet,period,kT,p.ε_s)) ||
        throw(ArgumentError("для экрана Дебая нужны положительные N₀, L, T и ε_s"))
    λ = sqrt(CODATA.e^2*sheet/(period*CODATA.ε₀*p.ε_s*kT))
    q = Float64(ustrip(u"nm^-1",λ))
    isfinite(q) && q>0 || throw(ArgumentError("неверная обратная длина Дебая"))
    return q
end

function _impurity_screening(p,model)
    model===:single_2d && return nothing
    model===:periodic_debye || throw(ArgumentError("неизвестная модель примесей"))
    return linked_impurity_debye_nm_inv(p)
end

function _impurity_axis(rule,model,screening)
    model===:single_2d && return rule
    return (;rule...,model,debye_nm_inv=screening)
end

function _periodic_impurity_data(p,s,g,donor,sites,screening)
    _check_linked_period(p,s,g,length(donor))
    target = ustrip(u"m^-2",RefOps.ionized_sheet_density(p))
    isapprox(sum(donor),target;rtol=64eps(Float64)*sqrt(length(donor))) ||
        throw(ArgumentError("доза примесей за период отличается от ионизованного листа"))
    period = N.scaled_value(RefOps.period_length(p),s,:length)
    λ = screening*(s.L₀_m*1e9)
    all(x->isfinite(x) && x>0,(period,λ)) ||
        throw(ArgumentError("неверный масштаб для периодических примесей"))
    return (;period,λ,x=g.x,d=g.x[sites],dose=donor[sites],root=sqrt.(donor[sites]))
end

# Каждый донор даёт произведение двух потенциалов от одного и того же
# образа. Для n≥1 расстояние до доноров справа равно L−x+d+(n−1)L,
# слева x+L−d+(n−1)L. Каждая полупрямая даёт один столбец матрицы
# Грама. В показателях экспонент остаются только реальные расстояния.
function _periodic_impurity(q,data,distances,scale)
    (;period,λ,x,d,dose,root) = data
    Q = hypot(q,λ)
    denominator = -expm1(-2Q*period)
    left = sqrt(sum(j->dose[j]*exp(-2Q*(period-d[j])),eachindex(d))/denominator)
    right = sqrt(sum(j->dose[j]*exp(-2Q*d[j]),eachindex(d))/denominator)
    factor = Matrix{Float64}(undef,length(x),length(d)+2)
    @views begin
        factor[:,1:end-2] .= exp.(-Q .* distances) .* transpose(root)
        factor[:,end-1] .= left .* exp.(-Q .* x)
        factor[:,end] .= right .* exp.(-Q .* (period .- x))
    end
    return (scale/Q)^2 .* (factor*factor')
end
