# Экспериментальная квадратура для одной и той же спектральной меры.
# G диагональна здесь только по наблюдаемой координате. Диагонали
# берутся после решения полной задачи, включая контакты.
public linked_two_height_charge

function _spectral_rules(low,high,μ,kT)
    h = high.step
    low.length==high.length && low.length isa Int && low.length>0 &&
        low.first==high.first && low.first isa Int && low.step==h ||
        throw(ArgumentError("разные окна энергетических линий"))
    all(isfinite,(μ,kT,h,low.phase,high.phase,low.y,high.y,high.cut,high.tau)) &&
        0<=low.phase<1 && 0<=high.phase<1 && h>0 && kT>0 && high.tau>0 &&
        0<low.y<high.y && high.y*h<π*min(high.tau,kT) ||
        throw(ArgumentError("неверные высоты, шаг или полюс теплового окна"))
    # Для используемых линий y₁/δ и y₂/δ равны 10½ и 11½.
    # Конечная рекурсия допустима только при целых и полуцелых отношениях.
    gap = high.y-low.y
    m = 2*low.y/gap
    isinteger(m) && 1<=m<=64 ||
        throw(ArgumentError("ожидается разделимая пара высот без близкого вырождения"))
    return (;low,high,μ,kT,δ=gap*h,m=Int(m))
end

@inline function _spectral_window(z,plan)
    (;μ,kT,high) = plan
    return _contour_fermi((z-μ)/kT)*_contour_fermi((high.cut-z)/high.tau)
end

# Обратный образ 1/(2cosh(δt/2)) при преобразовании exp(−itE).
# При u=(E′−E)/δ ядро равно 1/(2cosh(πu)), интеграл 1/2.
# При |u|>14 пропущено не более 2exp(−14π)/π. Ближайший
# полюс ядра на высоте 1/2, полюсы F при |Im u|>1.
function _spectral_sech(x,plan)
    s = _spectral_window(x,plan)/2
    for j in 1:224
        u = j/16
        b = plan.δ*u
        s += (_spectral_window(x-b,plan)+_spectral_window(x+b,plan))/(2cosh(π*u))
    end
    return s/16
end

# R_m(t) = sinh(mδt/2)/sinh(δt). Из R_m = 2cosh((m−2)δt/2)+R_{m−4}
# следуют конечная сумма сдвигов F и один гладкий остаток, без
# умножения высокочастотного шума G на растущую экспоненту.
function _spectral_weights(plan,lower::Bool)
    r = lower ? plan.low : plan.high
    v = Vector{Float64}(undef,r.length)
    for j in 1:r.length
        x = (r.first+(j-1)+r.phase)*r.step
        m = lower ? plan.m+2 : plan.m
        s = 0.
        while m>2
            s += 2real(_spectral_window(complex(x,(m-2)*plan.δ/2),plan))
            m -= 4
        end
        if m==2
            s += _spectral_window(x,plan)
        elseif abs(m)==1
            s += m*_spectral_sech(x,plan)
        end
        v[j] = lower ? s : -s
    end
    all(isfinite,v) || throw(ArgumentError("нечисловые веса спектра"))
    return v
end

# Оси nz × nE × nk. Вход уже содержит −Im Gᴿ, множитель 1/π
# добавляется здесь. Веса колец со спином и дозой входят один раз.
function _spectral_line(plan,lower::Bool,spectrum,weights)
    nz,n,nk = size(spectrum)
    nz>0 && nk>0 && n==plan.high.length && length(weights)==nk ||
        throw(DimensionMismatch("узлы двухвысотной квадратуры"))
    all(x->isfinite(x) && x>0,weights) ||
        throw(ArgumentError("неположительный вес кольца"))
    coeff = _spectral_weights(plan,lower)
    mass = zeros(nz,nk)
    for k in 1:nk, i in 1:nz
        s = c = 0.
        for j in 1:n
            x = spectrum[i,j,k]
            isfinite(x) && x>=-1.e-10 || throw(ArgumentError("недопустимая диагональ спектра"))
            a = coeff[j]*x-c
            v = s+a
            c = (v-s)-a
            s = v
        end
        mass[i,k] = s*(plan.high.step/π)*weights[k]
    end
    all(isfinite,mass) || throw(ArgumentError("нечисловой интеграл спектра"))
    return mass
end

function _spectral_sum(first,second)
    size(first)==size(second) || throw(DimensionMismatch("разные кольца или ячейки"))
    thermal = first+second
    profile = vec(sum(thermal;dims=2))
    return (;method=:two_height,by_ring=thermal,profile,number=sum(profile),
        component_L1=(norm(first,1),norm(second,1)),physical_validation=:pending)
end

"""
    linked_two_height_charge(low, high, μ, kT, weights)

Тепловой интеграл спектральной меры на двух высотах. Оба аргумента —
именованные кортежи с полями `rule` и `spectrum`. В каждом правиле нужны
`first`, `length`, `step`, `phase`, `y`. Высота дана в шагах, фаза
в [0,1). Обе линии используют одну отсечку `high.rule.cut` и
`high.rule.tau`. Энергии в E₀. Массив содержит −Im diag Gᴿ без
множителя 1/π, оси z × энергия × кольцо без запаса. Веса равны
gₛ wₖ/N₀ в безразмерных единицах. Результат в долях N₀.

Если обе диагонали порождены одной причинной мерой, интеграл восстанавливает
∫ F dM при F=f(E−μ) f(cut−E) в пределе точных квадратур. Сами входы
не доказывают этой гипотезы. В поле остаётся измерить ∫(L−FA) на прежнем
кинетическом состоянии. Операция не определяет физическую приёмку.
"""
function linked_two_height_charge(low,high,μ,kT,weights::AbstractVector{<:Real})
    plan = _spectral_rules(low.rule,high.rule,μ,kT)
    for line in (low,high)
        line.spectrum isa AbstractArray{<:Real,3} ||
            throw(DimensionMismatch("нужны три оси диагонали −Im G"))
        Base.require_one_based_indexing(line.spectrum,weights)
    end
    return _spectral_sum(_spectral_line(plan,true,low.spectrum,weights),
        _spectral_line(plan,false,high.spectrum,weights))
end

# Разность вычисляется из наблюдаемой L и скачка Gᴿ. Ни T, ни
# заданная доза не входят в оценку остатка. Не заменять его нулём
# даже в равновесии. Сохраняем отдельно обе исходные суммы.
function _spectral_kinetic(trial,I,FA)
    size(I)==size(FA)==size(trial.by_ring) || throw(DimensionMismatch("оси I, FA и интеграла"))
    all(isfinite,I) && all(isfinite,FA) || throw(ArgumentError("нечисловая кинетика"))
    remainder = I-FA
    by_ring = trial.by_ring+remainder
    profile = vec(sum(by_ring;dims=2))
    return (;trial.method,by_ring,profile,number=sum(profile),thermal=trial.number,
        remainder_L1=norm(remainder,1),direct_number=sum(I),raw_L1=norm(by_ring-I,1),
        physical_validation=:pending)
end

function _spectral_electrostatics(q,reference,p,electrostatics,U)
    gauss = _thermal_gauss(electrostatics,U,p.target_dimless*q.profile)
    profile_L1 = norm(vec(q.by_ring)-vec(reference),1)
    eligible = abs(q.number-1)<=1e-10 && gauss.neutrality<=1e-10
    update = if eligible
        _,check = _field_poisson(electrostatics,U,p.target_dimless,q.profile)
        (;check.delta_U)
    else
        (;)
    end
    consistent = eligible && _thermal_gauss_passed(gauss) && update.delta_U<=1e-7 &&
        profile_L1<=1e-10
    return (;q...,profile_L1,gauss,update...,consistent)
end
