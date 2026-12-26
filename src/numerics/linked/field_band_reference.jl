# Положительная опора для проверки конечного энергетического окна.
# Здесь нет рассеяния. Рама центрального периода, U, внешние торцы,
# связи и сдвиг соседних периодов те же, что в резольвенте БДД.
function _field_band_hamiltonian(chain,k,U,v)
    (;periods,diagonal,links,hop,x,left,right,frame) = chain
    nz = size(frame,1)
    length(U)==nz && size(diagonal,1)==nz && length(x)==nz && length(links)==nz-1 ||
        throw(DimensionMismatch("оси эталонной цепи"))
    k isa Int && k in axes(diagonal,2) && periods isa Int && periods>=3 && isodd(periods) &&
        all(isfinite,U) && isfinite(v) || throw(ArgumentError("неверный срез эталонной цепи"))
    half = periods÷2
    center = view(diagonal,:,k) .+ U .+ v.*(.5 .- x)
    # Правый период читается при E+v. В общем гамильтониане его
    # диагональ ниже на v, включая при отрицательном направлении поля.
    dv = vec(center .- transpose(v.*(-half:half)))
    dv[1] += left
    dv[end] += right
    ev = repeat(vcat(links,hop),periods)
    pop!(ev)
    return SymTridiagonal(dv,ev)
end

function _field_band_poles(chain,k,U,v)
    H = _field_band_hamiltonian(chain,k,U,v)
    (;frame,periods) = chain
    nz = size(frame,1)
    rows = (periods÷2)*nz .+ (1:nz)
    levels,V = eigen!(H)
    amplitudes = transpose(frame)*view(V,rows,:)
    norm(amplitudes*transpose(amplitudes)-I,Inf)<=1.e-10 ||
        error("неполная спектральная опора центрального периода")
    return (;levels,amplitudes)
end

function _field_band_project(poles,coefficients)
    (;amplitudes) = poles
    return (amplitudes.*transpose(coefficients))*transpose(amplitudes)
end

# Доля линии Лоренца ниже границы. При нулевой ширине делим вес
# граничного полюса поровну. На удалённом хвосте не вычитаем из 1.
function _field_band_cdf(x,eta)
    iszero(eta) && return x<0 ? 0. : x>0 ? 1. : .5
    return atan(eta,-x)/π
end

function _field_band_integrals(poles,lo,hi,eta)
    isfinite(lo) && isfinite(hi) && lo<hi && 0<=eta<Inf ||
        throw(ArgumentError("неверное окно опорного спектра"))
    d = poles.levels
    l = _field_band_cdf.(lo.-d,eta)
    h = _field_band_cdf.(d.-hi,eta)
    # Разность аргументов при конечной ширине лежит между 0 и π.
    m = iszero(eta) ? 1 .- l .- h :
        atan.(eta*(hi-lo),(hi.-d).*(lo.-d).+eta^2)./π
    return (;inner=_field_band_project(poles,m),left=_field_band_project(poles,l),
        right=_field_band_project(poles,h))
end

function _field_band_midpoint(poles,lo,hi,eta,n)
    isfinite(lo) && isfinite(hi) && lo<hi && 0<eta<Inf && n isa Int && n>0 ||
        throw(ArgumentError("неверная сетка опорного спектра"))
    h = (hi-lo)/n
    w = zero(poles.levels)
    for j in 1:n
        z = lo+(j-.5)*h
        @. w += (eta*h/π)/((z-poles.levels)^2+eta^2)
    end
    return _field_band_project(poles,w)
end
