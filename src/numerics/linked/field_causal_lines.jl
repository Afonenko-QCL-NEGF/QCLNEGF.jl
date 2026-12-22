# Преобразование Коши линейной шапки с опорой [-1,1] в единицах шага.
# Вещественное значение означает предел сверху, включая полувычет.
function _field_hat_cauchy(z)
    if isreal(z)
        x = real(z)
        return complex(nodal_hat_pv(x,-1.,0.,1.),-.5max(0.,1-abs(x)))
    end
    imag(z)>0 || throw(ArgumentError("аргумент под вещественной осью"))
    if abs(z)<2
        return ((z+1)*(log(z+1)-log(z))+(z-1)*(log(z-1)-log(z)))/(2π)
    end
    return ((z+1)*log1p(inv(z))+(z-1)*log1p(-inv(z)))/(2π)
end

"""
    linked_causal_lines(n,p,y; workers=1)

Проверочная дисперсия из одной непрерывной положительной ширины Γ=n+p.
Массивы в E₀ имеют размер ранг × ранг × энергия × кольцо. На равномерной
оси Γ линейна между узлами и спадает до нуля за один шаг за каждым краем.
На центрах возвращаются эрмитова часть r и h=Σ(E+i y ΔE), где
Σ(z)=∫Γ(t)dt/(2π(z-t)). Возвращённые n и p ссылаются на входные матрицы.
Внешние полюса и статическая часть в расчёт не входят. Необходим отдельный
контроль полного спектра и обратного действия каналов.
"""
function linked_causal_lines(n,p,y; workers=1)
    _field_injection_axes(n,p,y,workers)
    rank,_,ne,nk = size(n)
    z = Float64(y)
    lower = [nodal_hat_pv(Float64(j),-1.,0.,1.) for j in 1-ne:ne-1]
    upper = [_field_hat_cauchy(complex(Float64(j),z)) for j in 1-ne:ne-1]
    # Первая координата — энергия источника. Операция справа без сопряжения.
    A = ComplexF64[lower[j-i+ne] for i in 1:ne, j in 1:ne]
    B = ComplexF64[upper[j-i+ne] for i in 1:ne, j in 1:ne]
    r,h = ntuple(_->Array{ComplexF64}(undef,size(n)),2)
    slots = _matsubara_resolvent_workers(workers,nk)
    N._production_worker_ranges!(nk,slots;nested=true) do _,lo,hi
        width = Array{ComplexF64}(undef,rank,rank,ne)
        for k in lo:hi
            @views width .= n[:,:,:,k] .+ p[:,:,:,k]
            for (dst,K) in ((r,A),(h,B))
                mul!(reshape(selectdim(dst,4,k),rank^2,ne),reshape(width,rank^2,ne),K)
            end
        end
    end
    all(isfinite,r) && all(isfinite,h) || error("нечисловое продолжение")
    return (;r,n,p,h)
end

function _field_injection_axes(n,p,y,workers)
    ndims(n)==4 && size(n)==size(p) || throw(DimensionMismatch("оси инжекций"))
    rank,cols,ne,nk = size(n)
    rank==cols>0 && ne>=2 && nk>0 ||
        throw(DimensionMismatch("матрицы непрерывной ширины"))
    y isa Real && !(y isa Bool) && isfinite(Float64(y)) && Float64(y)>0 ||
        throw(ArgumentError("высота верхней линии в шагах должна быть положительной"))
    all(isfinite,n) && all(isfinite,p) || throw(ArgumentError("нечисловая ширина"))
    for m in (n,p), a in eachslice(m;dims=(3,4))
        ishermitian(a) || throw(ArgumentError("неэрмитова инжекция"))
    end
    minimum(_field_positivity((n,p),workers))>=-1e-10 ||
        throw(ArgumentError("отрицательная инжекция"))
    return nothing
end
