# Для диагональной матрицы её собственные значения известны. Масштаб
# и допуск берём отдельно для каждой линии и каждого блока, как в
# _field_positivity и linked_modular_sigma.
function _modular_diagonal_positive(X)
    @inbounds for k in axes(X,3), e in axes(X,2)
        low,scale = Inf,floatmin(Float64)
        for i in axes(X,1)
            a = X[i,e,k]
            low = min(low,a)
            scale = max(scale,abs(a))
        end
        isfinite(scale) && low/scale>=-1.e-10 ||
            throw(ArgumentError("неверная диагональная инжекция при индексах ($e,$k)"))
    end
    return nothing
end

"""
    _modular_diagonal_sigma(n,p; pad=0,workers=1,max_bytes=typemax(Int),signed=false)

Причинная Σᴿ на диагоналях n,p в E₀. Входы Float64 имеют оси (z,E,k),
результат ComplexF64 содержит по `pad` наружных центров с каждой стороны.
При `pad=0` возвращается только рабочее окно. Бюджет покрывает результат,
одно общее ядро и по одному вектору БПФ на работника. Для вариаций
обеих инжекций `signed=true` разрешает любой знак при тех же ядре и окне.
"""
function _modular_diagonal_sigma(n,p;pad=0,workers=1,max_bytes=typemax(Int),signed::Bool=false,
        phase::Float64=0.)
    ndims(n)==3 && size(n)==size(p) && all(>(0),size(n)) ||
        throw(DimensionMismatch("ожидались непустые диагонали (z,E,k)"))
    n isa AbstractArray{Float64,3} && p isa AbstractArray{Float64,3} ||
        throw(ArgumentError("для диагональной самоэнергии нужны инжекции Float64"))
    Base.require_one_based_indexing(n,p)
    nz,ne,nk = size(n)
    # Общему планировщику нужны только размеры: nz*nk независимых
    # скалярных задач. Сами данные читаем в исходном порядке (z,E,k).
    shape = (1,1,ne,Base.checked_mul(nz,nk))
    plan = _modular_sigma_plan(reshape(n,shape),reshape(p,shape),pad,workers,max_bytes)
    if signed
        all(isfinite,n) && all(isfinite,p) ||
            throw(ArgumentError("неконечная вариация диагональной инжекции"))
    else
        _modular_diagonal_positive(n)
        _modular_diagonal_positive(p)
    end
    (;count,span,slots) = plan
    (;kernel,forward,backward) = _modular_sigma_kernel(plan,phase)
    S = Array{ComplexF64}(undef,nz,span,nk)
    N._production_worker_ranges!(nz*nk,slots;nested=true) do _,lo,hi
        x = Vector{ComplexF64}(undef,count)
        for job in lo:hi
            i,k = mod1(job,nz),cld(job,nz)
            @inbounds for e in 1:ne
                x[e] = n[i,e,k]+p[i,e,k]
            end
            fill!(view(x,ne+1:count),0.)
            forward*x
            x .*= kernel
            backward*x
            @inbounds for row in 1:span
                e = row-pad
                h = x[e>0 ? e : count+e]
                width = 1<=e<=ne ? n[i,e,k]+p[i,e,k] : 0.
                S[i,row,k] = complex(real(h),-.5width)
            end
        end
    end
    all(isfinite,S) || throw(ArgumentError("неконечная диагональная самоэнергия"))
    return S
end
