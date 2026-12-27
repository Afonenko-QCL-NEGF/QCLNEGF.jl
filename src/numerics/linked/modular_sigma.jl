export linked_modular_sigma

function _modular_sigma_plan(n,p,pad,workers,max_bytes)
    ndims(n)==4 && size(n)==size(p) || throw(DimensionMismatch("оси инжекций n,p"))
    nz,cols,ne,nk = size(n)
    nz==cols>0 && ne>0 && nk>0 || throw(DimensionMismatch("нужны непустые блоки (z,z,E,k)"))
    pad isa Int && pad>=0 && max_bytes isa Integer && max_bytes>0 ||
        throw(ArgumentError("неверная ширина внешней полосы или бюджет дисперсии"))
    span = big(ne)+2big(pad)
    output = sizeof(ComplexF64)*big(nz)^2*span*nk
    limit = min(big(max_bytes),big(typemax(Int)))
    output<=limit || throw(ArgumentError("для результата Σ нужно $output байт при лимите $limit"))
    # Для Γ на 1:ne и выхода на 1-pad:ne+pad разности индексов занимают
    # ровно 2(ne+pad)-1 позиций. Оба крайних лага должны быть различны.
    radius = ne+pad-1
    count = nextprod((2,3,5),2radius+1)
    pairs = nz*(nz+1)÷2
    slots = _matsubara_resolvent_workers(workers,pairs*nk)
    fft_bytes = sizeof(ComplexF64)*big(count)*(slots+1)
    check_bytes = sizeof(ComplexF64)*big(nz)^2*min(workers,ne*nk,Threads.nthreads(:default))
    need = max(output+fft_bytes,check_bytes)
    need<=limit || throw(ArgumentError("для основных массивов дисперсии нужно $need байт при лимите $limit"))
    return (;nz,ne,nk,pad,span=Int(span),radius,count,pairs,slots)
end

# Скачок на исходном окне добавляем после БПФ, без свёртки.
function _modular_sigma_kernel(plan,phase::Float64=0.)
    (;count,radius) = plan
    abs(phase)<.5 || throw(ArgumentError("фаза должна быть строго внутри ячейки"))
    kernel = zeros(ComplexF64,count)
    if iszero(phase)
        positive = reshape(view(kernel,2:radius+1),1,radius)
        _field_band_kernel!(positive,range(1.5;step=1.,length=radius))
        for d in 1:radius
            kernel[count-d+1] = -kernel[d+1]
        end
    else
        _modular_cell_kernel!(kernel,radius,phase)
    end
    opts = (;flags=N.FFTW.ESTIMATE | N.FFTW.UNALIGNED,num_threads=1)
    forward = N.FFTW.plan_fft!(kernel;opts...)
    backward = N.FFTW.plan_bfft!(kernel;opts...)
    forward*kernel
    kernel ./= count
    return (;kernel,forward,backward)
end

@inline function _modular_width(n,p,i,j,e,k)
    @inbounds begin
        a = n[i,j,e,k]+p[i,j,e,k]
        i==j && return real(a)
        b = n[j,i,e,k]+p[j,i,e,k]
        return .5*(a+conj(b))
    end
end

function _modular_sigma_fft(n,p,plan,phase::Float64=0.)
    (;nz,ne,nk,pad,span,count,pairs,slots) = plan
    (;kernel,forward,backward) = _modular_sigma_kernel(plan,phase)
    S = Array{ComplexF64}(undef,nz,nz,span,nk)
    N._production_worker_ranges!(pairs*nk,slots;nested=true) do _,lo,hi
        x = Vector{ComplexF64}(undef,count)
        for job in lo:hi
            k = cld(job,pairs)
            i,j = _la_sites(mod1(job,pairs))
            @inbounds for e in 1:ne
                x[e] = _modular_width(n,p,i,j,e,k)
            end
            fill!(view(x,ne+1:count),0.)
            forward*x
            x .*= kernel
            backward*x
            @inbounds for row in 1:span
                e = row-pad
                h = x[e>0 ? e : count+e]
                w = 1<=e<=ne ? _modular_width(n,p,i,j,e,k) : 0.
                if i==j
                    S[i,i,row,k] = complex(real(h),-.5real(w))
                else
                    # Эрмитовой является только дисперсионная часть.
                    S[i,j,row,k] = h-.5im*w
                    S[j,i,row,k] = conj(h+.5im*w)
                end
            end
        end
    end
    all(isfinite,S) || throw(ArgumentError("неконечная причинная самоэнергия"))
    return S
end

# Для линейного отклика вариации n,p могут иметь оба знака. Эрмитовость,
# размерности, бюджет и сама причинная карта при этом остаются прежними.
function _modular_sigma(n,p;pad=0,workers=1,max_bytes=typemax(Int),check_positive::Bool=true,
        phase::Float64=0.)
    plan = _modular_sigma_plan(n,p,pad,workers,max_bytes)
    _modular_occupation(plan,n)
    _modular_occupation(plan,p)
    if check_positive
        minimum(_field_positivity((n,p),workers))>=-1e-10 ||
            throw(ArgumentError("отрицательная инжекция причинной самоэнергии"))
    end
    return _modular_sigma_fft(n,p,plan,phase)
end

"""
    linked_modular_sigma(n,p; pad=0, workers=1, max_bytes=typemax(Int))

Причинная Σᴿ на центрах равномерных ячеек в E₀. Входные эрмитовы
положительно полуопределённые инжекции имеют размер (z,z,ne,nk).
Ширина Γ=n+p постоянна на ячейке и равна нулю вне полосы. Результат
размера (z,z,ne+2pad,nk) включает по `pad` наружных центров с каждой
стороны. Там сохраняется эрмитова дисперсия. Внутри окна к главному
значению прибавляется −iΓ/2. Статическая поправка и η равны нулю.

`max_bytes` ограничивает основные массивы результата и линейной свёртки.
Входы, память библиотечных планов и рабочие буферы LAPACK учитывайте
отдельно. Число работников ограничено размером пула потоков Julia.
"""
function linked_modular_sigma(n,p;pad=0,workers=1,max_bytes=typemax(Int))
    return _modular_sigma(n,p;pad,workers,max_bytes,check_positive=true)
end
