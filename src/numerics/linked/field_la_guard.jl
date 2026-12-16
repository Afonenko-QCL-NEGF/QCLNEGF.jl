export field_la_storage, field_la_workspace

# Кинетическая LA без равновесной связи между L и U.
# Для L коэффициенты при E∓mΔ равны aₘ и eₘ, для U меняются местами.
# После умножения входа на exp(±(E−E₀)/(2kT)) оба коэффициента равны
# √(aₘ eₘ). На выходе убираем масштаб. Мера по кольцам уже входит
# в действие общего ядра. Контроль по двум покрытиям не заменяет прямую
# сумму на первом, каждом audit_period и запрошенном итоговом вызове.

# Порог обнаружения выхода, неразрешимого на фоне ошибки свёртки.
# Оба покрытия и оба независимых сигнала считаются отдельно. Внешний
# множитель имеет единицы отношения результата к входной матрице.
function _field_la_bounds(la)
    nk=length(la.weights_k)
    # Для A ↦ Q† (C .* (Q A Q†)) Q верхняя оценка в норме Фробениуса
    # равна ||Q||₂⁴ max |C|. Коэффициенты ниже для симметризованного ядра.
    frame=opnorm(real(la.frame))^4
    factors=zeros(nk,nk)
    for k=1:nk,l=1:nk
        value=0.
        for j in eachindex(la.emission)
            c=maximum(abs,view(la.covariance,:,:,j,_la_pair(k,l)))
            value+=2sqrt(la.emission[j])*sqrt(la.absorption[j])*c
        end
        factors[k,l]=value*frame*abs(la.weights_k[l])
    end
    all(isfinite,factors) || throw(ArgumentError("nonfinite field bound"))
    return factors
end
function _field_la_limits!(b,green)
    (;ne,nk,d,blocks,nfft,M,width,scale)=b.g.cache
    (;amplitude,factors,uncertain,localmax)=b
    for l=1:nk,e=1:ne,c=1:2
        # Предварительная оценка без квадратов малых компонент.
        amplitude[c,e,l]=sqrt(2d)*maximum(abs,view(green,:,c,e,l))
    end
    fill!(uncertain,0.)
    for offset in (0,width÷2),i=0:blocks-1
        shift=i*width-M-offset
        start=max(1,1-shift)
        stop=min(nfft,ne-shift)
        stop>=start || continue
        for c=1:2
            for l=1:nk
                m=0.
                for t=start:stop
                    m=max(m,amplitude[c,shift+t,l]*scale[t,c])
                end
                localmax[l]=m
            end
            for k=1:nk
                y=0.
                for l=1:nk
                    y+=factors[k,l]*localmax[l]
                end
                for t=max(start,M+1):min(stop,nfft-M)
                    limit=64eps(Float64)*nfft*y*scale[t,3-c]
                    row=shift+t
                    uncertain[c,row,k]=max(uncertain[c,row,k],limit)
                end
            end
        end
    end
    return uncertain
end
@inline _field_la_small(x,::Nothing,c,e,k)=false
@inline _field_la_small(x,limit,c,e,k)=x<=limit[c,e,k] || !isfinite(limit[c,e,k])

# Защита для поля. Вторая компонента входа независима от первой.
mutable struct _FieldLAWorkspace{G,V}
    g::G
    fixed::V
    factors::Matrix{Float64}
    amplitude::Array{Float64,3}
    uncertain::Array{Float64,3}
    localmax::Vector{Float64}
    bytes::Int
    calls::Int
    audits::Int
    disabled::Bool
    last::NamedTuple
end
_field_la_data(la)=(la.covariance,la.weights_k,la.energy,la.emission,la.absorption,la.frame)
function _field_la_storage(p,nfft)
    la=p.v.la
    la isa InelasticLA && all(isreal,la.frame) || throw(ArgumentError("real Q required"))
    slots=min(la.workers,Threads.nthreads(:default),p.ne)
    s=la_guard_storage(p.nz,p.r,p.nk,p.ne,length(la.emission)-1,slots;nfft)
    bytes=sum(sizeof,_field_la_data(la))
    extra=8*(4big(p.ne)*p.nk+big(p.nk)^2+p.nk)
    return (;s...,fixed=bytes,total=bytes+s.peak+extra,local_limit=extra)
end
# Рабочее место одного последовательного потребителя, внутренние исполнители принадлежат плану.
# _guarded_la_plan проверяет размеры и дополняет обе стороны на M узлов.
function _field_la_workspace(p;max_bytes::Integer,nfft=nothing,audit_period::Int=24)
    la=p.v.la
    st=_field_la_storage(p,nfft)
    st.total<=min(typemax(Int),max_bytes) || throw(ArgumentError("field LA budget"))
    all(isfinite,la.covariance) && all(isfinite,la.weights_k) &&
        all(i->isapprox(la.emission[i],la.absorption[i]*exp((i-1)*la.step/la.kT);
                         rtol=64eps(Float64),atol=0.),eachindex(la.emission)) ||
        throw(ArgumentError("asymmetric phonon kernel"))
    g=_guarded_la_plan(p;nfft,max_bytes=st.peak,audit_period)
    return _FieldLAWorkspace(g,map(copy,_field_la_data(la)),_field_la_bounds(la),
        zeros(2,p.ne,p.nk),zeros(2,p.ne,p.nk),zeros(p.nk),Int(st.total),0,0,false,(;mode=:none))
end
# Избегаем квадрата крайне малой величины до нормирования.
@inline function _field_la_difference(x,y,w,e,k,c)
    scale=0.
    @inbounds @simd for i in eachindex(w)
        scale=max(scale,abs(y[i,c,e,k]))
    end
    if iszero(scale)
        return all(iszero,view(x,:,c,e,k)) ? (0.,0.) : (Inf,0.)
    end
    num=den=0.
    @inbounds @simd for i in eachindex(w)
        a=(x[i,c,e,k]-y[i,c,e,k])/scale
        b=y[i,c,e,k]/scale
        num+=w[i]*abs2(a)
        den+=w[i]*abs2(b)
    end
    return (sqrt(num/den),scale)
end
function _field_la_inspect!(g,out,threshold,uncertain)
    (;ne,nk,workers)=g.cache
    maxima=zeros(workers)
    N._production_worker_ranges!(ne*nk,workers;nested=true) do slot,lo,hi
        worst=0.
        for j in lo:hi
            e,k=mod1(j,ne),cld(j,ne)
            x,a=_field_la_difference(out,g.other,g.weights,e,k,1)
            y,b=_field_la_difference(out,g.other,g.weights,e,k,2)
            d=max(x,y)
            g.flags[e,k]=!isfinite(d) || d>threshold || _field_la_small(a,uncertain,1,e,k) || _field_la_small(b,uncertain,2,e,k)
            worst=max(worst,d)
        end
        maxima[slot]=worst
    end
    return (;worst=maximum(maxima),suspect=count(g.flags))
end
function (b::_FieldLAWorkspace)(out,green,la;workers,freeze=false)
    g=b.g
    la===g.la && workers>=g.cache.workers &&
        all(isequal(a,f) for (a,f) in zip(_field_la_data(la),b.fixed)) || throw(ArgumentError("stale LA plan"))
    Base.require_one_based_indexing(out,green)
    size(out)==size(green)==size(g.other) || throw(DimensionMismatch("invalid field arrays"))
    !Base.mightalias(out,green) && !Base.mightalias(out,g.other) && !Base.mightalias(green,g.other) ||
        throw(ArgumentError("field alias"))
    all(isfinite,green) || throw(ArgumentError("nonfinite field input"))
    b.calls+=1
    if b.disabled
        _guarded_la_direct!(out,green,g,nothing)
        b.last=(;mode=:direct,suspect=0,repaired=0,raw=0.,audit=0.)
        return out
    end
    _guarded_la_fft!(out,green,g,nothing,0)
    _guarded_la_fft!(g.other,green,g,nothing,g.cache.width÷2)
    all(isfinite,out) && all(isfinite,g.other) || error("nonfinite transform")
    # Только сигнал для контрольного пересчёта. Нулевые значения не навязываются.
    low=_field_la_limits!(b,green)
    dual=_field_la_inspect!(g,out,_LA_GUARD_TRIGGER,low)
    fixed=dual.suspect==0 ? 0 : _guarded_la_repair!(out,green,g,nothing)
    all(isfinite,out) || error("nonfinite repair")
    mode=:fft
    audit=0.
    if b.calls==1 || b.calls%g.audit_period==0 || freeze || !isfinite(dual.worst)
        _guarded_la_direct!(g.other,green,g,nothing)
        score=_field_la_inspect!(g,out,_LA_GUARD_LIMIT,nothing)
        audit=score.worst
        b.audits+=1
        b.disabled=score.suspect>0
        mode=freeze ? :freeze : :audit
        copyto!(out,g.other)
    end
    b.last=(;mode,suspect=dual.suspect,repaired=fixed,raw=dual.worst,audit)
    return out
end

# Отдельный вход для сверки с прямой суммой на одних и тех же L и U.
function _field_kinetics!(dest::AbstractArray{Float64,5},occ::AbstractArray{Float64,4},
        p::LinkedProblem,plan::LinkedKineticPlan,workspace::_FieldLAWorkspace;
        workers::Int=Threads.nthreads(:default),freeze::Bool=false)
    workspace.g.la===p.v.la || throw(ArgumentError("field LA differs from plan"))
    function acoustic!(out,green,la;workers)
        return workspace(out,green,la;workers,freeze)
    end
    return _apply_kinetics!(dest,occ,p,plan,acoustic!,workers)
end

"""
    field_la_storage(p; nfft=nothing)

Для вещественного базиса и неупругой LA оценить дополнительную память в байтах.
`total` включает основные массивы из [`la_guard_storage`](@ref), копию данных LA
и локальные оценки ошибки. Входы, выходы, исходный план кинетики и накладные
расходы библиотек в оценку не входят.
"""
field_la_storage(p::LinkedProblem; nfft=nothing) = _field_la_storage(p,nfft)

"""
    field_la_workspace(p; max_bytes, nfft=nothing, audit_period=24)

Создать буферы для [`scatter_linked_kinetics!`](@ref) с локальной БПФ для двух
независимых компонент LA. Задайте предел дополнительных байт по
[`field_la_storage`](@ref) и интервал прямой проверки от 1 до 24 вызовов.
Один комплект буферов обслуживает последовательные вызовы с неизменной LA.
Внутри вызова нужны как минимум столько исполнителей, сколько использует LA
с учётом доступных потоков Julia и числа энергий.

При расхождении двух покрытий свыше 5·10⁻¹³ или слабом сигнале пересчитываются
отдельные узлы. На первом, каждом контрольном и явно запрошенном итоговом
вызове возвращается прямая сумма. Относительная ошибка свыше 2·10⁻¹² при
сверке переводит все дальнейшие вызовы на прямую сумму. Для отчёта сохраните
`calls`, `audits`, `disabled` и `last` с режимом, числом подозрительных
и пересчитанных узлов и расхождениями до и после замены.
"""
field_la_workspace(p::LinkedProblem; max_bytes::Integer, nfft=nothing, audit_period::Int=24) =
    _field_la_workspace(p; max_bytes, nfft, audit_period)

function scatter_linked_kinetics!(dest::AbstractArray{Float64,5},occupation::AbstractArray{Float64,4},
        p::LinkedProblem,plan::LinkedKineticPlan,workspace::_FieldLAWorkspace;
        workers::Int=Threads.nthreads(:default),audit::Bool=false)
    return _field_kinetics!(dest,occupation,p,plan,workspace;workers,freeze=audit)
end
