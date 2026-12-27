# Общий контракт оси электрона и всех каналов рассеяния. Ровно в
# средней фазе требуется исходное значение, включая оба конца окна.
function _modular_offgrid_check(old,step,s::Int,en)
    s>=3 && isodd(s) || throw(ArgumentError("нужно нечётное число подъячеек от трёх"))
    n = length(old)
    old isa AbstractVector{<:Real} && n>=2 && 0<step<Inf && s<=typemax(Int)÷n ||
        throw(ArgumentError("неверная исходная сетка или переполнение размера"))
    en isa AbstractVector{<:Real} && length(en)==n*s ||
        throw(DimensionMismatch("ожидалось $(n*s) центров энергетических подъячеек"))
    Base.require_one_based_indexing(old,en)
    axis = en isa Vector{Float64} ? en : collect(Float64,en)
    delta = step/s
    half = s÷2
    scale = max(abs(first(old)),abs(last(old)),step)
    0<delta<Inf && isfinite(scale) || throw(ArgumentError("непредставимый шаг подъячеек"))
    tol = 128eps(Float64)*scale
    phase_tol = min(tol/4,delta/8)
    for e in 1:n
        v = old[e]
        isfinite(v) && (e==1 || (v>old[e-1] && abs(v-old[e-1]-step)<=tol)) ||
            throw(ArgumentError("нарушена равномерность исходной оси энергии"))
        centre = (e-1)*s+half+1
        axis[centre]==v || throw(ArgumentError("изменился исходный центр энергии $e"))
        for j in -half:half
            i = centre+j
            a = axis[i]
            isfinite(a) && abs(a-(v+j*delta))<=phase_tol &&
                (i==1 || (a>axis[i-1] && abs(a-axis[i-1]-delta)<=tol)) ||
                throw(ArgumentError("нарушен подцентр энергии $i"))
        end
    end
    return axis
end

"""
    _modular_offgrid_line(line, s::Int, en)

Разбить каждую ячейку на s равных частей с сохранением исходного центра.
Шаг в E₀ делится на s. Подписанный перенос, число классов и внешняя
кайма в индексах умножаются на s. Длины физических цепей, рамы и
число одновременно обрабатываемых классов остаются прежними.

Возвращает линию для linked_modular_green. Ей передают обе инжекции
на уточнённой оси и готовую Σ с запасом s·pad с обеих сторон.
Входной вектор Float64 при нулевой кайме, рамы и счётчики длин общие
и используются только для чтения. Хранение старого решения, входов
и дисперсии учитывается вне бюджета электронной линии.
"""
function _modular_offgrid_line(line,s::Int,en)
    (;N,M,nz,nk,d,h,slots,z,margin,counts,backend,spaces,max_bytes) = line
    s>=3 && isodd(s) && 2<=N<=M==length(z) && margin>=0 && M==N+2big(margin) &&
        s<=typemax(Int)÷M && nz>=2 && nk>=1 && h>=1 && -N<line.shift<N &&
        d==(iszero(line.shift) ? M : abs(line.shift)) && 0<slots<=big(d)*nk &&
        counts==unique([fld(M,d),cld(M,d)]) && length(spaces)==length(counts) &&
        backend in (:band,:direct) && line.voltage==line.step*line.shift ||
        throw(ArgumentError("неверная исходная линия, число фаз или размер оси"))
    # Проверяем до преобразования en и выделений в штатном планировщике.
    # Добавились лишь выходные срезы. Каждой прежней длине класса
    # соответствуют те же буферы одной цепи и тот же предел потоков.
    extra = big(s-1)*M*(48big(nz)^2*nk+8big(nk)*(4big(nz)+7)+32)
    required = big(line.required_bytes)+extra
    0<line.required_bytes && required<=min(max_bytes,typemax(Int)) ||
        throw(ArgumentError("линия подъячеек требует $required байт при бюджете $max_bytes"))
    (;modes,phases,nested,tails) = first(spaces).plan
    for (space,c) in zip(spaces,counts)
        p = space.plan
        space.nz==p.nz==nz && p.nk==nk && size(space.geometry.diagonal)==(nz,nk) &&
            space.periods==p.periods==c+2big(h) &&
            space.offsets==(-fld(c,2)-h:cld(c,2)-1+h) &&
            (p.modes,p.phases,p.nested,p.tails)==(modes,phases,nested,tails) &&
            (backend===:band ? hasproperty(space,:metric) : hasproperty(space,:W)) ||
            throw(ArgumentError("изменились рама или торцы исходного класса"))
    end
    axis = _modular_offgrid_check(view(z,margin+1:margin+N),line.step,s,en)
    # Индекс r исходного класса заменяется s индексами (r−1)s+j.
    # Порядок фаз j один и тот же и при движении по энергиям справа налево.
    dims = (;diagonal=first(spaces).geometry.diagonal,periods=2h+1)
    layout,_ = _modular_line_layout(dims,axis,line.step/s,s*line.shift;
        modes,phases,nested,tails,backend,margin=s*margin,workers=slots,max_bytes)
    layout.counts==counts && layout.d==s*d && layout.slots==slots &&
        layout.required_bytes==required && isapprox(layout.voltage,line.voltage;rtol=8eps(Float64)) ||
        throw(ArgumentError("изменилась структура, память или падение энергии общей цепи"))
    if margin>0
        # Внешние измеряемые ячейки тоже имеют точные родительские
        # центры. Не восстанавливаем их повторным вычитанием от края.
        axis = layout.z
        for e in 1:margin,i in (e,M+1-e),j in 1:s
            axis[(i-1)*s+j] = z[i]+(j-1-s÷2)*layout.step
        end
        _modular_offgrid_check(z,line.step,s,axis)
    end
    return (;layout...,z=axis,counts,spaces)
end
