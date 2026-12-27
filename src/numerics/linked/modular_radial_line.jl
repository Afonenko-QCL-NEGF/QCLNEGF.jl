"""
    _modular_radial_line(q, nodes::Vector{Float64})

Взять по одному значению t = (k∥ L₀)² на каждом исходном кольце.
В `nodes` и `q.radial.faces` записаны t, в `q.op.radii` — радиусы √t.
Кольца замкнуты с обеих сторон для односторонних проверок у границы.

На входе всегда исходная задача. Меняется только поперечная энергия
в физических координатах. Новая линия для `linked_modular_green` использует
те же рамы, торцы и классы энергий. Источники и веса остаются привязаны
к исходным кольцам. Одна дополнительная диагональ на все длины класса
занимает `8*nz*nk` байт. Общие массивы обеих линий доступны только для чтения.
"""
function _modular_radial_line(q,nodes::Vector{Float64})
    (;op,line) = q
    (;nz,nk,radii,wk) = op
    hasproperty(q,:radial) || throw(ArgumentError("нужны радиальные коэффициенты БДД"))
    radial = q.radial
    (;faces,base,slope) = radial
    length(nodes)==length(radii)==length(wk)==line.nk==nk>=2 &&
        length(faces)==nk+1 && length(base)==length(slope)==line.nz==nz>=2 ||
        throw(DimensionMismatch("нужен один узел t на каждое кольцо исходной БДД"))
    Base.require_one_based_indexing(faces,base,slope,radii,wk)
    required = big(q.storage.required_bytes)+8big(nz)*nk
    0<q.storage.required_bytes && required<=min(q.max_bytes,typemax(Int)) ||
        throw(ArgumentError("для линии с новым радиусом требуется $required байт"))
    line.backend in (:band,:direct) && 1<=length(line.spaces)==length(line.counts)<=2 ||
        throw(ArgumentError("неверные классы энергий радиальной линии"))
    geometry = first(line.spaces).geometry
    old = geometry.diagonal
    size(old)==(nz,nk) && all(s->s.geometry==geometry,line.spaces) &&
        base==geometry.base && geometry.widths==op.widths &&
        radial.nodes==radii && radial.weights==wk ||
        throw(ArgumentError("исходная БДД и мера рассеяния не согласованы"))
    iszero(first(faces)) && all(isfinite,faces) && all(isfinite,base) &&
        all(v->isfinite(v) && v>0,slope) && all(isfinite,old) ||
        throw(ArgumentError("неверные грани, диагональ или поперечная масса БДД"))

    # Тот же допуск на H(κ), что в _bdd_radial_geometry. Проверяем
    # старые столбцы до их замены, в том числе в повторном вызове.
    tol = 128eps(Float64)
    htol = tol*max(1.,maximum(abs,old))
    ttol = tol*max(1.,last(faces))
    diagonal = Matrix{Float64}(undef,nz,nk)
    for k in 1:nk
        lo,hi = faces[k],faces[k+1]
        r,t = radii[k],nodes[k]
        source = r^2
        0<=lo<hi && 0<wk[k]<Inf && abs(hi-lo-4π*wk[k])<=tol*hi &&
            0<=r<Inf && (k==1 || r>radii[k-1]) && lo-ttol<=source<=hi+ttol ||
            throw(ArgumentError("изменились грани или мера кольца $k"))
        # Крайний исходный радиус может отличаться от грани,
        # восстановленной накоплением весов, на ошибку округления.
        original = t==source
        original || lo<=t<=hi || throw(ArgumentError("узел t вышел из кольца $k"))
        for i in 1:nz
            abs(old[i,k]-(base[i]+source*slope[i]))<=htol ||
                throw(ArgumentError("диагональ исходной линии не соответствует кольцу $k"))
            # В linked_bdd_chain сначала умножается C на κ², затем на
            # обратную массу. Не меняем округление в исходных столбцах.
            value = original ? old[i,k] : base[i]+t*slope[i]
            isfinite(value) || throw(ArgumentError("переполнение диагонали БДД"))
            diagonal[i,k] = value
        end
    end
    spaces = map(line.spaces) do s
        return (;s...,geometry=(;s.geometry...,diagonal))
    end
    return (;line...,spaces)
end
