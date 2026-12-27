# Дополнительная память на одно кольцо. periods — наибольшее число
# физических периодов вместе с обоими запасами, d — число классов.
# Хранение итогов других колец и самих входов учитывает вызывающий код.
function _modular_radial_inertia_bytes(nz,modes,periods,d,max_rank)
    nz>=2 && 0<=modes<=nz && periods>=3 && d>=1 && max_rank>=0 ||
        throw(ArgumentError("неверные размеры проверки инерции"))
    z,p = big(nz),big(periods)
    # S,B,C для одного класса, трёхдиагональные H для двух длин,
    # временные блоки, спектральное разложение и проверка знака Γ.
    blocks = sizeof(ComplexF64)*(3z^2*p+8z*p+32z^2+256z)
    dense = big(0)
    if modes>0
        # Короткий класс может пройти ограничение при отказе длинного.
        eligible = p*modes<=max_rank ? p : p-1
        if eligible>=3 && eligible*modes<=max_rank
            dense = _modular_radial_pole_bytes(nz,modes,eligible,0)
        end
    end
    return 64big(d)+max(blocks,dense)
end

# Те же проверки входной диагонали, что при замене узлов в
# _modular_radial_line, без выделения ещё одной матрицы на nk колец.
function _modular_inertia_measure(radial,diagonal,nz,nk)
    (;faces,nodes,weights,base,slope) = radial
    Base.require_one_based_indexing(faces,nodes,weights,base,slope,diagonal)
    length(faces)==nk+1 && length(nodes)==length(weights)==nk>=2 &&
        length(base)==length(slope)==nz && size(diagonal)==(nz,nk) ||
        throw(DimensionMismatch("оси радиальных коэффициентов БДД"))
    iszero(first(faces)) && all(isfinite,faces) && all(isfinite,base) &&
        all(v->isfinite(v) && v>0,slope) && all(isfinite,diagonal) ||
        throw(ArgumentError("неверные коэффициенты или грани кольца"))
    tol = 128eps(Float64)
    htol = tol*max(1.,maximum(abs,diagonal))
    ttol = tol*max(1.,last(faces))
    for k in 1:nk
        lo,hi,r,w = faces[k],faces[k+1],nodes[k],weights[k]
        t = r^2
        0<=lo<hi && 0<w<Inf && abs(hi-lo-4π*w)<=tol*hi &&
            0<=r<Inf && (k==1 || r>nodes[k-1]) && lo-ttol<=t<=hi+ttol ||
            throw(ArgumentError("изменились грани или мера кольца $k"))
        for i in 1:nz
            abs(diagonal[i,k]-(base[i]+t*slope[i]))<=htol ||
                throw(ArgumentError("диагональ БДД расходится с H(0)+tD"))
        end
    end
    return nothing
end

# Аргументы проверяются до выбора между плотной и блочной схемами.
# Пропущенный по рангу класс Ванье также обязан иметь согласованные
# источники и правильные физические торцы.
function _modular_radial_inertia_input(q,x,sigma,k,max_rank)
    (;line,pad,radial) = q
    (;nz,nk,N,M,shift,d,h,counts,spaces,margin,step,z,backend) = line
    k isa Int && 1<=k<=nk && max_rank>=0 ||
        throw(ArgumentError("неверный индекс кольца или допустимый ранг"))
    pad isa Int && pad>=0 && sigma isa AbstractArray{ComplexF64,4} &&
        size(sigma)==(nz,nz,big(N)+2big(pad),nk) &&
        all(a->a isa AbstractArray{ComplexF64,4} && size(a)==(nz,nz,N,nk),(x.n,x.p)) &&
        x.U isa AbstractVector{<:Real} && length(x.U)==nz ||
        throw(DimensionMismatch("оси Σ, n,p и U радиального пучка"))
    Base.require_one_based_indexing(sigma,x.n,x.p,x.U,z)
    2<=N<=M==length(z) && margin>=0 && M==N+2big(margin) && h>=1 &&
        -N<shift<N && d==(iszero(shift) ? M : abs(shift)) &&
        length(spaces)==length(counts) && counts==unique([fld(M,d),cld(M,d)]) &&
        backend in (:band,:direct) && z isa AbstractVector{<:Real} && all(isfinite,z) &&
        0<step<Inf && line.voltage==step*shift && isfinite(line.voltage) && all(isfinite,x.U) ||
        throw(ArgumentError("несогласованные полевые классы, потенциал или шаг энергии"))
    tol = 128eps(Float64)*max(step,maximum(abs,z))
    all(j->z[j]>z[j-1] && abs(z[j]-z[j-1]-step)<=tol,2:M) ||
        throw(ArgumentError("изменился шаг внутри радиального класса"))
    iszero(pad) || pad==big(h)*abs(shift) ||
        throw(ArgumentError("внешняя полоса не совпадает с торцами"))
    if hasproperty(q,:dispersion)
        q.dispersion in (:causal,:truncated) &&
            pad==(q.dispersion===:causal ? big(h)*abs(shift) : 0) ||
            throw(ArgumentError("неверная внешняя полоса дисперсии"))
    end
    geometry = first(spaces).geometry
    _modular_inertia_measure(radial,geometry.diagonal,nz,nk)
    if hasproperty(q,:op)
        op = q.op
        op.nz==nz && op.ne==N && op.nk==nk && op.step==step &&
            (!hasproperty(op,:widths) || op.widths==geometry.widths) &&
            op.en==view(z,margin+1:margin+N) && op.radii==radial.nodes && op.wk==radial.weights ||
            throw(ArgumentError("различаются меры электронов и рассеяния"))
    end
    modes = first(spaces).plan.modes
    width = iszero(modes) ? nz : modes
    for (s,c) in zip(spaces,counts)
        p = s.plan
        s.nz==p.nz==nz && p.nk==nk && s.periods==p.periods==c+2big(h) &&
            s.offsets==(-fld(c,2)-h:cld(c,2)-1+h) && s.geometry==geometry &&
            s.geometry.base==radial.base && p.modes==modes && p.width==width &&
            p.rank==big(width)*s.periods &&
            (backend===:band ? hasproperty(s,:metric) : hasproperty(s,:W)) ||
            throw(ArgumentError("изменились рама, диагональ или торцы радиальной цепи"))
        iszero(modes) || continue
        identity = backend===:direct ? isone(s.W) :
            isone(s.kernel) && all(isone,s.metric.diag) && all(iszero,s.metric.lower) &&
            all(iszero,s.metric.upper)
        identity || throw(ArgumentError("изменена координатная рама БДД"))
    end
    need = _modular_radial_inertia_bytes(nz,modes,last(spaces).periods,d,max_rank)
    held = hasproperty(q,:storage) ? q.storage.required_bytes : 0
    held>=0 && need+held<=min(get(q,:max_bytes,line.max_bytes),typemax(Int)) ||
        throw(ArgumentError("для проверки инерции требуется дополнительно $need байт"))
    return modes
end

# При t=0 исчезает только поперечная энергия. Наклон поля, положение
# начала отсчёта, два торца и потенциал входят в общий открытый H.
function _modular_radial_inertia_hamiltonian(space,base,U,voltage)
    geometry = (;space.geometry...,diagonal=reshape(base,:,1))
    return _modular_open_hamiltonian((;space...,geometry),1,U,voltage)
end

function _modular_radial_inertia_bdd!(S,space,H0,energy,slope,lo,hi)
    # S — собственная копия Σ одного класса из _modular_class_sources.
    # Её можно заменить блоками E−H(0)−Σ. Вне этих блоков остаётся
    # ровно один элемент −hop на шов и его эрмитово сопряжение.
    ops = (;space.nz,H0,energy,Σ=S)
    for j in 1:space.periods
        A = _modular_coordinate_retarded(ops,j)
        copyto!(view(S,:,:,j),_modular_inertia_hermitian(A))
    end
    return linked_modular_inertia(S,slope,-space.geometry.hop,lo,hi)
end

"""
    _modular_radial_inertia(q,x,sigma,k;max_rank::Int)

Считать положительную инерцию эрмитовой части пучка на обеих гранях
кольца t=(k∥ L₀)². Результат идёт по исходным классам r=1,…,d.
Для каждого вызова заново учитываются U, полная Σᴿ на вещественной
фазе и оба общих торца. Во внешних периодах берётся дисперсия из pad.

Для БДД используются периодные блоки и один скаляр на шве при любой
длине. В Ванье ограничение плотного ранга применяется к каждому классу
отдельно. Признак `zero` относится к физическим блокам до проекции
и сохраняется даже при отказе по рангу. При нулевой ширине и
разрешённых границах разность инерций
считает вещественные корни с кратностями. При ненулевой ширине это
диагностика эрмитовой части, без гарантии полноты комплексных полюсов.
"""
function _modular_radial_inertia(q,x,sigma,k;max_rank::Int)
    modes = _modular_radial_inertia_input(q,x,sigma,k,max_rank)
    (;line,pad,radial) = q
    (;M,d,shift,voltage,counts,spaces,z) = line
    lo,hi = radial.faces[k],radial.faces[k+1]
    hamiltonians = if iszero(modes)
        map(s->_modular_radial_inertia_hamiltonian(s,radial.base,x.U,voltage),spaces)
    end
    return map(1:d) do r
        (;origin,centres) = _modular_class(M,shift,r)
        index = length(centres)-first(counts)+1
        space = spaces[index]
        S,B,C = _modular_class_sources(line,space,origin,k,sigma,x.n,x.p,pad)
        _modular_radial_sources_match(S,B,C) ||
            throw(ArgumentError("не согласованы Σ и обе инжекции кольца $k в классе $r"))
        # Проверяем до преобразования S и до проекции Ванье. Ненулевая
        # ширина может быть меньше разрешения вычитания A−A†.
        zero_width = iszero(B) && iszero(C) && all(ishermitian,eachslice(S;dims=3))
        if !iszero(modes) && space.plan.rank>max_rank
            return _modular_inertia_failure(:rank,zero_width)
        end
        # Конгруэнция сохраняет знак Γ. Вычитание вещественных связей H
        # и проекция могут исказить этот знак на малых ширинах.
        if !zero_width
            for block in eachslice(S;dims=3)
                ishermitian(block) && continue
                reason = _modular_inertia_causality(-block)
                reason===:ok || return _modular_inertia_failure(reason,zero_width)
            end
        end
        v = if iszero(modes)
            _modular_radial_inertia_bdd!(S,space,hamiltonians[index],z[origin],radial.slope,lo,hi)
        else
            A,D = _modular_radial_pencil(space,radial,x.U,voltage,z[origin],S)
            linked_modular_inertia(_modular_inertia_hermitian(A),D,lo,hi)
        end
        return (;v.reason,v.low,v.high,v.count,zero=zero_width)
    end
end
