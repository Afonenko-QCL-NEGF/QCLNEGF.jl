# Корень Пуассона при заданной Γ. Каждая оценка заново решает прямое
# уравнение для μ на всей площади. Экстраполируется только потенциал U.
const _AREA_POTENTIAL_TOL=1e-10
const _AREA_POTENTIAL_CALLS=20

_area_potential_error(row)=max(row.rP,abs(row.mean),row.delta_U)

# Столбцы — разности фактически посещённых состояний и их невязок.
# Нормальные уравнения ухудшили бы разделение почти вырожденных мод.
function _area_potential_vector(rows,start)
    j=length(rows)
    indices=max(start,j-5):j-1
    isempty(indices) && return nothing
    Y=reduce(hcat,[rows[i+1].D-rows[i].D for i in indices])
    S=reduce(hcat,[rows[i+1].U-rows[i].U for i in indices])
    all(isfinite,Y) && all(isfinite,S) || return nothing
    F=try
        svd(Y)
    catch e
        e isa LinearAlgebra.LAPACKException && e.info>0 || rethrow()
        return nothing
    end
    cutoff=sqrt(eps(Float64))*first(F.S)
    rank=count(>(cutoff),F.S)
    rank>0 || return nothing
    (;U,D)=last(rows)
    c=F.V[:,1:rank]*((F.U[:,1:rank]'*D)./F.S[1:rank])
    step=D-(S+Y)*c
    bound=4norm(D)
    size_step=norm(step)
    isfinite(bound) && bound>0 && isfinite(size_step) && size_step>0 || return nothing
    factor=size_step>bound ? bound/size_step : 1.
    trial=U+factor*step
    all(isfinite,trial) && trial!=U || return nothing
    return (;U=trial,move="vector",rank,factor)
end

# Прежняя секущая для скалярной колебательной моды с наклоном λ
# даёт долю прямой поправки 1/(1−λ). Сохраняем её первую пробу.
function _area_potential_scalar(row,previous)
    y=row.D-previous.D
    d=dot(y,y)
    d>0 || return 1.
    factor=-dot(row.U-previous.U,y)/d
    return isfinite(factor) ? clamp(factor,.05,1.) : 1.
end

function _area_potential_root(evaluate,U)
    U isa AbstractVector{<:Real} && !isempty(U) && all(isfinite,U) ||
        throw(ArgumentError("неверный начальный потенциал"))
    rows=NamedTuple[]
    scalar=vector=false
    start=1
    move,rank,factor="initial",0,1.
    for j in 1:_AREA_POTENTIAL_CALLS
        (;mu,profile,next,G)=evaluate(U)
        next isa AbstractVector && profile isa AbstractVector &&
            axes(next)==axes(profile)==axes(U) || throw(DimensionMismatch("ответ Пуассона"))
        D=next-U
        all(isfinite,D) && all(isfinite,profile) && isfinite(mu) &&
            isfinite(G.r_P) && G.r_P>=0 && isfinite(G.mean) &&
            isfinite(G.delta_U) && G.delta_U>=0 ||
            throw(ArgumentError("неверная оценка корня потенциала"))
        row=(;j,U=copy(U),D,profile=copy(profile),mu,rP=G.r_P,G.mean,G.delta_U,move,rank,factor)
        push!(rows,row)
        error_now=_area_potential_error(row)
        if error_now<=_AREA_POTENTIAL_TOL
            result=(;U,mu,profile,roots=j)
            any(r->r.move=="vector",rows) && return (;result...,potential_trace=rows)
            factors=Float64[r.factor for r in rows[2:end]]
            return all(isone,factors) ? result : (;result...,potential_factors=factors)
        end
        j==_AREA_POTENTIAL_CALLS && break
        move,rank,factor="direct",0,1.
        if j>1
            previous=rows[j-1]
            old=_area_potential_error(previous)
            if !vector
                first_scalar=!scalar && dot(D,previous.D)<-.5dot(previous.D,previous.D)
                scalar |= first_scalar
                # Сравниваем измеренное сжатие полной невязки с нужным
                # на оставшихся вызовах. Рост и застой тоже видны здесь.
                required=(_AREA_POTENTIAL_TOL/error_now)^(1/(_AREA_POTENTIAL_CALLS-j))
                vector=!first_scalar && error_now/old>required
            end
            if row.move=="vector" && error_now>old
                # Неудачная экстраполяция уже потратила один вызов.
                # Начинаем новое окно с прямого хода из текущего U.
                start=j
            elseif vector
                proposal=_area_potential_vector(rows,start)
                if !isnothing(proposal)
                    (;U,move,rank,factor)=proposal
                    continue
                end
            elseif scalar
                factor=_area_potential_scalar(row,previous)
                isone(factor) || (move="scalar")
            end
        end
        U=isone(factor) ? next : U+factor*D
    end
    error("при заданной Γ не сошёлся потенциал на общей квадратуре")
end

# Одна и та же история у результата, записи внешнего корня Γ и его
# повторного измерения с наблюдателем. Прямой ход не добавляет полей.
function _area_potential_report(result,root)
    hasproperty(root,:potential_trace) && return (;result...,root.potential_trace)
    hasproperty(root,:potential_factors) && return (;result...,root.potential_factors)
    return result
end
