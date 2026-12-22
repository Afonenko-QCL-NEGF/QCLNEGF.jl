# Границы заданы в t=(k L₀)². Единственный радиальный вес — Δt/(4π).
# Границу родителя нельзя пересекать даже при верной сумме площадей.
function _field_children(parent,faces)
    for a in (parent,faces)
        a isa AbstractVector{<:Real} && length(a)>=2 && iszero(first(a)) &&
            all(isfinite,a) && all(>(0),diff(a)) ||
            throw(ArgumentError("нужны возрастающие границы от нуля в k²"))
    end
    last(parent)==last(faces) && all(in(faces),parent) ||
        throw(ArgumentError("разбиение не покрывает родителей точно"))
    id = [searchsortedlast(parent,x) for x in faces[1:end-1]]
    wk = diff(Float64.(faces))./(4π)
    coarse = diff(Float64.(parent))./(4π)
    all(x->isfinite(x) && x>0,wk) || throw(ArgumentError("вырожденная площадь"))
    return (;id,wk,coarse)
end

function _field_radial_transfer(a,plan,fold)
    (;id,wk,coarse) = plan
    ndims(a)==4 && size(a,4)==(fold ? length(wk) : length(coarse)) ||
        throw(DimensionMismatch("ось радиусов источника"))
    all(isfinite,a) || throw(ArgumentError("неконечный источник"))
    fold || return a[:,:,:,id]
    b = zeros(eltype(a),size(a,1),size(a,2),size(a,3),length(coarse))
    @views for k in eachindex(wk)
        b[:,:,:,id[k]] .+= (wk[k]/coarse[id[k]]) .* a[:,:,:,k]
    end
    return b
end

"""
    linked_radial_sources(X, parent, faces; fold=false)

Передать интенсивные r,n,p,h между вложенными разбиениями по (k L₀)².
По умолчанию копирует родителя на каждый дочерний интервал. При
`fold=true` возвращает одно среднее по площади на каждого родителя.
На обеих сетках нужны одна рама, одинаковые энергии и порядок периодов.
Потенциал U копируется без изменения. Нулевые опоры и оператор рассеяния
должны быть заданы отдельно. Операция не решает задачу равновесия.
"""
function linked_radial_sources(X,parent,faces;fold::Bool=false)
    plan = _field_children(parent,faces)
    size(X.r)==size(X.n)==size(X.p)==size(X.h) && size(X.r,1)==size(X.r,2) ||
        throw(DimensionMismatch("размеры четырёх источников"))
    all(isfinite,X.U) || throw(ArgumentError("неконечный потенциал"))
    transfer(a) = _field_radial_transfer(a,plan,fold)
    return (;r=transfer(X.r),n=transfer(X.n),p=transfer(X.p),h=transfer(X.h),U=copy(X.U))
end

"""
    linked_radial_step(ctx, X, electrostatics, parent, faces; average=false, measure=nothing)

Диагностическая свободная подстановка на мелкой узловой мере. Вход X
уже задан на мелкой сетке. При `average=true` перед обращением обеих
линий усредняет только четыре источника по родителю и копирует обратно.
Использует те же узлы, площади, тепловые опоры и U. Возвращает `used`,
новый `fresh`, заряд, токи и невязки обычного шага. Перенос заселённостей
отключён, повторного решения нуля и физической приёмки нет.
"""
function linked_radial_step(ctx,X,electrostatics,parent,faces;average::Bool=false,measure=nothing)
    (;wk) = _field_children(parent,faces)
    g = electrostatics.grids
    tol = 64eps(Float64)*max(1.,last(faces))
    ctx.p.wk==ctx.op.wk==g.wᵏ && length(wk)==length(g.wᵏ) &&
        all(>(0),g.wᵏ) && maximum(abs,wk-g.wᵏ)<=tol/(4π) ||
        throw(ArgumentError("несогласованная площадь колец"))
    length(g.κ)==length(wk) && first(g.κ)>=0 && all(>(0),diff(g.κ)) &&
        all(k->faces[k]-tol<=g.κ[k]^2<=faces[k+1]+tol,eachindex(wk)) ||
        throw(ArgumentError("узел вне своего интервала"))
    _bdd_check_geometry(ctx.chain,g)
    _field_check_input(ctx,X)
    used = if average
        coarse = linked_radial_sources(X,parent,faces;fold=true)
        linked_radial_sources(coarse,parent,faces)
    else
        X
    end
    y = _field_map(ctx,used,electrostatics;fit=false,audit=false,measure)
    return (;y...,radial=(;average,faces=copy(faces),parent=copy(parent)),
        physical_validation=:pending)
end
