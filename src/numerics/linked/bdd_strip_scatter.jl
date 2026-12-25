# Прямой путь применяет специализированный сдвиг по 64 вещественных
# числа, когда каждая часть содержит целое число таких блоков.
function _bdd_strip_aligned(rule)
    step=_field_radial_tile(rule.length,rule.pad)
    return step<rule.length && iszero(rule.length%32) && iszero(step%32)
end

function _bdd_workrows(rule,tile)
    _bdd_strip_aligned(rule) || return tile
    # Наибольшее возможное смещение начала равно 32−gcd(tile,32).
    # Если окно с запасом шире прямого, разбиваем его внутри прохода.
    return min(_field_radial_tile(rule.length,rule.pad),32cld(tile+32-gcd(tile,32),32))
end

function _bdd_strip_plan(plan,rows,height)
    function cut(a)
        _,k,l=size(a)
        return reshape(view(vec(a),1:height*k*l),height,k,l)
    end
    return (;plan...,plus=view(plan.plus,rows,:),work=cut(plan.work),odd=cut(plan.odd))
end

# Смещение внутри блока определяется глобальным номером энергии.
# Заполняем нулями только рабочую область свёртки, после подъёма на
# координаты. Для m выходных строк читаются только m+2pad настоящих
# строк. Дополнительные строки исключены перед обратной проекцией.
function _bdd_scatter_rows!(out,plan,op,rule,G,kind,workers,rows)
    if get(op,:reduced,false)
        _bdd_scatter_rows!(view(out,:,:,:,1:1),_single_plan(plan,op),_single_op(op),
            rule,_radial_sum(G,op.wk),kind,workers,rows)
        return _replicate_radial!(out)
    end
    pad=rule.pad
    limit=size(plan.work,1)-2pad
    size(G,3)==length(rows)+2pad && size(out,3)==length(rows) && kind in (:n,:p) ||
        throw(ArgumentError("неверная длина входа полосы"))
    i=first(rows)
    while i<=last(rows)
        head=(i-1)%32
        m=min(limit-head,last(rows)-i+1)
        m>0 || throw(ArgumentError("неполный рабочий блок свёртки"))
        height=32cld(head+m,32)+2pad
        active=_bdd_strip_plan(plan,i:i+m-1,height)
        offset=i-first(rows)
        x=view(G,:,:,offset+1:offset+m+2pad,:)
        dest=view(out,:,:,offset+1:offset+m,:)
        Y=active.work
        data=view(Y,head+1:head+m+2pad,:,:)
        fill!(view(Y,1:head,:,:),0.)
        fill!(view(Y,head+m+2pad+1:height,:,:),0.)
        _field_lift!(active,x,data,false,workers)
        _field_shift!(active,kind===:n ? 1 : -1,workers)
        _field_lower!(dest,(;active...,work=data),op,x,false,workers)
        i+=m
    end
    all(isfinite,out) || error("нечисловая свёртка в полосе")
    return out
end

function _bdd_scatter_rows(plan,op,rule,G,kind,workers,rows)
    if !_bdd_strip_aligned(rule)
        active=_bdd_strip_plan(plan,rows,length(rows)+2rule.pad)
        return _field_scatter(active,op,G,nothing,kind,workers)
    end
    out=Array{ComplexF64}(undef,size(G,1),size(G,2),length(rows),size(G,4))
    return _bdd_scatter_rows!(out,plan,op,rule,G,kind,workers,rows)
end

function _bdd_transfer_scatter(plan,op,rule,G,kind,workers,tile)
    _bdd_strip_aligned(rule) || return _field_scatter(plan,op,G,nothing,kind,workers)
    out=similar(G,size(G,1),size(G,2),rule.length,size(G,4))
    for i in 1:tile:rule.length
        rows=i:min(i+tile-1,rule.length)
        x=view(G,:,:,i:last(rows)+2rule.pad,:)
        _bdd_scatter_rows!(view(out,:,:,rows,:),plan,op,rule,x,kind,workers,rows)
    end
    return out
end
