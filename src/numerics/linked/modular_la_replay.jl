export linked_modular_la_replay

"""
    linked_modular_la_replay(p,scales,grids,step,raw,mean;cutoff,nangle,stride=1)

Восстановить веса, геометрические границы и нулевые пары оболочек LA
на исходных кольцах. Шаг оболочек `step` в E₀, сдвиг на электронной
сетке равен номеру оболочки, умноженному на `stride`. Прямое клеточное
ядро с равномерным угловым правилом. Обе ковариации до множителей Бозе.

Проверяются доступность хотя бы одного углового узла и свёртка
в одну группу. Погрешность интеграла по углу и по q_z так не измерить.
"""
function linked_modular_la_replay(p,scales,grids,step,raw,mean;
        cutoff,nangle::Int,stride::Int=1)
    axis = _la_parameters(p,scales,step,cutoff)
    nz,nk = length(grids.x),length(grids.κ)
    op = (;nz,nk,radii=grids.κ)
    wk = grids.wᵏ
    n = axis.shifts+1
    nz>=1 && nk>=2 && length(wk)==nk && nangle>0 && stride in (1,3,5) &&
        axis.shifts<=typemax(Int)÷stride && all(w->0<w<Inf,wk) &&
        all(k->0<=k<Inf,op.radii) && issorted(op.radii) &&
        size(raw)==(nz,1,n,_modular_pairs(nk)) && size(mean)==(nz,1,n,1) &&
        all(x->0<=x<Inf,raw) && all(x->0<=x<Inf,mean) ||
        throw(ArgumentError("неверные входы проверки диагональных ковариаций LA"))
    emission,absorption = _la_bose(axis)
    common = (;shifts=collect(0:stride:axis.shifts*stride),emission,absorption)
    grouped = (;common...,rings=_ModularRings(wk,1),covariance=mean)
    rings = (;common...,covariance=raw)
    opened = [iszero(view(mean,:,1,r,1)) ? 0 :
        count(j->iszero(view(raw,:,1,r,j)),axes(raw,4)) for r in 1:n]
    support = _modular_la_group_mask(op,grouped,rings,opened,axis)
    _modular_la_replay_angles(op,support,raw,axis,nangle)
    return (;axis.hv,support)
end

# Первая середина угловой сетки даёт минимум q. При касании
# крайней точки сечение по q_z имеет меру нуль. Как в _la_shell!,
# границы сравниваем в единицах q, до обратного умножения на hv.
function _modular_la_replay_angles(op,mask,raw,axis,nangle)
    sine = sinpi(0.25/nangle)
    for pair in mask.pairs
        a,b = op.radii[pair.i],op.radii[pair.j]
        qmin = hypot(a-b,2sqrt(a*b)*sine)
        for (r,row) in enumerate(mask.rows)
            upper = row.upper/axis.hv
            iszero(view(raw,:,1,r,pair.id))==(qmin>=upper) ||
                throw(ArgumentError("не совпала угловая опора LA у пары $(pair.id) на оболочке $(r-1)"))
        end
    end
    return nothing
end
