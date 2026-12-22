# При построении L ещё известны первые r столбцов GQ и U=GΣⁿ.
# LQ=Ug†. Для источника берём 2 Im diag(Σᴿ L + Σⁿ G†).
# Сопряжённое выражение требует всего двух уже имеющихся буферов.
@views function _bdd_cell_source!(src,ws,W,g,U,q)
    r = size(g,1)
    y = ws.R[:,1:r]
    mul!(ws.C,U,g')
    mul!(y,ws.C,src.sigma[:,:,q]')
    mul!(y,W[:,1:r],src.n[:,:,q]',1.,1.)
    @inbounds for j in 1:r, i in eachindex(src.cells)
        src.cells[i] -= 2real(src.Q[i,j])*imag(y[i,j])
    end
    return nothing
end

function _bdd_cell_integral(p,w,cells)
    source = zeros(p.nz)
    for k in 1:p.nk
        factor = p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
        for t in axes(cells,3), i in 1:p.nz
            source[i] += factor*cells[i,k,t]
        end
    end
    all(isfinite,source) || error("нечисловой источник тока")
    return source
end

function _bdd_flow(current,direct,flux,source,balance)
    equation=diff(direct)-source
    maximum_current=maximum(abs,current)
    all(a->all(isfinite,a),(current,direct,flux,source,equation,values(balance))) ||
        error("нечисловой баланс нулевого поля")
    return (;current,direct,flux,source,equation,balance,maximum_current)
end

# Шов и невязка непрерывности сравниваются при одной и той же
# действительной энергии. Их L¹ уже содержит модуль для каждой фазы.
# Размах определён на итоговом профиле после квадратуры.
function _bdd_add_currents!(total,x,weight)
    currents = isnothing(total) ? map(zero,(;x.current,x.direct,x.flux,x.source)) : total
    for name in (:current,:direct,:flux,:source)
        currents[name] .+= weight.*x[name]
    end
    b = isnothing(total) ? map(t->weight*t,x.balance) :
        map((v,t)->v+weight*t,total.balance,x.balance)
    return (;currents.current,currents.direct,currents.flux,currents.source,balance=b)
end

function _bdd_area_currents(total)
    (;current,direct,flux,source,balance)=total
    spread=maximum(current)-minimum(current)
    return _bdd_flow(current,direct,flux,source,(;balance...,spread))
end
