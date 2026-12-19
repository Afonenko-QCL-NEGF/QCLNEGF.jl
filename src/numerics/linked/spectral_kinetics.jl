# Сдвиг узлов без изменения номеров фононов и соседних периодов.
# Линейное продолжение покрывает лишь промежутки между исходными узлами.
# Равновесная опора нужна для представления положительных скоростей.
# Ни n, ни p в поле через Γ не выражаются.
function _cell_shift_sources(X,w,μ,kT,phase,kind)
    0<phase<1 && isfinite(μ) && isfinite(kT) && kT>0 &&
        kind in (:rates,:weighted) || throw(ArgumentError("неверный сдвиг кинетики"))
    d = 1-phase
    len = length(w.centre)
    all(B->size(B)==size(X.n),(X.p,X.r)) && len==size(X.n,3)>1 ||
        throw(DimensionMismatch("вещественные слои источников"))
    z = w.lower[1:end-1] .+ w.step*phase
    rows = first(w.centre):last(w.centre)-1
    f = _contour_fermi.((real.(z[rows]).-μ)./kT)
    fb = _contour_fermi.((μ.-real.(z[rows]))./kT)
    function bind(matrix,old=nothing,fresh=nothing)
        out = similar(matrix,size(matrix,1),size(matrix,2),len-1,size(matrix,4))
        for j in 1:len-1
            a,b = d,phase
            if !isnothing(old) && kind===:weighted
                a *= fresh[j]/old[w.centre[j]]
                b *= fresh[j]/old[w.centre[j+1]]
            end
            isfinite(a) && isfinite(b) && a>0 && b>0 ||
                throw(ArgumentError("нечисловые веса переноса источников"))
            @views out[:,:,j,:] .= a .* matrix[:,:,j,:] .+ b .* matrix[:,:,j+1,:]
        end
        return out
    end
    n,p,r = bind(X.n,w.f,f),bind(X.p,w.fb,fb),bind(X.r)
    return (;z,rows,r,n,p,f,fb)
end

function _cell_shifted_kinetics(chain,basis,X,w,μ,kT,phase,kind,workers)
    u = _cell_shift_sources(X,w,μ,kT,phase,kind)
    sources = (;u.n,u.p,u.f,u.fb)
    lo = _field_chain(chain,basis,u.z,_field_full_sigma(u),X.U,w.step,w.stride,
        workers;sources)
    A = -2 .* imag.(view(lo.diagonal,:,u.rows,:))
    L,P = (lo.kinetics[i].density[:,u.rows,:] for i in 1:2)
    absolute = norm(A-L-P,1)
    return (;A,L,P,absolute,phase,kind)
end
