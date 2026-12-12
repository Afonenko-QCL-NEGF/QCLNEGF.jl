# Локальная непрерывность с источниками, использованными в решении.
# Коэффициенты уже нормированы на ячейку, делить их на ширину не требуется.
const _CELL_TERMS = (:divergence,:collision,:redistribution,:transport,
    :split_error,:residual,:numerical,:unexplained)

function _cell_plan(geo)
    rows = first(geo.monitor)+1:last(geo.monitor)-1
    W = view(geo.modes,rows,:)
    # S — положительно определённая матрица перекрытия мод конечного окна.
    dual = Matrix(adjoint(cholesky(Hermitian(geo.metric)) \ Matrix(W')))
    return (;W,dual)
end

function _cell_accumulator(nz)
    n = length(_CELL_TERMS)
    return (;values=zeros(nz,n),sums=zeros(nz,n,4),trace=zeros(2))
end

# Для diag[(Q F Q†)(W₀ G W₀†)] берём B=Q†W₀. При неполном Q
# замена последнего W₀ на Q B приводит к дополнительной потере при проекции.
function _cell_contract!(out,ws,geo,q,W,F,G,component,scale)
    mul!(ws.observer_scratch,centered_basis(geo),G)
    mul!(ws.vertex_scratch,F,ws.observer_scratch)
    y = view(ws.monitor_scratch,2:size(W,1)+1,:)
    mul!(y,q,ws.vertex_scratch)
    @views for z in eachindex(out)
        out[z] += scale*component(dot(W[z,:],y[z,:]))
    end
    return nothing
end

function _cell_observe!(record,plan,p,e,k,ws,tmp)
    (;W,dual) = plan
    (;values,sums,trace) = record
    q = p.v.coordinate_frame
    middle = div(length(p.geo.offsets),2)+1
    R,L,U = ntuple(j->view(ws.mode_green,:,:,j),3)
    # Здесь Σᴿ, i Sⁿ и −i Sᵖ. Множители i и −i из L и U сняты
    # до вызова наблюдателя.
    ret,sn,sp = ntuple(j->view(ws.triplets,:,:,j,middle),3)
    local_R,local_L,local_U = ntuple(j->view(ws.local_green,:,:,j),3)
    fill!(values,0)
    dj,C,D,T,split,residual,numerical,unexplained =
        ntuple(j->view(values,:,j),length(_CELL_TERMS))
    _cell_contract!(C,ws,p.geo,q,W,sn,U,imag,1)
    _cell_contract!(C,ws,p.geo,q,W,sp,L,imag,1)
    _cell_contract!(T,ws,p.geo,q,W,ret,L,imag,2)
    _cell_contract!(T,ws,p.geo,q,W,sn,R',real,-2)
    # После проверки спектра можно переиспользовать локальную R и модовый буфер.
    local_R .= (ret .+ ret')./2
    tmp .= (R .+ R')./2
    _cell_contract!(D,ws,p.geo,q,W,local_R,L,imag,2)
    _cell_contract!(D,ws,p.geo,q,W,sn,tmp,real,-2)

    # Отделяем невязку решения в модах. Другая часть может быть связана
    # с ошибкой в гамильтониане или переходе между узлами.
    mul!(tmp,ws.d,L)
    mul!(tmp,view(ws.mode_source,:,:,2),R',im,1)
    y = view(ws.monitor_scratch,2:p.nz+1,:)
    mul!(y,dual,tmp)
    @views for z in 1:p.nz
        dj[z] = ws.bond_profile[z+1,1]-ws.bond_profile[z,1]
        split[z] = T[z]-C[z]-D[z]
        residual[z] = dj[z]-T[z]
        numerical[z] = 2imag(dot(W[z,:],y[z,:]))
        unexplained[z] = residual[z]-numerical[z]
    end
    w = p.weights[e,k]*p.current_scale
    energy = p.energy_scale_eV*p.en[e]
    for j in axes(values,2),z in axes(values,1)
        term = w*values[z,j]
        sums[z,j,1] += term
        sums[z,j,2] += abs(term)
        sums[z,j,3] += energy*term
        sums[z,j,4] += abs(energy*term)
    end
    trace[1] += w*abs(sum(C)-imag(dot(sn',local_U)+dot(sp',local_L)))
    trace[2] += w*abs(sum(D))
    return nothing
end

function _cell_report(records)
    allterms = sum(r.cells.sums for r in records)
    trace = sum(r.cells.trace for r in records)
    groups = ntuple(length(_CELL_TERMS)) do j
        (;signed_A_cm2=allterms[:,j,1],L1_A_cm2=allterms[:,j,2],
          signed_W_cm2=allterms[:,j,3],L1_W_cm2=allterms[:,j,4])
    end
    return (;NamedTuple{_CELL_TERMS}(groups)...,
        max_unexplained_cell=argmax(view(allterms,:,length(_CELL_TERMS),2)),
        collision_trace_error_L1_A_cm2=trace[1],redistribution_trace_L1_A_cm2=trace[2])
end
