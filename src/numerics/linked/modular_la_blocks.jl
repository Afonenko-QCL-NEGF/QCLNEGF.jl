# Отдельный вариант суммирования общей диагональной LA при подготовке.
# Слагаемые имеют прежние знаки и меру. Нулевые края не соединяются.
const _la_block_rows = 128
const _la_block_columns = 64

function _modular_la_block_bytes(nz,ne,radius,workers)
    min(nz,ne,workers)>0 && 0<=radius<ne || throw(ArgumentError("неверная полоса блоков LA"))
    rows,cols = _la_block_rows,_la_block_columns
    width = rows+2big(radius)
    # Матрица полосы, входные и выходные панели и линия с дополнением.
    # Четыре сгруппированные линии зарезервированы в обычной мере фаз.
    per_slot = width*(rows+cols+1)+rows*cols+big(ne)
    bytes = big(min(nz,workers))*(8per_slot+4096)
    bytes<=typemax(Int) || throw(ArgumentError("переполнение плана блоков LA"))
    return Int(bytes)
end

function _modular_la_block_admit(q,x,overlap,depth,real_history;charge_method=:legacy)
    op = isnothing(overlap) ? q.op : overlap.op
    terms = filter(t->t.channel===:acoustic,op.terms)
    length(terms)==1 && length(only(terms).rings.blocks)==1 ||
        throw(ArgumentError("для блоков LA нужна одна общая группа"))
    radius = maximum(only(terms).shifts)
    bytes = _modular_la_block_bytes(op.nz,op.ne,radius,q.workers)
    (;nz,ne,nk) = q.op
    plan = linked_modular_phase_budget(nz,ne,nk,q.pad,q.workers,length(x.nodes);
        history=depth,degree=get(x,:degree,0),real_history,charge_method)
    need = big(q.storage.required_bytes)+plan.extra_bytes+bytes
    isnothing(overlap) || (need += overlap.plan.extra_bytes)
    need<=q.max_bytes || throw(ArgumentError("для блочной свёртки LA нужно $need байт"))
    return nothing
end

function _modular_la_blocks!(out,op,schedule,L,P,workers)
    (;nz,ne,nk) = op
    (;t,active) = schedule
    t.channel===:acoustic && length(t.rings.blocks)==1 ||
        throw(ArgumentError("для блочной свёртки LA нужна одна группа"))
    isempty(active) && return nothing
    radius = maximum(r->t.shifts[r],active)
    _modular_la_block_bytes(nz,ne,radius,workers)
    l,h = _modular_la_lines(op,L,P,workers)
    u,v = zero(l),zero(h)
    rows,cols = _la_block_rows,_la_block_columns
    width = 2radius+rows
    slots = min(workers,Threads.nthreads(:default),nz)
    N._production_worker_ranges!(nz,slots;nested=true) do _,lo,hi
        kernel = zeros(rows,width)
        src = zeros(width,cols)
        dst = zeros(rows,cols)
        padded = zeros(width+ne)
        for z in lo:hi
            fill!(kernel,0.)
            for r in active
                m,c = t.shifts[r],t.covariance[z,1,r,1]
                for i in 1:rows
                    if iszero(m)
                        kernel[i,i+radius] += c
                    else
                        kernel[i,i+radius+m] += c*t.emission[r]
                        kernel[i,i+radius-m] += c*t.absorption[r]
                    end
                end
            end
            # Вторая инжекция использует транспонированную полосу. Разворот
            # входа и результата даёт её при тех же положительных весах.
            for rev in (false,true)
                if rev
                    @views padded[radius+1:radius+ne] .= h[end:-1:1,z]
                else
                    @views padded[radius+1:radius+ne] .= l[:,z]
                end
                for a in 1:cols*rows:ne
                    len = min(cols,cld(ne-a+1,rows))
                    for j in 1:len
                        copyto!(src,1+(j-1)*width,padded,a+(j-1)*rows,width)
                    end
                    @views mul!(dst[:,1:len],kernel,src[:,1:len])
                    n = min(ne-a+1,rows*len)
                    if rev
                        @inbounds for e in 1:n
                            v[ne-a+2-e,z] = dst[e]
                        end
                    else
                        copyto!(u,a+ne*(z-1),dst,1,n)
                    end
                end
            end
            @inbounds for k in 1:nk, e in 1:ne
                out.n[z,e,k] += u[e,z]
                out.p[z,e,k] += v[e,z]
            end
        end
    end
    return nothing
end
