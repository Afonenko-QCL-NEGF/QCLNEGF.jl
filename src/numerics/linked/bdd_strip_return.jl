# При V=0 торцы, центральная ячейка и обе кинетики одной энергии
# не зависят от соседних строк. Сдвиги нужны только для рассеяния.
# Сохраняем глобальную верхнюю границу при исключении полюсов и
# разбиение исходных (k,e) между накопителями локального источника.
function _bdd_strip_chain(ctx,w,X,range,workers,cells;upper=false,optical=false)
    return _bdd_ring_line(ctx) do chain,i
        buffer=isnothing(cells) ? nothing : cells[i]
        _bdd_strip_node(ctx,chain,w,X,range,workers,buffer,upper,optical)
    end
end

function _bdd_strip_node(ctx,chain,w,X,range,workers,cells,upper,optical)
    (;p,basis)=ctx
    w.stride==0 || throw(ArgumentError("полосы Дайсона только при V=0"))
    firstrow=first(range)-1
    pad=first(w.centre)-1
    m=length(range)
    active=max(1,first(range)-pad):min(length(w.centre),last(range)-pad)
    left=clamp(pad-firstrow,0,m)
    line=upper ? w.upper : w.lower
    z=view(line,range)
    ne=length(line)
    nk,nz,r=p.nk,p.nz,p.r
    block(a)=view(a,:,:,active,:)
    x=(;n=block(X.n),p=block(X.p),r=block(X.r))
    S=upper ? block(X.h) : _field_full_sigma(x)
    n=optical ? x.n+x.p : x.n
    weights=pad .+ active
    f,fb=view(w.f,weights),view(w.fb,weights)
    nkin=upper ? 0 : 2
    slots=_matsubara_resolvent_workers(workers,nk*ne)
    mat()=Array{ComplexF64}(undef,r,r,m,nk)
    localdata(T,d)=optical ? nothing : Array{T}(undef,d,m,nk)
    kinetics=ntuple(_->(;green=mat(),density=localdata(Float64,nz),flow=localdata(Float64,nz+1)),nkin)
    out=(;green=mat(),diagonal=localdata(ComplexF64,nz),anti=localdata(ComplexF64,nz-1),
        kinetics,tap=nothing)
    top=real(last(line))
    reduced=[_field_reduce(chain,basis,k,X.U,0.,top) for k in 1:nk]
    N._production_worker_ranges!(nk*ne,slots;nested=true) do slot,lo,hi
        for k in cld(lo,ne):cld(hi,ne)
            base=(k-1)*ne+firstrow
            rows=max(1,lo-base):min(m,hi-base)
            isempty(rows) && continue
            c=reduced[k]
            cache=Array{ComplexF64}(undef,2,r+2,m)
            _field_chain_cache!(_field_chain_workspace(c,nothing),c,cache,z,S,k,left,w.step,0,rows)
            src=upper ? nothing : (;n=view(n,:,:,:,k),p=view(x.p,:,:,:,k),f,fb)
            if !upper && !isnothing(cells)
                src=(;src...,cells=view(cells,:,k,slot),sigma=view(S,:,:,:,k),Q=c.Q)
            end
            _field_chain_values!(_field_chain_workspace(c,nkin),c,cache,chain,z,S,k,left,0,
                rows,out,src,nothing)
        end
    end
    valid(a)=isnothing(a) || all(isfinite,a)
    valid(out.green) && valid(out.diagonal) && valid(out.anti) &&
        all(k->valid(k.green) && valid(k.density) && valid(k.flow),kinetics) ||
        error("нечисловая полоса БДД")
    return out
end

function _bdd_strip_view(a,rows)
    kin=map(a.kinetics) do x
        (;green=view(x.green,:,:,rows,:),density=view(x.density,:,rows,:),flow=view(x.flow,:,rows,:))
    end
    return (;green=view(a.green,:,:,rows,:),diagonal=view(a.diagonal,:,rows,:),
        anti=view(a.anti,:,rows,:),kinetics=kin)
end

# Перекрытие двух последовательных полос равно двум максимальным
# сдвигам. Копируем слева направо, в том числе если сдвиг меньше запаса.
function _bdd_strip_slide!(a,b,shift,overlap)
    function add!(x,y,d)
        for i in 1:overlap
            copyto!(selectdim(x,d,i),selectdim(x,d,i+shift))
        end
        copyto!(selectdim(x,d,overlap+1:overlap+size(y,d)),y)
    end
    add!(a.green,b.green,3)
    add!(a.diagonal,b.diagonal,2)
    add!(a.anti,b.anti,2)
    for (x,y) in zip(a.kinetics,b.kinetics)
        add!(x.green,y.green,3)
        add!(x.density,y.density,2)
        add!(x.flow,y.flow,2)
    end
end

# Порядок _field_norm_ratio проходит сначала все энергии одного
# кольца. Читаем по одной уже сверенной полосе в этом порядке.
function _bdd_strip_norms(store,p,j,X,n,tile)
    a,b,d=ntuple(_->zeros(3),3)
    for k in 1:p.nk, i in 1:tile:n
        rows=i:min(i+tile-1,n)
        y=store.reference(j,rows,k)
        for t in 1:3
            for e in eachindex(y.n,y.p)
                q=(k-1)*p.r^2*n+(i-1)*p.r^2+e
                L=t==1 ? X.n[q] : t==2 ? X.p[q] : X.n[q]+X.p[q]
                R=t==1 ? y.n[e] : t==2 ? y.p[e] : y.n[e]+y.p[e]
                d[t]+=p.wk[k]*abs2(L-R)
                a[t]+=p.wk[k]*abs2(L)
                b[t]+=p.wk[k]*abs2(R)
            end
        end
    end
    return ntuple(t->sqrt(d[t]/max(a[t],b[t],floatmin(Float64))),3)
end

function _bdd_strip_match(store,j,rows,p,fresh)
    delta=zeros(2)
    for k in 1:p.nk
        y=store.reference(j,rows,k)
        for (t,name) in enumerate((:n,:p))
            x=view(fresh[name],:,:,:,k)
            v=y[name]
            v isa Array{ComplexF64,3} && size(v)==size(x) && x==v ||
                throw(ArgumentError("изменилась инжекция $name, позиция $j, кольцо $k, полоса $rows"))
            delta[t]=max(delta[t],norm(x-v)/max(norm(x),norm(v),floatmin(Float64)))
        end
    end
    return delta
end

function _bdd_strip_checks(ctx,w,X,rows,lo,fresh,workers)
    (;p) = ctx
    e=w.centre[rows]
    part=(;centre=eachindex(rows),f=w.f[e],fb=w.fb[e])
    L,P=map(x->x.green,lo.kinetics)
    kin=_field_energy_defect(L,P,part,lo.green)
    chk=_field_energy_defect(fresh.n,fresh.p,part)
    used=map(x->view(x,:,:,rows,:),(;X.n,X.p,X.h,X.r))
    upper=similar(used.h)
    for k in 1:p.nk,i in eachindex(rows)
        h=view(used.h,:,:,i,k)
        @views upper[:,:,i,k].=im.*(h.-h')
    end
    psd=minimum(_field_positivity((used.n,used.p,L,P,upper,fresh.n,fresh.p),workers))
    # Независимая инжекция Γ на вещественной линии. Это отдельная
    # проверка оптического тождества и контактов, вне счётчика двух линий.
    repeat=_bdd_strip_chain(ctx,w,X,e,workers,nothing;optical=true)
    data=(;G=lo.green,S=_field_full_sigma(used),L,P)
    optical=_zero_optical_report(data,repeat.kinetics[1].green,used.n+used.p,repeat.green,
        repeat.kinetics[2].green)
    return (;psd,kms=max(kin.kms,chk.kms),kin.jump,optical)
end

function _bdd_strip_pass(store,ctx,op,rule,kT,root,j,X,workers,tile;transfer=false)
    (;p,chain)=ctx
    w=_field_split_weights(rule,root.mu,kT,0)
    n,pad=rule.length,rule.pad
    slots=_matsubara_resolvent_workers(workers,p.nk*length(w.lower))
    cells=transfer ? nothing : _bdd_cell_buffers(ctx,slots)
    plan=_field_scatter_plan(op,rule,w.lower,root.mu,kT;tile=_bdd_workrows(rule,tile))
    acc=_bdd_strip_moments(p,w)
    window=1:tile+2pad
    low=_bdd_strip_chain(ctx,w,X,window,workers,cells)
    high=_bdd_strip_chain(ctx,w,X,window,workers,nothing;upper=true)
    kms=jump=0.
    delta=zeros(2)
    psd=Inf
    for i in 1:tile:n
        rows=i:min(i+tile-1,n)
        m=length(rows)
        if i>1
            added=i+2pad:last(rows)+2pad
            first(added)==last(window)+1 || error("разрыв скользящего окна")
            _bdd_strip_slide!(low,_bdd_strip_chain(ctx,w,X,added,workers,cells),tile,2pad)
            _bdd_strip_slide!(high,_bdd_strip_chain(ctx,w,X,added,workers,nothing;upper=true),tile,2pad)
            window=i:last(added)
        end
        centre=pad+1:pad+m
        lo,hi=_bdd_strip_view(low,centre),_bdd_strip_view(high,centre)
        inject(k,name)=_bdd_scatter_rows(plan,op,rule,view(low.kinetics[k].green,:,:,1:m+2pad,:),
            name,workers,rows)
        fresh=(;n=inject(1,:n),p=inject(2,:p))
        # Выдача до обратного чтения позволяет собрать одну новую позицию
        # без готовой пары. При повторе передачи запись запрещена.
        if !transfer && hasproperty(store,:capture)
            store.capture(j,rows,fresh)
        end
        delta .= max.(delta,_bdd_strip_match(store,j,rows,p,fresh))
        used=(;n=view(X.n,:,:,rows,:),p=view(X.p,:,:,rows,:))
        _bdd_strip_observe!(acc,p,w,chain,rows,lo,hi,used,fresh)
        if !transfer
            check=_bdd_strip_checks(ctx,w,X,rows,lo,fresh,workers)
            psd=min(psd,check.psd)
            kms=max(kms,check.kms)
            jump=max(jump,check.jump)
            store.emit(j,rows,fresh,check.optical)
        end
    end
    last(window)==length(w.lower) || error("неполное покрытие Дайсона")
    totals=_bdd_strip_totals(acc,p,w,chain)
    transfer && return (;totals...,delta)
    source=_bdd_cell_integral(p,w,_bdd_mean_cells(ctx,cells))
    return (;totals...,psd,kms,jump,source)
end

function _bdd_strip_one(store,ctx,op,sub,kT,root,nodes,j,workers,tile)
    (;p)=ctx
    part=(;sub...,phase=sub.phase+nodes[j].phase)
    X=(;_area_read_state(store,j,ctx,sub)...,root.U)
    _field_injection_axes(X.n,X.p,part.y,workers)
    w=_field_split_weights(part,root.mu,kT,0)
    src=_field_energy_defect(X.n,X.p,w)
    pass=_bdd_strip_pass(store,ctx,op,part,kT,root,j,X,workers,tile)
    q=pass.charge
    f=pass.flow
    currents=_bdd_flow(f.current,f.direct,f.flux,pass.source,f.balance)
    data=map(a->reshape(a,p.nz,p.nk),q.zero_measure)
    direct=vec(sum(data.I;dims=2))
    _,G=_field_poisson(ctx.el,X.U,p.target_dimless,direct)
    wn,wp,width=_bdd_strip_norms(store,p,j,X,part.length,tile)
    metrics=(;I=q.direct_number,H=q.number,L1=q.direct_difference,rP=G.r_P,mean=G.mean,dU=G.delta_U,
        wn,wp,width,pass.psd,kms=max(pass.kms,src.kms),pass.jump,window=maximum(pass.spec),roots=0)
    item=(;data,metrics,currents)
    ctx.verify_transfer || return item
    # Второе чтение входа и второй расчёт на границах полевой проверки.
    # Обе пары свежих инжекций сверены поэлементно с одним поколением.
    other=(;_area_read_state(store,j,ctx,sub)...,root.U)
    isequal(other,X) || throw(ArgumentError("изменён вход поля"))
    checktile=max(1,_field_radial_tile(part.length,part.pad)-1)
    check=_bdd_strip_pass(store,ctx,op,part,kT,root,j,other,workers,checktile;transfer=true)
    density=maximum(norm(check.charge.zero_measure[key]-vec(data[key]),1) for key in keys(data))
    current=maximum(norm(check.flow[key]-currents[key],Inf) for key in (:current,:direct))
    power=maximum(abs(check.flow.balance[key]-currents.balance[key])
        for key in (:used,:fresh,:field_plus_used,:field_plus_fresh,:seam_power))
    rn,rp=check.delta
    passed=max(density,rn,rp)<=1.e-12 && current<=1.e-9 && power<=1.e-12
    return (;item...,transfer=(;j,part.phase,tile=checktile,density,rn,rp,current,power,passed))
end
