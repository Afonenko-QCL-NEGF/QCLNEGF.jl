# Исходные узлы Γ при удвоении меры — родительские. На повторе
# имеется та же решётка, используем Γ после возможной подготовки.
function _area_mass_inputs(p,chain,result,store,restart,stencil,workers)
    result isa NamedTuple && all(k->hasproperty(result,k),(:nodes,:rule,:used,:used_mu)) &&
        hasproperty(result.used,:U) && hasproperty(store,:get) && restart isa NamedTuple &&
        get(restart,:area_rule,nothing)===:midpoint && get(restart,:area_stencil,nothing)===stencil &&
        stencil isa Int && stencil in (5,7) && workers isa Int && workers>0 ||
        throw(ArgumentError("нужны шаг, блоки и исходная равномерная мера массы"))
    (;nodes,rule,used,used_mu)=result
    (;U)=used
    refine=get(result,:area_refine,false)
    limiter=get(result,:limiter,:dyadic)
    order=get(restart,:order,nothing)
    order isa Int && order in (2,4,6,8,12,16,24) && refine isa Bool &&
        (!refine || hasproperty(restart,:get)) && limiter in (:continuous,:dyadic) &&
        nodes==linked_bdd_causal_nodes(refine ? 2order : order;area_rule=:midpoint) ||
        throw(ArgumentError("не совпали позиции или нет исходных инжекций для удвоения"))
    all(k->hasproperty(rule,k),(:length,:first,:phase,:step,:y)) &&
        rule.length isa Int && rule.length>=2 && rule.first isa Int &&
        rule.phase==.5 && rule.step isa Float64 && 0<rule.step<Inf && 0<rule.y<Inf &&
        U isa Vector{Float64} && length(U)==p.nz && all(isfinite,U) &&
        used_mu isa Float64 && isfinite(used_mu) && hasproperty(chain,:spatial) &&
        size(chain.frame)==(p.nz,p.r) && size(chain.diagonal)==(p.nz,p.nk) && p.nk>0 ||
        throw(ArgumentError("несогласованные оси или потенциал массы"))
    if p isa LinkedProblem
        iszero(p.geo.voltage) && chain.frame==p.v.coordinate_frame &&
            chain.radial.weights==p.wk || throw(ArgumentError("изменились поле, рама или мера колец"))
    end
    chain=_field_centres(chain,(;x=chain.spatial.centres,wˣ=chain.spatial.widths))
    saved=get(result,:radial,nothing)
    isequal(saved,get(restart,:radial,nothing)) ||
        throw(ArgumentError("разные радиальные меры при проверке массы"))
    radial=if !isnothing(saved)
        hasproperty(chain,:radial) && saved isa NamedTuple && get(saved,:order,0) isa Int &&
            saved.order>0 || throw(ArgumentError("нет геометрии радиальной меры массы"))
        rule_k=_field_annular_rule(chain,chain.radial.nodes,chain.radial.weights,saved.order)
        isequal(_radial_signature(rule_k),saved) ||
            throw(ArgumentError("изменены радиальные узлы или веса массы"))
        rule_k
    end
    basis=_field_frame(chain)
    q=2order
    n=Base.checked_mul(rule.length,q)
    first=rule.step*rule.first
    step=rule.step/q
    last=first+n*step
    # Масштаб удалённых лучей общий для всех колец. До интегрирования
    # проверяем достаточность по интегралу фактической Γ отдельно на k.
    diagonal_max=isnothing(radial) ? maximum(abs,chain.diagonal) :
        maximum(c->maximum(abs,c.diagonal),radial.blocks)
    free=diagonal_max+maximum(abs,U)+abs(chain.left)+abs(chain.right)+
        2maximum(abs,chain.links)+2abs(chain.hop)
    edge=max(abs(first-step),abs(last+step))
    bound=2max(edge,free)
    isfinite(bound/step) && bound>edge || throw(ArgumentError("масштаб внешних лучей"))
    coarse=_area_mass_plan(n,first,step,bound,16,14,22)
    fine=_area_mass_plan(n,first,step,bound,22,20,30)
    g=_area_lattice([(;phase=0.,weight=1.)],stencil)
    fft=_area_lattice_fft(g,n;block=2)
    offsets=refine ? (-.25,.25) : (0.,)
    kernels=map(δ->refine ? _area_shift_kernel(n,q*rule.y,δ) :
                         _area_lattice_kernel(g,n,q*rule.y),offsets)
    # Читатель может переиспользовать временный буфер распаковки.
    io=ReentrantLock()
    function readblock(name,j,k)
        reader=name in (:fresh_n,:fresh_p) ? restart.get : store.get
        return lock(io) do
            _area_read(reader,name,j,k,(;p),rule)
        end
    end
    return (;p,chain,basis,radial,rule,nodes,U,refine,limiter,q,n,first,last,step,free,edge,bound,
        coarse,fine,g,fft,offsets,kernels,readblock)
end

function _area_mass_width(ctx,j,k,parent)
    a=ctx.readblock(parent ? :fresh_n : :n,j,k)
    b=ctx.readblock(parent ? :fresh_p : :p,j,k)
    ring(A)=reshape(A,size(A)...,1)
    _field_injection_axes(ring(a),ring(b),ctx.rule.y,1)
    return a+b
end

# Прямое действие на каждом узле, с обеими фактическими инжекциями.
# R пересобираем на той же Γ только для сверки с продолжением.
function _area_mass_nodes(ctx,ws,k,W,D,F)
    (;chain,p,rule,nodes,q,refine,offsets,g,fft,kernels)=ctx
    r=p.r
    total=zeros(ComplexF64,r,r)
    sigma=similar(total)
    gamma=refine ? similar(W) : W
    mismatch=0.
    for (s,δ) in pairs(offsets)
        refine && _area_width!(gamma,W,D,F,δ)
        R,_=_area_transform(W,D,F,g,kernels[s],fft,1)
        for j in 1:q
            pos=(j-1)*length(offsets)+s
            u=nodes[pos]
            A=ctx.readblock(:r,pos,k)
            B=refine ? _area_mass_width(ctx,pos,k,false) : view(W,:,:,j:q:ctx.n)
            for e in 1:rule.length
                i=(e-1)*q+j
                a,b=view(A,:,:,e),view(B,:,:,e)
                ishermitian(a) || throw(ArgumentError("неэрмитова дисперсия"))
                for (used,rebuilt) in ((a,view(R,:,:,i)),(b,view(gamma,:,:,i)))
                    @. sigma=used-rebuilt
                    mismatch=max(mismatch,norm(sigma)/max(1.,norm(used),norm(rebuilt)))
                end
                @. sigma=a-.5im*b
                # Тот же порядок сложения, что в _area_one! и _field_split_weights.
                z=complex((rule.first+e-1)+(rule.phase+u.phase))*rule.step
                G=_area_mass_green!(ws,z,sigma,r,chain)
                total .+= (u.weight*rule.step/(2π)).*G
            end
        end
    end
    return im*(total-total'),mismatch
end

function _area_mass_ring(ctx,k)
    (;chain,basis,p,q,n,step,U,g,limiter)=ctx
    r=p.r
    W=Array{ComplexF64}(undef,r,r,n)
    for j in 1:q
        @views W[:,:,j:q:end].=_area_mass_width(ctx,j,k,ctx.refine)
    end
    (;D,F,factors)=_area_derivatives(W,g;limiter)
    # Носитель одного сплайна ограничен соседними узлами с каждой
    # стороны. В расширенном самосопряжённом гамильтониане квадрат
    # нормы связи равен норме ∫Γ dE/(2π). Интеграл симметричных
    # базисных функций Эрмита равен 1, 0 и 1/60 соответственно.
    weight=zeros(ComplexF64,r,r)
    for i in 1:n
        @views weight .+= W[:,:,i].+F[:,:,i]./60
    end
    weight .*= step/(2π)
    radius=max(ctx.free,ctx.edge)+sqrt(opnorm(Hermitian(weight),Inf))
    radius<ctx.bound || throw(ArgumentError("внешние лучи внутри оценки носителя спектра"))
    # На каждом радиусе узлы и оба контура относятся к одному H(κ).
    # Между радиусами сохраняем общие коэффициенты сплайна Γ.
    matrices=nothing
    mismatch=0.
    for (block,w) in _area_radial_samples(ctx)
        part,err=_area_mass_sample((;ctx...,chain=block),k,W,D,F)
        mismatch=max(mismatch,err)
        if isnothing(matrices)
            matrices=part
            for A in matrices
                A .*= w
            end
        else
            for (A,B) in zip(matrices,part)
                A .+= w .* B
            end
        end
    end
    all(x->all(isfinite,x),matrices) && isfinite(mismatch) ||
        throw(ArgumentError("нечисловая матричная масса"))
    row=_area_mass_metrics(k,matrices,radius,mismatch,count(<(1),factors))
    return (;matrices,row)
end

function _area_mass_sample(ctx,k,W,D,F)
    (;chain,basis,p,U)=ctx
    r=p.r
    c=_field_reduce(chain,basis,k,U,0.,ctx.last)
    ws=(;c,a=_field_chain_workspace(c,nothing),b=_field_chain_workspace(c,0),
        cache=zeros(ComplexF64,2,r+2,1))
    a=_area_mass_integrate(ws,chain,ctx.coarse,W,D,F)
    b=_area_mass_integrate(ws,chain,ctx.fine,W,D,F)
    node,mismatch=_area_mass_nodes(ctx,ws,k,W,D,F)
    matrices=(;node,b...,coarse_inner=a.inner,coarse_left=a.left,coarse_right=a.right)
    return matrices,mismatch
end

function _area_mass_metrics(k,M,radius,mismatch,limited)
    (;node,inner,left,right,coarse_inner,coarse_left,coarse_right)=M
    scale=sqrt(size(node,1))
    defect(A)=norm(A)/scale
    window=defect(node-I)
    spectral=defect(node+left+right-I)
    closure=defect(inner+left+right-I)
    changes=(defect(inner-coarse_inner),defect(left-coarse_left),defect(right-coarse_right))
    quadrature=maximum(changes)
    uncertainty=changes[2]+changes[3]
    minimum_psd=minimum(A->eigmin(Hermitian(A)),M)
    reason=mismatch>1e-10 ? :operator : minimum_psd< -1e-10 ? :psd :
        closure+sum(changes)>1e-3 ? :contour : spectral+uncertainty>1e-3 ? :spectral : :ok
    return (;k,radius,mismatch,limited,window,spectral,closure,quadrature,uncertainty,minimum_psd,reason)
end

"""
    linked_bdd_causal_mass(p, chain, result, storage; restart, area_stencil,
        workers=Threads.nthreads(:default))

Отдельный контроль спектральной массы при нулевом напряжении после
[`linked_bdd_causal_step`](@ref). Поддерживаются повторная равномерная
мера и её удвоение. Первый переход с центров на позиции не поддержан.
В `result` нужны `rule,nodes,used.U,used_mu` этого шага и его признаки
`area_refine,limiter` (по умолчанию `false,:dyadic`). В `restart` нужны
`order,area_rule=:midpoint,area_stencil` прежней меры. Каждый вызов
`storage.get(name,j,k)` возвращает блок ComplexF64 размера r×r×length
для `:r,:n,:p` позиции j кольца k. На удвоении нужны также
`restart.get(:fresh_n,j,k)` и `restart.get(:fresh_p,j,k)` до переноса.
При радиальной квадратуре требуются совпадающие `result.radial` и
`restart.radial`, проверяемые по граням цепи. Нехватка блоков, отсутствие предшествующей меры или непроверенная
граница носителя дают ошибку. Записи в хранилище не производится.

Энергии и радиус носителя в E₀. В `matrices` возвращаются безразмерные
эрмитовы матрицы r×r×nk. `node` — интеграл скачка на фактической мере,
`inner` — независимый интеграл над окном, `left,right` — обе внешние
полосы с полюсами по парам вертикальных лучей того же Дайсона.
`coarse_inner,coarse_left,coarse_right` дают второй порядок контроля.
Порядки внутреннего контура, лучей и интерполяции ядра Коши
составляют 16/14/22 и 22/20/30. В `report.rows` дефекты Фробениуса
делятся на √r. `window` относится только к окну. `spectral` включает
обе внешние матрицы. `uncertainty` — сумма изменений внешних матриц,
эмпирическая оценка при смене порядков без строгой границы ошибки.
`status=:conditional` требует дефекта с этой оценкой до 10⁻³ на каждом
кольце, замыкания контуров, PSD и совпадения дисперсии. При нарушении
возвращаются `:unresolved` и первая причина. Заполненность хвостов,
токи, стационарность и физическая приёмка этим не устанавливаются.
"""
function linked_bdd_causal_mass(p,chain,result,storage;
        restart=nothing,area_stencil,workers=Threads.nthreads(:default))
    ctx=_area_mass_inputs(p,chain,result,storage,restart,area_stencil,workers)
    rows=Vector{NamedTuple}(undef,p.nk)
    names=(:node,:inner,:left,:right,:coarse_inner,:coarse_left,:coarse_right)
    matrices=NamedTuple{names}(ntuple(_->Array{ComplexF64}(undef,p.r,p.r,p.nk),length(names)))
    N._production_worker_ranges!(p.nk,min(workers,p.nk);nested=true) do _,lo,hi
        for k in lo:hi
            ring=_area_mass_ring(ctx,k)
            for name in names
                @views matrices[name][:,:,k].=ring.matrices[name]
            end
            rows[k]=ring.row
        end
    end
    failed=findfirst(row->row.reason!==:ok,rows)
    reason=isnothing(failed) ? :ok : rows[failed].reason
    status=reason===:ok ? :conditional : :unresolved
    report=(;kind="causal-midpoint-mass-v1",status,reason,origin=ctx.first,step=ctx.step,
        source_positions=ctx.q,positions=length(ctx.nodes),ctx.bound,rows)
    return (;report,matrices)
end
