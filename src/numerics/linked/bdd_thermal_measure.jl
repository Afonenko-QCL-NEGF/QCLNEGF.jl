# Нулевая ось при замороженных n,p,U и общем μ. Интервалы тонкой
# формулы ограничены исходными узлами и торцами физической полосы.
function _thermal_measure_rule(spec,kind,old)
    spec isa Tuple{Int,Int} || throw(ArgumentError("нужны порядок и число панелей GL"))
    order,panels=spec
    2<=order<=128 && iseven(order) && panels>0 ||
        throw(ArgumentError("нужны чётный порядок GL и положительное число панелей"))
    Base.checked_mul(order,panels)
    knots=kind===:uniform ? [0.,1.] : [0.;[.5+u.phase for u in old];1.]
    m=length(knots)-1
    panels%m==0 || throw(ArgumentError("разбиение между исходными узлами неполно"))
    parts=panels÷m
    edges=Float64[]
    for i in 1:m
        span=(knots[i+1]-knots[i])/parts
        append!(edges,[knots[i]+t*span for t in 0:parts-1])
    end
    push!(edges,1.)
    g=gauss_rule(order)
    nodes=[(;phase=edges[k]+(edges[k+1]-edges[k])*(1+x)/2-.5,
        weight=(edges[k+1]-edges[k])*w/2)
        for k in 1:panels for (x,w) in zip(g.nodes,g.weights)]
    length(nodes)==order*panels && all(u->abs(u.phase)<.5 && u.weight>0,nodes) &&
        all(>(0),diff([u.phase for u in nodes])) && abs(sum(u.weight for u in nodes)-1)<=1e-13 ||
        throw(ArgumentError("неразрешённые панели GL"))
    return (;order,panels,kind,edges,nodes)
end

function _thermal_measure_rules(nodes,coarse,fine)
    q=length(nodes)
    node=(;order=1,panels=q,kind=:midpoint,edges=collect(0:q)./q,nodes)
    a=_thermal_measure_rule(coarse,:uniform,nodes)
    b=_thermal_measure_rule(fine,:split,nodes)
    length(b.nodes)>length(a.nodes) || throw(ArgumentError("вторая мера не уточнена"))
    return (;node,coarse=a,fine=b)
end

# У последнего шага подготовки по контуру число прямых корней тоже
# равно нулю. Проверяем происхождение шага до первого чтения блоков.
function _thermal_measure_free(step)
    any(k->hasproperty(step,k),(:preparation,:source_preparation,:frozen)) && return false
    get(step,:width_mix,1.)===1. && get(step,:area_refine,false)===false &&
        get(step,:thermal_scattering,:direct)===:direct || return false
    hasproperty(step,:transfer) || return true
    t=step.transfer
    return t isa NamedTuple && get(t,:correction,nothing)===false &&
        get(t,:stride,nothing)===0 && get(t,:passed,nothing)===true &&
        !any(k->hasproperty(t,k),(:kinetic,:charge,:constrained))
end

function _thermal_measure_context(p,chain,step,store,kT,restart,stencil,el,workers)
    p isa LinkedProblem && iszero(p.geo.voltage) && kT isa Float64 && 0<kT<Inf &&
        workers isa Int && workers>0 && stencil isa Int && stencil in (5,7) &&
        step isa NamedTuple && restart isa NamedTuple && hasproperty(store,:get) &&
        all(k->hasproperty(step,k),(:nodes,:rule,:used,:used_mu,:data,:metrics)) &&
        hasproperty(step.used,:U) && hasproperty(step.data,:I) &&
        get(step.metrics,:roots,-1)===0 && _thermal_measure_free(step) &&
        get(step,:drive_shift,0)===0 && get(restart,:drive_shift,0)===0 ||
        throw(ArgumentError("требуется свободная подстановка на прежней мере в нулевом поле"))
    order=get(restart,:order,nothing)
    limiter=get(step,:limiter,:dyadic)
    limiter in (:dyadic,:continuous) && get(restart,:limiter,:dyadic)===limiter &&
        get(restart,:area_rule,nothing)===:midpoint && get(restart,:area_stencil,nothing)===stencil &&
        step.nodes==linked_bdd_causal_nodes(order;area_rule=:midpoint) ||
        throw(ArgumentError("изменились узлы, трафарет или ограничитель Γ"))
    (;nodes,rule)=step
    U,mu=step.used.U,step.used_mu
    all(k->hasproperty(rule,k),(:length,:first,:phase,:step,:y,:pad,:cut,:tau)) &&
        rule.length isa Int && rule.length>=2 && rule.first isa Int &&
        rule.pad isa Int && rule.pad>=0 && rule.phase===.5 && rule.step isa Float64 &&
        0<rule.step<Inf && all(isfinite,(rule.cut,rule.tau,rule.y)) &&
        0<rule.step*rule.y<π*min(kT,rule.tau) ||
        throw(ArgumentError("неверные границы или высота причинной полосы"))
    q=length(nodes)
    n=Base.checked_mul(rule.length,q)
    stop=Base.checked_add(rule.first,rule.length)
    Base.checked_sub(rule.first,rule.pad)
    Base.checked_add(stop,rule.pad)
    Base.checked_mul(2,n)
    lo,hi=rule.first*rule.step,stop*rule.step
    isfinite(lo) && isfinite(hi) && lo<hi && step.data.I isa Matrix{Float64} &&
        size(step.data.I)==(p.nz,p.nk) && all(isfinite,step.data.I) &&
        mu isa Float64 && isfinite(mu) && get(restart,:mu,nothing)===mu &&
        U isa Vector{Float64} && length(U)==p.nz && all(isfinite,U) &&
        isequal(get(restart,:U,nothing),U) ||
        throw(ArgumentError("изменились полоса, исходное I, потенциал или химпотенциал"))
    hasproperty(chain,:spatial) && hasproperty(chain,:radial) &&
        all(k->hasproperty(el,k),(:grids,:profiles,:scales)) ||
        throw(ArgumentError("нужны геометрия цепи и данные электростатики"))
    _bdd_check_geometry(chain,el.grids)
    (;grids,profiles)=el
    chain.frame==p.v.coordinate_frame && grids.wᵏ==p.wk &&
        isapprox(dot(grids.wˣ,profiles.Nᴰ),p.target_dimless;rtol=1.e-12) &&
        size(chain.diagonal)==(p.nz,p.nk) && length(grids.wˣ)==p.nz &&
        abs(dot(U,grids.wˣ))<=1.e-10sum(grids.wˣ) ||
        throw(ArgumentError("изменились рама, мера, доза или калибровка U"))
    c=_field_centres(chain,grids)
    saved=get(step,:radial,nothing)
    isequal(saved,get(restart,:radial,nothing)) || throw(ArgumentError("изменена радиальная мера"))
    radial=if !isnothing(saved)
        saved isa NamedTuple && get(saved,:order,0) isa Int && saved.order>0 ||
            throw(ArgumentError("нет порядка радиальной квадратуры"))
        k=_field_annular_rule(c,grids.κ,p.wk,saved.order)
        isequal(_radial_signature(k),saved) || throw(ArgumentError("изменена радиальная квадратура"))
        k
    end
    return (;p,chain=c,basis=_field_frame(c),radial,U,mu,kT,rule,nodes,limiter,
        stencil,q,n,lo,hi,workers,store,el)
end

include("bdd_thermal_spectrum.jl")

function _thermal_measure_profile(ctx,profile)
    (;p,el,U)=ctx
    all(isfinite,profile) || error("нечисловая тепловая плотность")
    total=vec(sum(profile;dims=2))
    potential,g=_field_poisson(el,U,p.target_dimless,total)
    all(isfinite,potential) && all(isfinite,(g.r_P,g.mean,g.delta_U)) ||
        error("нечисловая проверка Пуассона")
    return (;potential,info=(;number=sum(total),rP=g.r_P,g.mean,dU=g.delta_U))
end

"""
    linked_bdd_thermal_measure(p,chain,result,storage,kT;
        restart, area_stencil, electrostatics, workers=Threads.nthreads(:default),
        coarse=(6,8), fine=(8,10))

На использованном входе свободного нулевого шага БДД повторить прямую
кинетику и измерить тепловой заряд на двух положительных мерах GL. Без
изменения исходных n,p,U,μ и без нового корня. Требуются та же цепь,
электростатика, равномерная мера `:midpoint` без удвоения и прежний
трафарет 5 либо 7. Передать `restart` этой подстановки, `storage.get`
для блоков `:n,:p,:r,:h` по положительным номерам позиции и кольца.
Энергии, включая kT, в E₀. Пары задают чётный порядок и число панелей
на ячейку. У `fine` число панелей кратно числу старых позиций плюс один.

Для каждого из `profiles.direct` (кинетика), `node` (fA на прежних узлах),
`coarse` и `fine` оси — ячейка z и кольцо. Включены спин и вес кольца,
единица — целевой лист. Соответствующие `potentials` получены из Пуассона
только для проверки. `matrices.node,coarse,fine` хранят проекции ∫A dE/(2π)
в исходной раме отдельно для каждого кольца, без f, спина, радиального
веса и внешних лучей. `factors` содержит ограничители Γ по возрастанию
энергии для каждого кольца. `report` описывает узлы, меры и невязки.
Статус `:measured` означает только завершение измерения.
"""
function linked_bdd_thermal_measure(p,chain,result,storage,kT;restart,area_stencil,
        electrostatics,workers=Threads.nthreads(:default),coarse=(6,8),fine=(8,10))
    ctx=_thermal_measure_context(p,chain,result,storage,kT,restart,area_stencil,electrostatics,workers)
    rules=_thermal_measure_rules(ctx.nodes,coarse,fine)
    profiles=NamedTuple{(:direct,:node,:coarse,:fine)}(ntuple(_->zeros(p.nz,p.nk),4))
    matrices=NamedTuple{(:node,:coarse,:fine)}(ntuple(_->zeros(ComplexF64,p.r,p.r,p.nk),3))
    factors=zeros(ctx.n,p.nk)
    rows=[_thermal_measure_ring!(ctx,rules,k,result.data.I,profiles,matrices,factors) for k=1:p.nk]
    direct_error=sum(t.direct_error for t in rows)
    direct_error<=1.e-10 || throw(ArgumentError("исходный прямой интеграл не воспроизведён"))
    data=map(v->_thermal_measure_profile(ctx,v),profiles)
    potentials=map(v->v.potential,data)
    x=map(v->v.info,data)
    (;first,length,step,y)=ctx.rule
    contacts=(;chain.periods,chain.left,chain.right,chain.hop)
    radial_order=isnothing(ctx.radial) ? 0 : ctx.radial.order
    report=(;kind="bdd-thermal-measure-v1",status=:measured,source=:used,field=0,
        energy_unit="E0",density_unit="sheet",first,length,step,lower=ctx.lo,upper=ctx.hi,y,
        ctx.mu,kT,stencil=area_stencil,ctx.limiter,workers,contacts,radial_order,rules,rows,x...,
        direct_error,thermal_error=sum(t.thermal_error for t in rows),
        profile_error=sum(t.profile_error for t in rows),matrix_error=maximum(t.matrix_error for t in rows))
    return (;report,profiles,matrices,factors,potentials)
end
