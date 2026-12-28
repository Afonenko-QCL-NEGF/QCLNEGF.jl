module LinkedModularPhaseTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const nodes = [-.34,.19]
const weights = [.4,.6]

@testset "Почти параллельные невязки Андерсона" begin
    for scale in (1.,1.e-10)
        d = scale .* [1.0001,1.]
        G = d*d'
        old = LT._field_anderson_solution(G)
        trial = LT._field_regularized_solution(G)
        @test old.peak>50 && old.coeff==[0.,1.]
        @test trial.regularized && trial.raw_peak==old.peak
        @test trial.ridge>old.ridge && trial.peak==maximum(abs,trial.coeff)<=50.
        @test sum(trial.coeff)≈1 atol=1e-12
        @test abs(dot(trial.coeff,d))<abs(d[end])
    end
    G = [1. 0.;0. 2.]
    @test LT._field_regularized_solution(G).coeff==LT._field_anderson_solution(G).coeff
end

@testset "Слабая линия при округлении ширины в обе стороны" begin
    for (w,f,adjust) in (
        ([1.3376852208508663,.8497639422804122],
            [.0001138260095611291,1.871487580420071e-5],prevfloat),
        ([1.8142118693961533,.43285127490418396],
            [.00013106046637012276,2.165753348555274e-6],nextfloat))
        # На первом узле w−small находится между соседними Float64.
        n = reshape(copy(f),1,1,1,2)
        p = reshape(w-f,1,1,1,2)
        x = (;n,p,U=[0.],mu=0.,nodes=[-.25,.25],weights=[.5,.5])
        m = LT._modular_phase_mean(x)
        s = w[1]*(m.n[1]/(m.n[1]+m.p[1]))
        @test (w[1]-s)+s!=w[1]
        @test abs((w[1]-(w[1]-s))/s-1)>1.e-12
        for (u,v) in ((n,p),(p,n))
            y = (;x...,n=copy(u),p=copy(v))
            old = LT._modular_phase_mean(y)
            LT._modular_phase_fixed!(y,old)
            new = LT._modular_phase_mean(y)
            @test minimum((y.n[1],y.p[1]))==adjust(s)
            @test vec(y.n+y.p)==w
            @test new.n≈old.n rtol=4eps()
            @test new.p≈old.p rtol=4eps()
        end
    end
end

function problem(shift;target=nothing,depth=3)
    (;phys,s) = joint_grid()
    if !isnothing(target)
        donor = target/(phys.f_ion*s.L₀_m^2)*u"m^-2"
        phys = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(phys,k)
            for k in fieldnames(PhysicalParameters))...)
    end
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    return LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(:M5);shift,periods=3,workers=1,max_bytes=2^27,history=depth,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

seed(q) = LT.linked_modular_seed(q;width=.09,mu=.031,potential=[.017,-.003,-.014])

# Прямая сумма Коши, включая оба внешних конца без ширины.
function reference(q,x)
    (;nz,ne,nk) = q.op
    pad = q.pad
    r = zeros(ComplexF64,nz,ne+2pad,nk,length(x.nodes))
    width = x.n+x.p
    for a in eachindex(x.nodes), k in 1:nk, e in 1-pad:ne+pad, i in 1:nz
        for b in eachindex(x.nodes), j in 1:ne
            z = (e-j)+x.nodes[a]
            r[i,e+pad,k,a] += width[i,j,k,b]*log(abs((z-x.bounds[b])/(z-x.bounds[b+1])))/(2π)
        end
        if 1<=e<=ne
            r[i,e+pad,k,a] -= .5im*width[i,e,k,a]
        end
    end
    return r
end

@testset "Одна причинная дисперсия и две независимые инжекции" begin
    q = problem(1)
    x = seed(q)
    v = LT.linked_modular_phase_state(q,x,nodes,weights)
    old = deepcopy(v)
    step = LT.linked_modular_phase_step(q,v;check_pairs=true)
    @test isequal(v,old) && step.fresh.mu==v.mu
    @test LT.linked_modular_phase_capabilities().version==1
    @test all(r->maximum(abs,r.collisions)<1e-6,step.rows)
    metric = LT._modular_newton_metric(q,v,step.fresh)
    pack(u) = LT._modular_newton_pack(metric,u)
    z = pack(v)
    @test length(z)==2length(v.n)+length(v.U)
    recovered = LT._modular_newton_unpack(metric,z)
    for name in (:n,:p,:U)
        @test recovered[name]≈v[name]
    end
    @test step.phase_audit.residual≈norm(pack(step.fresh)-z)
    @test step.phase_audit_metric===:ring_phase_weighted
    @test step.jump_mixed==step.metrics.jump
    @test metric.n[end]/metric.n[q.op.nk]≈sqrt(weights[2]/weights[1])
    # Одинаковое изменение на одной из фаз. Андерсон видит одну
    # и ту же длину, а аудит — отношение корней из весов.
    X = LT._ModularPhaseMix(v,1,nothing)
    scale = LT._field_history(X).scale
    lengths = map(1:2) do a
        shifted = deepcopy(v)
        shifted.n[1,1,1,a] += 1.
        Y = LT._ModularPhaseMix(shifted,1,nothing)
        d,_ = LT._field_mix_input(X,Y,scale,.5)
        return (;mix=norm(d),audit=norm(pack(shifted)-z))
    end
    @test lengths[1].mix≈lengths[2].mix
    @test lengths[2].audit/lengths[1].audit≈sqrt(weights[2]/weights[1])
    @test_throws DimensionMismatch LT._modular_newton_unpack(metric,z[2:end])
    @test_throws DimensionMismatch pack((;v...,p=v.p[:,:,:,1]))
    @test_throws ArgumentError LT._modular_newton_metric(q,v,(;v...,weights=reverse(weights)))
    probe = deepcopy(v)
    probe.n[end] *= 2
    @test LT._modular_phase_audit(q,v,probe).n>0
    direct = [LT.linked_modular_cell_phase(q,x,t;balance=true) for t in nodes]
    for key in (:G,:L,:P,:face_current)
        @test step.data[key]≈sum(weights[a]*direct[a][key] for a in 1:2) rtol=2e-10 atol=2e-10
    end
    for a in 1:2
        d = direct[a]
        op = LT._modular_cell_problem(q,nodes[a]).op
        pair = LT.linked_modular_scatter(op,d.L,d.P)
        for k in 1:op.nk, e in 1:op.ne
            for key in (:n,:p)
                @test step.fresh[key][:,e,k,a]≈real.(diag(pair[key][:,:,e,k])) rtol=2e-10 atol=2e-12
            end
        end
    end
    @test sum(step.energy.powers)≈step.energy.balance.fresh atol=5e-8 rtol=2e-10
    @test step.profile≈sum(r.weight*r.profile for r in step.rows) atol=2e-12
    y = step.fresh
    @test LT.linked_modular_phase_sigma(q,y)≈reference(q,y) atol=2e-12 rtol=2e-12
    avg = LT.linked_modular_phase_control(q,y;transfer=:mean)
    fixed = LT.linked_modular_phase_control(q,y;transfer=:fixed_width)
    @test fixed.n+fixed.p==y.n+y.p
    @test avg.n[:,:,:,1]==avg.n[:,:,:,2] && avg.p[:,:,:,1]==avg.p[:,:,:,2]
    @test LT._modular_phase_mean(fixed).n≈LT._modular_phase_mean(y).n rtol=2e-13
    @test LT._modular_phase_mean(fixed).p≈LT._modular_phase_mean(y).p rtol=2e-13
    @test avg.U==fixed.U==y.U && avg.mu==fixed.mu==y.mu
    next = LT.linked_modular_phase_step(q,y)
    control = LT.linked_modular_phase_step(q,avg)
    @test norm(next.kinetics.L-control.kinetics.L)>1e-8*norm(next.kinetics.L)
    @test norm(next.kinetics.P-control.kinetics.P)>1e-8*norm(next.kinetics.P)
    @test next.kinetics.sigma≈reference(q,y)[:,2:end-1,:,:] rtol=2e-12
    @test norm(next.mass[:,:,1]-I)/sqrt(q.op.nz)≈next.window.by_ring[1] rtol=1e-12
    second = LT.linked_modular_phase_exchange(q,y)
    @test second.state.n+second.state.p==y.n+y.p
    @test second.report.number≈next.metrics.I rtol=2e-10
    @test LT.linked_modular_phase_step(q,second.state).metrics.I≈next.metrics.I rtol=2e-10
    prep = LT.linked_modular_phase_prepare(q,y;prepare=:damped,steps=2)
    @test prep.state.mu==y.mu && !isempty(prep.records)
    history = LT.linked_modular_phase_prepare(q,y;prepare=:damped,steps=3,depth=3)
    @test history.anderson_metric===:unweighted
    @test length(last(history.records).mixing.coeff)==3
    explicit = LT.linked_modular_phase_prepare(problem(q.line.shift;depth=0),y;
        prepare=:damped,steps=3,depth=3)
    @test explicit==history
    compact = LT.linked_modular_phase_prepare(q,y;prepare=:damped,steps=3,depth=3,real_history=true)
    for k in (:n,:p,:U)
        @test compact.state[k]≈history.state[k] rtol=1e-10 atol=1e-14
    end
    @test_throws ArgumentError LT.linked_modular_phase_prepare(q,y;prepare=:damped,real_history=true,depth=0)
    @test_throws ArgumentError LT.linked_modular_phase_prepare(q,y;prepare=:damped,depth=25)
    budget = LT.linked_modular_phase_budget(q.op.nz,q.op.ne,q.op.nk,q.pad,q.workers,
        length(y.nodes);history=3)
    short = (;q...,max_bytes=q.storage.required_bytes+budget.extra_bytes-1)
    @test_throws ArgumentError LT.linked_modular_phase_prepare(short,y;prepare=:damped,depth=3)
    @test LT.linked_modular_phase_prepare(short,y;prepare=:damped,steps=3,
        depth=3,real_history=true)==compact
    mixed = raw = nothing
    # Шесть одинаковых входов с вытеснением старых записей.
    for i in 1:6
        z = LT.linked_modular_phase_step(q,y).fresh
        t,raw,info = LT._modular_phase_trial(q,y,z,raw,.5,false;depth=3,regularize=true)
        u,mixed,small = LT._modular_phase_trial(q,y,z,mixed,.5,false;
            depth=3,regularize=true,real_history=true)
        @test all(isreal,raw.residual[end]) && real.(raw.residual[end])==mixed.residual[end]
        @test raw.gram≈mixed.gram rtol=1e-12
        @test info.coeff≈small.coeff rtol=1e-9
        @test u.n≈t.n && u.p≈t.p && u.U≈t.U
        y = z
    end
    y = step.fresh
    # Отрицательный контроль привязки p к своей фазе.
    wrong = (;y...,p=reverse(y.p;dims=4))
    @test !isapprox(LT.linked_modular_phase_sigma(q,wrong),reference(q,y);rtol=1e-8)
    @test_throws ArgumentError LT.linked_modular_phase_state(q,x,[.1,.2],weights)
    @test_throws ArgumentError LT.linked_modular_phase_step(q,(;y...,bounds=[-.5,0.,.5]))
    @test_throws ArgumentError LT.linked_modular_phase_step(q,(;y...,p=-y.p))
    @test_throws ArgumentError LT.linked_modular_phase_prepare(q,v;prepare=:thermal)
    @test_throws ArgumentError LT.linked_modular_phase_step((;q...,max_bytes=q.storage.required_bytes),y)
end

@testset "Одна μ при заполнении до усреднения" begin
    q = problem(0)
    x = seed(q)
    mu = .017
    occupied = 0.
    centre = 0.
    for (t,w) in zip(nodes,weights)
        v = LT.linked_modular_cell_phase(q,x,t)
        for k in 1:q.op.nk, e in 1:q.op.ne
            z = w*q.units.spin*q.op.wk[k]*q.op.step*real(tr(v.L[:,:,e,k]+v.P[:,:,e,k]))/(2π)
            occupied += z/(1+exp((q.op.en[e]+t*q.op.step-mu)/q.op.kT))
            centre += z/(1+exp((q.op.en[e]-mu)/q.op.kT))
        end
    end
    @test abs(occupied-centre)>1e-8*occupied
    # В M5 изменение дозы не меняет ни одно ядро рассеяния.
    z = problem(0;target=occupied)
    start = LT.linked_modular_phase_state(z,x,nodes,weights)
    prep = LT.linked_modular_phase_prepare(z,start;steps=1,blend=.5)
    @test prep.state.mu≈mu atol=2e-10
    @test prep.records[1].metrics.I≈1. atol=2e-10
    for (a,t) in enumerate(nodes),e in 1:q.op.ne
        u,v = prep.state.n[:,e,:,a],prep.state.p[:,e,:,a]
        f = inv(1+exp((q.op.en[e]+t*q.op.step-prep.state.mu)/q.op.kT))
        @test u≈f*(u+v) atol=2e-14 rtol=2e-14
    end
    free = LT.linked_modular_phase_step(z,prep.state;check_pairs=true)
    @test free.fresh.mu==prep.state.mu && free.metrics.kms<=1e-10
    @test maximum(r.kms for r in free.rows)<=1e-10
    @test_throws ArgumentError LT.linked_modular_phase_exchange(z,prep.state)
    @test_throws ArgumentError LT.linked_modular_phase_prepare(z,prep.state;prepare=:transfer)
end

@testset "Перенос между блоками использует тот же шов и полную пару" begin
    q = problem(1)
    v = LT.linked_modular_phase_state(q,seed(q),nodes,weights)
    x = LT.linked_modular_phase_step(q,v).fresh
    obs = LT.linked_modular_phase_step(q,x).kinetics
    (;ne,nk,nz,wk,terms) = q.op
    seam = fill(NaN,ne,nk,length(nodes))
    data = LT._modular_phase_response(q,x,LT.linked_modular_phase_sigma(q,x);seam)
    @test seam≈obs.face_current[end,:,:,:] atol=2e-10 rtol=2e-10
    @test data.L≈obs.L && data.P≈obs.P
    flux = LT._modular_phase_flux(q,data,weights,seam)
    @test !isempty(flux.cuts)
    for (j,o) in enumerate(flux.cuts)
        edge = sum(weights[a]*wk[k]*obs.face_current[1,o+1,k,a] for a in 1:2,k in 1:nk)
        u,d = max(edge,0.),max(-edge,0.)
        for t in terms, (r,m) in enumerate(t.shifts), e in o-m+1:o
            for k in 1:nk, l in 1:nk, a in 1:2, i in 1:nz
                pair = LT._la_pair(t.rings.group[k],t.rings.group[l])
                w = wk[k]*wk[l]*weights[a]*t.covariance[i,1,r,pair]
                u += w*t.absorption[r]*obs.L[i,e,k,a]*obs.P[i,e+m,l,a]
                d += w*t.emission[r]*obs.P[i,e,k,a]*obs.L[i,e+m,l,a]
            end
        end
        @test flux.up[j]≈u rtol=2e-10 atol=1e-14
        @test flux.down[j]≈d rtol=2e-10 atol=1e-14
    end
    # Нижний тестовый лист выбирается по известной положительной мере.
    amount = sum(LT._modular_phase_profile(q,data.L,weights))*q.units.target_dimless
    z = problem(1;target=amount)
    old = data.L+data.P
    LT._modular_phase_balance!(z,data,weights,seam)
    @test data.L+data.P≈old rtol=1e-14
    @test minimum(data.L)>=0 && minimum(data.P)>=0
    @test sum(LT._modular_phase_profile(z,data.L,weights))≈1. atol=2.e-12
    prep = LT.linked_modular_phase_prepare(z,x;prepare=:transfer,steps=3,flux_steps=1)
    @test prep.records[1].metrics.flux_peak>=0.
    @test all(r->!haskey(r.metrics,:flux_peak),prep.records[2:end])
    @test prep.records[2].mixing.coeff==[1.]
    alternate = LT.linked_modular_phase_prepare(z,x;prepare=:transfer,steps=3,flux_steps=1,
        number_transfer=:odds)
    @test first(alternate.records)==first(prep.records)
    @test all(r->haskey(r.metrics,:odds_offset) && abs(r.metrics.after-1.)<1.e-10,alternate.records[2:end])
    @test all(r->!haskey(r.metrics,:odds_offset),prep.records)
    @test_throws ArgumentError LT.linked_modular_phase_prepare(z,x;prepare=:damped,number_transfer=:odds)
    @test_throws ArgumentError LT.linked_modular_phase_prepare(z,x;prepare=:transfer,number_transfer=:auto)
    # Последний скаляр попадает в норму, но не в пробу. Вытеснение
    # старого столбца должно сохранять порядок остатков и коэффициентов.
    ordinary = LT.linked_modular_phase_prepare(z,x;prepare=:transfer,steps=3,flux_steps=1,
        depth=3,real_history=true,regularize=true)
    numbered = LT.linked_modular_phase_prepare(z,x;prepare=:transfer,steps=3,flux_steps=1,
        depth=3,real_history=true,regularize=true,number_metric=true)
    @test first(ordinary.records)==first(numbered.records)
    @test ordinary.records[2].metrics==numbered.records[2].metrics
    @test numbered.anderson_metric===:unweighted_with_number
    @test all(v->!haskey(v.mixing,:number_prediction),ordinary.records)
    @test length(numbered.records)==length(ordinary.records)==3
    for j in 2:length(numbered.records)
        v = numbered.records[j]
        coeff = v.mixing.coeff
        @test length(coeff)==min(j-1,3)
        ds = [row.metrics.before-1. for row in numbered.records[j+1-length(coeff):j]]
        @test v.mixing.number_prediction≈dot(coeff,ds) atol=1e-14
    end
    # На тесном окне для z после продолжения может не хватить всей
    # спектральной массы. Проверяем вытеснение в истории на одной
    # общей последовательности прямых состояний без нормировки.
    y = x
    window = sparse_window = nothing
    dates = Int[]
    selected = [[1],[1,2],[1,2,3],[1,3,4],[3,4,5],[3,5,6]]
    numbers = Float64[]
    raw = Vector{Float64}[]
    probes = Vector{Float64}[]
    for j in 1:6
        step = LT.linked_modular_phase_step(q,y)
        number = sum(LT._modular_phase_profile(q,step.kinetics.L,weights))-1.
        push!(numbers,number)
        t,window,info = LT._modular_phase_trial(q,y,step.fresh,window,.5,false;
            regularize=true,depth=3,real_history=true,number)
        expected = numbers[max(1,j-2):j]
        @test length(info.coeff)==length(expected)
        @test last.(window.residual)==expected
        @test info.number_prediction≈dot(info.coeff,expected) rtol=1e-12 atol=1e-14
        @test all(isfinite,t.n) && all(isfinite,t.p)
        push!(raw,copy(last(window.residual)))
        push!(probes,copy(last(window.trial)))
        use = LT._modular_phase_window!(sparse_window,dates,3,j+16,16)
        @test use==selected[j].+16
        candidate,sparse_window,mix = LT._modular_phase_trial(q,y,step.fresh,sparse_window,.5,false;
            regularize=true,depth=3,real_history=true,number)
        @test sparse_window.residual==raw[selected[j]]
        @test sparse_window.trial==probes[selected[j]]
        @test sparse_window.gram≈[dot(u,v) for u in raw[selected[j]],v in raw[selected[j]]] rtol=1e-14
        @test mix.number_prediction≈dot(mix.coeff,numbers[selected[j]]) rtol=1e-12 atol=1e-14
        if j<=3
            @test t==candidate && info==mix
        end
        y = step.fresh
    end
    spaced = LT.linked_modular_phase_prepare(z,x;prepare=:transfer,steps=3,flux_steps=1,
        depth=3,real_history=true,regularize=true,spaced_history=true)
    @test spaced.state==ordinary.state
    @test !haskey(spaced.records[1].mixing,:history_steps)
    @test [r.mixing.history_steps for r in spaced.records[2:end]]==[[2],[2,3]]
    @test all(r->!haskey(r.mixing,:history_steps),ordinary.records)
    @test_throws ArgumentError LT.linked_modular_phase_prepare(z,x;prepare=:transfer,steps=3,
        depth=2,real_history=true,spaced_history=true)
    @test_throws ArgumentError LT.linked_modular_phase_prepare(z,x;prepare=:transfer,steps=3,
        depth=3,real_history=false,spaced_history=true)
    plain = LT._ModularPhaseMix(x,z.workers,nothing)
    plus = LT._ModularPhaseMix(x,z.workers,.42)
    out = LT._ModularPhaseMix(ordinary.state,z.workers,nothing)
    scale = LT._field_history(plain).scale
    d,v = LT._field_mix_input(plain,out,scale,.5)
    e,w = LT._field_mix_input(plus,out,scale,.5)
    @test v==w && e==[d;.42]
    @test dot(e,e)≈dot(d,d)+.42^2
    @test_throws ArgumentError LT.linked_modular_phase_prepare(z,x;prepare=:transfer,number_metric=true)
    @test_throws ArgumentError LT.linked_modular_phase_prepare(z,x;prepare=:damped,
        real_history=true,depth=2,number_metric=true)
    # Обе стороны имеют известное решение, один множитель на все пары и фазы.
    target = .4*sum(LT._modular_phase_profile(q,old,weights))*q.units.target_dimless
    control = problem(1;target)
    for f in (.2,.4,.7)
        probe = (;L=f.*old,P=(1-f).*old)
        before = sum(LT._modular_phase_profile(control,probe.L,weights))
        info = LT._modular_phase_charge_odds!(control,probe,weights,before)
        @test info.odds_offset≈log((.4/.6)*((1-f)/f)) atol=1e-12
        @test probe.L ≈ 0.4 .* old rtol=1e-12
        @test probe.P ≈ 0.6 .* old rtol=1e-12
        @test probe.L+probe.P≈old rtol=1e-14
    end
    missing = (;L=zero(old),P=copy(old))
    @test_throws ArgumentError LT._modular_phase_charge_odds!(control,missing,weights,0.)
    @test iszero(missing.L) && missing.P==old
    @test_throws ArgumentError LT.linked_modular_phase_prepare(z,x;prepare=:transfer,steps=1,flux_steps=1)
    @test_throws ArgumentError LT.linked_modular_phase_prepare(z,x;prepare=:damped,steps=3,flux_steps=1)
end

@testset "Непрерывная причинная Γ, включая оба дополнения" begin
    q = problem(1)
    x = seed(q)
    @test_throws ArgumentError LT.linked_modular_phase_state(q,x,nodes,weights;degree=7)
    a = 3
    for degree in (1,3,7,11)
        v = LT.linked_modular_phase_state(q,x,[-1/3,0.,1/3],fill(1/3,3);degree)
        W = LT._modular_bernstein_matrix(degree)
        @test maximum(abs,W*ones(degree+1) .- 1)<1e-14
        r = degree÷2
        y = collect(-r:r+1)
        for t in (0.,.17,.51,.89,1.)
            B = [binomial(degree,k)*t^k*(1-t)^(degree-k) for k in 0:degree]
            @test dot(B,W*(y.^min(3,degree)))≈t^min(3,degree) atol=2e-13
        end
        pulse = zeros(22)
        pulse[10] = 1.
        C = LT._modular_bernstein_coeff!(zeros(21,degree+1),pulse,W)
        @test minimum(C)>=0 && C[:,1]==pulse[1:end-1] && C[:,end]==pulse[2:end]
        # Независимый интеграл линейной функции, постоянной на концевых половинах.
        m = q.op.ne*a
        for e in 1:q.op.ne, j in 1:a
            v.n[:,e,:,j] .= .04
            v.p[:,e,:,j] .= .03+.0008*((e-1)*a+j-1)
        end
        sigma = LT.linked_modular_phase_sigma(q,v)
        fft = LT._modular_phase_fft(q,v)
        @test q.op.nk>1 && LT._modular_phase_sources(v)==([1],ones(Int,q.op.nk))
        @test isequal(LT._modular_phase_sigma(q,v,fft;reuse_pairs=true),sigma)
        for k in (:n,:p)
            check = deepcopy(v)
            check[k][end,end,2,end] = nextfloat(check[k][end,end,2,end])
            @test first(LT._modular_phase_sources(check))==[1,2]
            @test isequal(LT._modular_phase_sigma(q,check,fft;reuse_pairs=true),
                LT._modular_phase_sigma(q,check,fft))
        end
        l = LT.linked_modular_phase_prepare(q,v;steps=2,prepare=:damped)
        r2 = LT.linked_modular_phase_prepare(q,v;steps=2,prepare=:damped,reuse_pairs=true)
        @test isequal(l,r2)
        tracked = LT.linked_modular_phase_prepare(q,v;steps=2,prepare=:damped,
            reuse_pairs=true,report_usage=true)
        @test isequal(tracked.state,r2.state)
        @test first(tracked.records).usage==(;reused_pairs=q.op.nk-1,common_la_calls=0,blocked_la_calls=0)
        @test !haskey(first(r2.records),:usage)
        @test_throws ArgumentError LT.linked_modular_phase_prepare(q,v;steps=0,
            prepare=:damped,reuse_pairs=true)
        for e in 1-q.pad:q.op.ne+q.pad, j in 1:a
            t = (e-1)*a+j-1
            g = .07+.0008t
            log0(x) = iszero(x) ? 0. : log(abs(x))
            # После вычитания g из линейной части остаётся константа.
            rho = .07*(log0(t+.5)-log0(t))+(g*(log0(t)-log0(t-m+1))-.0008*(m-1))+
                (.07+.0008*(m-1))*(log0(t-m+1)-log0(t-m+.5))
            expected = complex(rho/(2π),0<=t<m ? -.5g : 0.)
            @test maximum(abs,sigma[:,e+q.pad,:,j] .- expected)<4e-14
        end
        step = LT.linked_modular_phase_step(q,v;check_pairs=true)
        @test step.fresh.degree==degree
        @test step.kinetics.sigma==sigma[:,q.pad+1:q.pad+q.op.ne,:,:]
        @test norm(reference(q,v)-sigma)>1e-5
    end
end

end
