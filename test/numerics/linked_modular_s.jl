module LinkedModularSTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const profiles_s = (
    (:S0,(:acoustic,),nothing),
    (:S1,(:LO,:acoustic),:M5),
    (:S2,(:acoustic,:impurity),nothing),
    (:S3,(:LO,:acoustic,:impurity),:M6),
    (:S4,(:LO,:acoustic,:impurity,:alloy),:M7),
    (:S5,(:LO,:acoustic,:impurity,:IFR,:alloy),:M8))
const la = (;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.,vertex=:cell)
const limit = 2^28

function fixture(cells)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=sum(cells),N_b=3,P_basis=1,N_E=21,spatial_layer_cells=cells,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [0.;cumsum(g.wˣ)] .* (1e9s.L₀_m)
    idx = 1 .+ [0;cumsum(cells)]
    @test maximum(abs,faces[idx]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[idx[2:3]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    return (;phys,n,s,g,profiles=build_profiles(phys,n,s,g))
end

function build(c,id,shift=0;representation=nothing)
    (;phys,n,s,g,profiles) = c
    model = LT.linked_modular_model(id;representation)
    args = (;shift,periods=3,phases=9,max_bytes=limit,workers=1,la_options=la)
    q = LT.linked_modular_problem(phys,n,s,g,profiles,model;args...)
    plan = LT.linked_modular_plan(phys,n,s,g,model;args...)
    @test q.storage.required_bytes<=plan.required_bytes<=limit
    @test q.units.target_dimless≈dot(g.wˣ,profiles.Nᴰ) rtol=2.e-13
    @test q.el.profiles.Nᴰ==profiles.Nᴰ
    return q,plan
end

function sample(q)
    x = LT.linked_modular_seed(q;width=.09,mu=.031,potential=collect(range(-.01,.01;length=q.op.nz)))
    # Обе использованные инжекции зависят от k. В нуле меняется только Γ.
    for k in 1:q.op.nk,e in 1:q.op.ne,i in 1:q.op.nz
        common = 1+.17sin(.27*e+.53i+.81k)
        split = iszero(q.line.shift) ? 0. : .09cos(.42*e-.2i)
        x.n[i,i,e,k] *= common+split
        x.p[i,i,e,k] *= common-split
    end
    return x
end

# Прямая сумма по исходному кольцу для каждой физической диагонали.
# Нулевая передача встречается в обеих ориентациях с половинным весом.
function one_group(q,r)
    (;op) = q
    n = zeros(ComplexF64,op.nz,op.ne)
    p = zero(n)
    for t in op.terms
        @test t.rings.blocks==[1:op.nk] && all(isone,t.rings.group)
        @test size(t.covariance)==(op.nz,1,length(t.shifts),1)
        for k in 1:op.nk,j in eachindex(t.shifts)
            m = t.shifts[j]
            for e in 1:op.ne-m,i in 1:op.nz
                w = op.wk[k]*t.covariance[i,1,j,1]
                hi,lo = w*t.emission[j],w*t.absorption[j]
                n[i,e] += hi*r.data.L[i,i,e+m,k]
                p[i,e] += lo*r.data.P[i,i,e+m,k]
                n[i,e+m] += lo*r.data.L[i,i,e,k]
                p[i,e+m] += hi*r.data.P[i,i,e,k]
            end
        end
    end
    for (key,expected) in ((:n,n),(:p,p))
        X = r.fresh[key]
        @test all(k->isequal(X[:,:,:,1],X[:,:,:,k]),2:op.nk)
        @test all(e->isdiag(view(X,:,:,e,1)),1:op.ne)
        @test [X[i,i,e,1] for i in 1:op.nz,e in 1:op.ne]≈expected rtol=3.e-12
    end
end

# Восстанавливаем одну LO из двух групп, включая обе перестановки
# радиусов между группами. Остальные механизмы сохраняются поэлементно.
function check_parent(c,id,q,r)
    base,_ = build(c,id)
    ref = LT.linked_modular_step(base,r.used;check_pairs=true)
    @test ref.data==r.data && ref.profile==r.profile && ref.fresh.U==r.fresh.U
    @test base.units==q.units && base.el.profiles.Nᴰ==q.el.profiles.Nᴰ
    @test keys(ref.channels)==keys(r.channels)
    for (a,b) in zip(base.op.terms,q.op.terms)
        @test a.channel==b.channel && a.shifts==b.shifts
        @test a.absorption==b.absorption && a.emission==b.emission
        if a.channel===:LO
            wk = base.op.wk
            weights = [sum(wk[g])/sum(wk) for g in a.rings.blocks]
            @test length(weights)==2
            u,v = weights
            C = a.covariance
            expected = u^2*C[:,1,1,1]+2u*v*C[:,1,1,2]+v^2*C[:,1,1,3]
            @test b.covariance[:,1,1,1]≈expected rtol=1.e-12
        else
            @test a.covariance==b.covariance
            @test ref.channels[a.channel]==r.channels[b.channel]
        end
    end
    @test_throws ArgumentError LT._modular_s_sources((;base...,model=q.model),r.fresh)
end

@testset "S0…S5 на девяти ячейках в четырнадцати конфигурациях" begin
    c = fixture([3,3,3])
    count = 0
    for (id,channels,parent) in profiles_s
        model = LT.linked_modular_model(id)
        @test model==LT.linked_modular_model(String(id);representation=:bdd_coordinates)
        @test model.groups===:one_per_channel && model.covariance===:D && model.la===:inelastic_paired
        @test (model.lo===:bulk_single_mode)==(:LO in channels)
        @test model.impurity==(:impurity in channels) && model.ifr==(:IFR in channels)
        @test model.alloy==(:alloy in channels)
        @test_throws ArgumentError LT._modular_choice((;model...,groups=:two_lo_one_elsewhere),2)
        @test_throws ArgumentError LT._modular_choice((;model...,la=:elastic_cutoff),2)
        @test_throws ArgumentError LT._modular_choice((;model...,covariance=:full),2)
        for (rep,modes) in ((:bdd_coordinates,0),(:wannier_5,5),(:wannier_8,8))
            if !iszero(modes) && id in (:S4,:S5)
                @test_throws ArgumentError LT.linked_modular_model(id;representation=rep)
                continue
            end
            count += 1
            q,plan = build(c,id;representation=rep)
            @test q.model==(;model...,representation=rep)
            @test q.op.channels==channels && plan.modes==modes
            @test q.op.lo_groups==q.op.other_groups==1
            @test q.op.stride==(:LO in channels ? 5 : 0)
            x = sample(q)
            @test x.n[:,:,:,1]!=x.n[:,:,:,2] && x.p[:,:,:,1]!=x.p[:,:,:,2]
            r = LT.linked_modular_step(q,x;check_pairs=true)
            @test keys(r.channels)==channels && all(t->!isnothing(t.pairs),r.channels)
            @test r.data.G[:,:,:,1]!=r.data.G[:,:,:,2]
            @test r.metrics.kms<=1.e-10 && r.metrics.jump<=1.e-10
            one_group(q,r)
            if iszero(modes)
                isnothing(parent) || check_parent(c,parent,q,r)
            else
                w = LT._modular_wfast_problem(q)
                D = LT._modular_prepare_green(w,LT._modular_prepare_sigma(q,x),x.n,x.p,x.U)
                @test D.L≈r.data.L rtol=2.e-10
                @test D.P≈r.data.P rtol=2.e-10
                if id===:S0 && modes==5
                    avg = LT.linked_modular_step(q,x;quadrature=:adaptive,cell_level=2,
                        guard_order=2,check_pairs=true)
                    @test avg.cells.direct.data.G==r.data.G
                    one_group(q,avg)
                elseif id===:S3 && modes==8
                    h = LT.linked_modular_offgrid(q,3)
                    z = LT.linked_modular_step(h,sample(h);check_pairs=true)
                    one_group(h,z)
                    @test_throws ArgumentError LT.linked_modular_resolved_la(h,c.phys;la_options=la)
                end
                @test_throws ArgumentError LT.linked_modular_resolved_la_plan(
                    LT.linked_modular_offgrid_plan(plan,q.model,3;max_bytes=limit),
                    q.model,c.phys,c.s,c.g;la_options=la,max_bytes=limit)
            end
        end
    end
    @test count==14
    @test_throws ArgumentError LT.linked_modular_model(:S6)
    @test_throws ArgumentError LT.linked_modular_model(:S0;representation=:wannier_7)
    @test_throws ArgumentError LT.linked_modular_model(:S0;representation=missing)
    @test_throws ArgumentError LT.linked_modular_model(:M5;representation=:bdd_coordinates)
end

@testset "Ранги Ванье для E0 и S0…S3" begin
    @test LT.linked_modular_model(:E0).representation===:wannier_5
    for id in (:E0,:S0,:S1,:S2,:S3)
        default = LT.linked_modular_model(id)
        for (rep,modes) in ((:wannier_11,11),(:wannier_14,14),(:wannier_17,17))
            model = LT.linked_modular_model(id;representation=rep)
            @test model==(;default...,representation=rep)
            @test LT._modular_choice(model,2).modes==modes
            @test !LT._modular_diagonal_profile(model)
        end
        for bad in (:wannier_12,11,missing)
            @test_throws ArgumentError LT.linked_modular_model(id;representation=bad)
        end
    end
    for id in (:S4,:S5,:S3IIAngle,:S3IIArea,:S3IIPairs,:M1,:M2,:M3,:M6,:M10)
        @test_throws ArgumentError LT.linked_modular_model(id;representation=:wannier_11)
    end
end

@testset "W11, W14 и W17 на одном входе, прямое обращение и полоса" begin
    c = fixture([4,7,6])
    (;phys,n,s,g,profiles) = c
    args = (;shift=7,periods=3,phases=9,max_bytes=limit,workers=1,la_options=la)
    bdd,_ = build(c,:S3,args.shift)
    x = sample(bdd)
    for (rep,modes) in ((:wannier_11,11),(:wannier_14,14),(:wannier_17,17))
        q,plan = build(c,:S3,args.shift;representation=rep)
        @test plan.modes==modes && plan.nz==17
        @test all(w->w.plan.modes==modes && w.plan.tails==1 &&
            w.plan.rank==modes*w.periods,q.line.spaces)
        @test_throws ArgumentError LT.linked_modular_plan(phys,n,s,g,q.model;
            args...,max_bytes=plan.required_bytes-1)
        @test_throws ArgumentError LT.linked_modular_plan(phys,n,s,g,q.model;args...,tails=2)
        direct = LT.linked_modular_problem(phys,n,s,g,profiles,q.model;args...,backend=:direct)
        ref = LT.linked_modular_step(direct,x;check_pairs=true)
        out = LT.linked_modular_step(q,x;check_pairs=true)
        for key in (:G,:L,:P,:face_current)
            @test isapprox(out.data[key],ref.data[key];rtol=5.e-10,atol=1.e-10)
        end
        @test out.profile≈ref.profile rtol=5.e-10
        @test out.fresh.n≈ref.fresh.n rtol=5.e-10
        @test out.fresh.p≈ref.fresh.p rtol=5.e-10
        w = LT._modular_wfast_problem(q)
        D = LT._modular_prepare_green(w,LT._modular_prepare_sigma(q,x),x.n,x.p,x.U)
        @test D.L≈out.data.L rtol=2.e-10
        @test D.P≈out.data.P rtol=2.e-10
        if modes==plan.nz
            full = LT.linked_modular_step(bdd,x;check_pairs=true)
            @test out.data.G≈full.data.G rtol=5.e-10
            @test out.profile≈full.profile rtol=5.e-10
        end
    end
    small = fixture([3,5,3])
    bad = LT.linked_modular_model(:S3;representation=:wannier_14)
    @test_throws ArgumentError LT.linked_modular_plan(small.phys,small.n,small.s,small.g,bad;args...)
end

@testset "Подцентры S, передача обеих инжекций и две меры LA" begin
    c = fixture([1,1,1])
    for (id,m,s) in ((:S1,1,3),(:S3,-1,3),(:S0,0,3),(:S2,-1,5),(:S4,1,3),(:S5,-1,3))
        base,plan = build(c,id,m)
        fine = LT.linked_modular_offgrid_plan(plan,base.model,s;max_bytes=limit)
        cost = LT.linked_modular_resolved_la_plan(fine,base.model,c.phys,c.s,c.g;
            la_options=la,max_bytes=limit)
        inherited = LT.linked_modular_offgrid(base,s)
        q = LT.linked_modular_resolved_la(inherited,c.phys;la_options=la)
        @test q.la_plan==cost && q.line.shift==m*s && q.line.spaces===base.line.spaces
        @test q.op.en[s÷2+1:s:end]==base.op.en && q.op.step==base.op.step/s
        @test q.op.stride==s*base.op.stride
        @test keys(q.model)==keys(base.model)
        for (u,v) in zip(inherited.op.terms,q.op.terms)
            @test u.channel==v.channel
            if u.channel===:acoustic
                @test u.shifts==s .* collect(0:cost.coarse_shifts)
                @test v.shifts==collect(0:cost.fine_shifts)
            else
                @test u.shifts==v.shifts && u.covariance===v.covariance
            end
        end
        x = sample(q)
        seen = NamedTuple[]
        save(i,t) = push!(seen,t)
        # Вторая свободная подстановка использует обе свежие инжекции первой.
        route = LT.linked_modular_iterate(q,x;prepare=:none,steps=0,free=2,save_step=save,
            quadrature=:adaptive,cell_level=2,guard_order=2,accelerator=:diagonal,check_pairs=true)
        @test length(seen)==2 && route.result===last(seen)
        @test seen[2].used===seen[1].fresh
        r = first(seen)
        a = LT.linked_modular_joint_control(base,inherited,q,r)
        @test a.held.used===r.used && a.held.data===r.data
        @test a.retained.used===r.used && a.retained.data===r.cells.direct.data
        @test a.info.within.used_n==a.info.within.used_p==0.
        @test a.info.exchange_integrated.G==a.info.exchange_integrated.current==0.
        for t in (r,r.cells.direct,last(seen))
            one_group(q,t)
        end
        for t in (a.held,a.retained)
            one_group(inherited,t)
        end
        if id===:S0
            thermal = LT.linked_modular_thermal_phase(inherited,a.retained)
            @test keys(thermal.actual.channels)==keys(thermal.centre.channels)==(:acoustic,)
            @test thermal.actual.kms_fresh<=1.e-10
        elseif id===:S2
            start = LT.linked_modular_phase_start(inherited,x;mode=:resolved)
            @test start.state==x
            @test keys(LT.linked_modular_phase_power(inherited,a.retained).channels)==(:acoustic,:impurity)
        end
        if id===:S1
            for key in (:n,:p)
                altered = deepcopy(r.fresh)
                altered[key][1,1,1,2] += 1.e-12
                @test_throws ArgumentError LT._modular_s_sources(q,altered)
                @test_throws ArgumentError LT.linked_modular_joint_control(
                    base,inherited,q,(;r...,fresh=altered))
            end
            # Перестановка меняет обе кинетики, но даже побитовая
            # проверка одной только ширины её не обнаруживает.
            z = deepcopy(r.fresh)
            j = argmax(abs.(z.n[:,:,:,2]-z.p[:,:,:,2]))
            z.n[j,2],z.p[j,2] = z.p[j,2],z.n[j,2]
            @test z.n+z.p==r.fresh.n+r.fresh.p
            @test_throws ArgumentError LT._modular_s_sources(q,z)
            fake = (;inherited...,model=LT.linked_modular_model(:M5))
            @test_throws ArgumentError LT.linked_modular_resolved_la(fake,c.phys;la_options=la)
            @test_throws ArgumentError LT.linked_modular_joint_control(
                base,inherited,q,(;r...,cells=(;r.cells...,direct=a.retained)))
        end
    end
end

@testset "При выключенной LO её энергия не определяет сетку LA" begin
    c = fixture([1,1,1])
    # Сетка шага 4 мэВ остаётся прежней. 21 мэВ не кратно ни h, ни h/3.
    changed = PhysicalParameters((k===:ħωᴸᴼ ? .021u"eV" : getproperty(c.phys,k)
        for k in fieldnames(PhysicalParameters))...)
    other = (;c...,phys=changed)
    for id in (:S0,:S2)
        base,_ = build(c,id)
        q,plan = build(other,id)
        @test q.op.stride==0 && !(:LO in q.op.channels)
        @test all(t->t[1].covariance==t[2].covariance,zip(q.op.terms,base.op.terms))
        fine = LT.linked_modular_offgrid_plan(plan,q.model,3;max_bytes=limit)
        nominal = LT.linked_modular_resolved_la_plan(fine,q.model,changed,c.s,c.g;
            la_options=la,max_bytes=limit)
        resolved = LT.linked_modular_resolved_la(LT.linked_modular_offgrid(q,3),changed;la_options=la)
        @test resolved.op.stride==0 && resolved.la_plan==nominal
    end
    @test_throws ArgumentError build(other,:S1)
end

end
