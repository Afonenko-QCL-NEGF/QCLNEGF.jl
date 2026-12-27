module LinkedModularResolvedControlTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const opts = (;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.,vertex=:cell)
const compare_la = LT.linked_modular_resolved_control

function fixture(id,m,s)
    c = joint_grid()
    phys,scales = c.phys,c.s
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=4,k_max=1.6u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    grids = build_grids(phys,n,scales)
    faces = [0.;cumsum(grids.wˣ)] .* (1e9scales.L₀_m)
    @test faces≈[0.,3.,7.,10.] atol=16eps(Float64)*10
    @test faces[2:3]≈ustrip.(u"nm",phys.interfaces) atol=16eps(Float64)*10
    base = LT.linked_modular_problem(phys,n,scales,grids,build_profiles(phys,n,scales,grids),
        LT.linked_modular_model(id);shift=m,periods=3,workers=1,max_bytes=2^28,la_options=opts)
    inherited = LT.linked_modular_offgrid(base,s)
    q = LT.linked_modular_resolved_la(inherited,phys;la_options=opts)
    x = LT.linked_modular_seed(q;width=.09,mu=.071,potential=[.017,-.003,-.014])
    for k in 1:q.op.nk,e in 1:q.op.ne,i in 1:q.op.nz
        common = 1+.17sin(.27*e+.53i+.21k)
        split = iszero(m) ? 0. : .09cos(.42*e-.2i)
        x.n[i,i,e,k] *= common+split
        x.p[i,i,e,k] *= common-split
    end
    r = LT.linked_modular_step(q,x;check_pairs=true)
    return (;base,inherited,q,r)
end

function check_gap(q,g,a,b)
    (;op,units) = q
    function distance(A,B)
        total(X) = sum(op.wk[k]*norm(X[:,:,:,k])^2 for k in 1:op.nk)
        return sqrt(total(A-B)/max(total(A),total(B),floatmin(Float64)))
    end
    @test g.number==b.metrics.I-a.metrics.I
    @test g.current==norm(a.moments.current-b.moments.current,Inf)
    @test g.potential==norm(a.fresh.U-b.fresh.U,Inf)
    @test g.power==abs(b.metrics.fresh-a.metrics.fresh)
    for key in (:G,:L,:P)
        @test g[key]≈distance(a.data[key],b.data[key]) rtol=2.e-12
    end
    @test g.fresh_n≈distance(a.fresh.n,b.fresh.n) rtol=2.e-12
    @test g.fresh_p≈distance(a.fresh.p,b.fresh.p) rtol=2.e-12
    @test g.used_n≈distance(a.used.n,b.used.n) rtol=2.e-12
    @test g.used_p≈distance(a.used.p,b.used.p) rtol=2.e-12
    d = a.data.L-b.data.L
    area = sum(op.wk[k]*norm(real.(diag(d[:,:,e,k])),1) for k in 1:op.nk,e in 1:op.ne)
    @test g.profile≈area*op.step*units.spin/(2π*units.target_dimless) rtol=2.e-12
end

# Знаковая мощность замены LA непосредственно из обеих разностей инжекций
# на общем отклике. При тепловом заполнении она может быть почти нулевой,
# поэтому оцениваем округление до вычитания встречных потоков.
function signed_exchange(q,a,b)
    (;op,line,units) = q
    @test a.data===b.data && a.used===b.used
    power = scale = 0.
    for k in 1:op.nk,e in 1:op.ne,i in 1:op.nz
        w = units.spin*op.wk[k]*op.step*units.current_scale/(2π)
        w *= (op.en[e]-line.voltage/2)*units.energy_scale_eV
        j = CartesianIndex(i,i,e,k)
        L,P = real(a.data.L[j]),real(a.data.P[j])
        dn = real(b.fresh.n[j]-a.fresh.n[j])
        dp = real(b.fresh.p[j]-a.fresh.p[j])
        power += w*(dn*P-dp*L)
        scale += abs(w)*((abs(a.fresh.n[j])+abs(b.fresh.n[j]))*abs(P)+
                         (abs(a.fresh.p[j])+abs(b.fresh.p[j]))*abs(L))
    end
    rounding = 16eps(Float64)*op.nz*op.ne*op.nk*scale
    @test abs(power-(b.metrics.fresh-a.metrics.fresh))<=rounding
    @test abs(power-(b.channels.acoustic.power-a.channels.acoustic.power))<=rounding
    return power,rounding
end

@testset "Разделение меры, LA и источников на одном физическом окне" begin
    common = ((id,m,3) for id in (:M5,:M6,:M7,:M8) for m in (1,0,-1))
    previous = ((:M8,0,5),(:M5,4,5),(:M8,-4,3))
    for (id,m,s) in Iterators.flatten((common,previous))
        (;base,inherited,q,r) = fixture(id,m,s)
        saved = deepcopy(r)
        (;centres,transfer,rebuilt,retained,info) = compare_la(base,inherited,q,r)
        @test saved==r
        @test keys(info)==(:integral,:exchange,:sources,:dispersion,:exchange_actual,:sources_inherited)
        @test q.la_plan.pair_version===1
        @test q.line.shift==s*m && q.pad==s*base.pad
        @test q.groups.groups==1 && inherited.groups.groups==s
        # Прежний контроль на том же входе и полный независимый шаг
        # с уточнённой LA. Повторные решения нужны только в этом тесте.
        unmodified = LT.linked_modular_step(inherited,r.used;check_pairs=true)
        ref = LT.linked_modular_offgrid_control(base,inherited,unmodified)
        direct = LT.linked_modular_step(q,transfer.used;check_pairs=true)
        @test centres==ref.centres && transfer==ref.transfer
        @test info.integral==ref.info.integral && info.dispersion==ref.info.dispersion
        @test info.dispersion>0
        @test rebuilt==direct && retained==unmodified
        @test keys(r.channels)==keys(retained.channels)==q.op.channels
        @test transfer.data.G===rebuilt.data.G && retained.data.G===r.data.G
        @test info.sources_inherited==ref.info.sources
        @test transfer.used.U==r.used.U==centres.used.U
        @test transfer.profile==rebuilt.profile && transfer.moments.current==rebuilt.moments.current
        @test transfer.window==rebuilt.window && transfer.fresh.U==rebuilt.fresh.U
        @test unmodified.data==r.data && unmodified.profile==r.profile
        @test unmodified.fresh.U==r.fresh.U
        for c in q.op.channels
            @test (transfer.channels[c]==rebuilt.channels[c])==(c!==:acoustic)
            @test (retained.channels[c]==r.channels[c])==(c!==:acoustic)
        end
        for key in (:number,:profile,:current,:potential,:G,:L,:P,:used_n,:used_p)
            @test iszero(info.exchange[key])
            @test iszero(info.exchange_actual[key])
            @test info.sources_inherited[key]==info.sources[key]
        end
        @test info.exchange.fresh_n>0 && info.exchange.fresh_p>0
        @test info.exchange_actual.fresh_n>0 && info.exchange_actual.fresh_p>0
        @test info.sources.used_n>0 && info.sources.used_p>0
        check_gap(q,info.exchange,transfer,rebuilt)
        check_gap(q,info.sources,rebuilt,r)
        check_gap(q,info.exchange_actual,unmodified,r)
        check_gap(q,info.sources_inherited,transfer,unmodified)

        # По двум путям от исходной LA на Y до новой LA на X складываются
        # сами приращения. Нормы пар и модуль мощности такой связи не имеют.
        @test info.exchange.number+info.sources.number==
            info.sources_inherited.number+info.exchange_actual.number
        for key in (:n,:p)
            a,b,c,d = map(t->t.fresh[key],(transfer,rebuilt,retained,r))
            @test norm(((b-a)+(d-b))-((c-a)+(d-c)))<=8eps(Float64)*sum(norm,(a,b,c,d))
        end
        dy,ey = signed_exchange(q,transfer,rebuilt)
        dx,ex = signed_exchange(q,retained,r)
        first_la = dy+(r.metrics.fresh-rebuilt.metrics.fresh)
        last_la = (retained.metrics.fresh-transfer.metrics.fresh)+dx
        @test abs(first_la-last_la)<=ey+ex
        @test transfer.data.G[:,:,s÷2+1:s:end,:]≈centres.data.G rtol=2.e-10
        if iszero(m)
            @test maximum(a->a.metrics.kms,(centres,transfer,rebuilt,retained,r))<=1.e-10
            width = repeat(centres.used.n+centres.used.p;inner=(1,1,s,1))
            @test transfer.used.n+transfer.used.p≈width rtol=2.e-15
        else
            @test transfer.used.n==repeat(centres.used.n;inner=(1,1,s,1))
            @test transfer.used.p==repeat(centres.used.p;inner=(1,1,s,1))
        end

        # Вторая подстановка уже видит разные n,p, хотя при первом
        # сравнении на общем входе ни спектр, ни U не менялись.
        old = LT.linked_modular_step(inherited,transfer.fresh;check_pairs=true)
        new = LT.linked_modular_step(q,rebuilt.fresh;check_pairs=true)
        @test old.used.U==new.used.U
        for key in (:G,:L,:P)
            @test norm(old.data[key]-new.data[key])>0
        end
        @test norm(old.profile-new.profile,1)>0
    end
end

@testset "Отказ при подмене одной из опор или её меры" begin
    (;base,inherited,q,r) = fixture(:M8,-2,3)
    @test_throws ArgumentError compare_la(base,inherited,q,r;check_pairs=false)
    @test_throws ArgumentError compare_la(inherited,base,q,r)
    @test_throws ArgumentError compare_la(base,inherited,inherited,r)
    @test_throws ArgumentError LT.linked_modular_offgrid_control(base,q,r)
    unchecked = LT.linked_modular_step(q,r.used)
    @test_throws ArgumentError compare_la(base,inherited,q,unchecked)
    old = LT.linked_modular_step(inherited,r.used;check_pairs=true)
    @test old.data==r.data
    @test_throws ArgumentError compare_la(base,inherited,q,old)
    @test_throws ArgumentError compare_la(base,inherited,q,(;r...,radial=(;)))
    @test_throws ArgumentError compare_la(base,inherited,q,(;r...,window=nothing))
    @test_throws ArgumentError compare_la(base,inherited,q,(;r...,fresh=(;r.fresh...,mu=0.)))
    @test_throws ArgumentError compare_la(base,inherited,q,
        (;r...,metrics=(;r.metrics...,current_mean=r.metrics.current_mean+1.)))
    for key in (:used,:fresh)
        tamper = deepcopy(r)
        tamper[key].U[1] += .1
        @test_throws ArgumentError compare_la(base,inherited,q,tamper)
    end
    tamper = deepcopy(r)
    tamper.fresh.p[1] += 1.
    @test_throws ArgumentError compare_la(base,inherited,q,tamper)
    tamper = deepcopy(r)
    tamper.moments.current[1] += 1.
    @test_throws ArgumentError compare_la(base,inherited,q,tamper)
    tamper = deepcopy(r)
    tamper.data.G[1] = NaN
    @test_throws ArgumentError compare_la(base,inherited,q,tamper)
    tamper = deepcopy(r)
    tamper.data.G[1] += 1.0im
    @test_throws ArgumentError compare_la(base,inherited,q,tamper)
    tamper = deepcopy(r)
    tamper.used.n[1] += .2
    @test_throws ArgumentError compare_la(base,inherited,q,tamper)
    c = r.channels.acoustic
    mismatched = (;c...,pairs=(;c.pairs...,emission=c.pairs.emission*2+1.))
    @test_throws ArgumentError compare_la(base,inherited,q,
        (;r...,channels=(;r.channels...,acoustic=mismatched)))

    for bad in ((;q...,pad=q.pad+1),(;q...,dispersion=:truncated),
                (;q...,line=(;q.line...,shift=-q.line.shift)),(;q...,units=(;q.units...,spin=4.)),
                (;q...,la_plan=(;q.la_plan...,pair_version=true)),
                (;q...,la_plan=(;q.la_plan...,fine_shifts=q.la_plan.fine_shifts+1)))
        @test_throws ArgumentError compare_la(base,inherited,bad,r)
    end
    limit = q.storage.required_bytes+q.la_plan.extra_bytes-1
    @test_throws ArgumentError compare_la(base,(;inherited...,max_bytes=limit),(;q...,max_bytes=limit),r)

    # Копируем всю тройку разом, чтобы сохранить общие ссылки и проверить
    # содержимое переданных оболочек, а не только идентичность массивов.
    a,b,d = deepcopy((base,inherited,q))
    d.op.terms[2].covariance[1] += 1.
    @test_throws ArgumentError compare_la(a,b,d,r)
    a,b,d = deepcopy((base,inherited,q))
    b.op.la_opened_pairs[1] += 1
    @test_throws ArgumentError compare_la(a,b,d,r)
    a,b,d = deepcopy((base,inherited,q))
    b.op.terms[1].shifts[1] += 1
    @test_throws ArgumentError compare_la(a,b,d,r)
    a,b,d = deepcopy((base,inherited,q))
    b.op.en[1] += .1*b.op.step
    @test_throws ArgumentError compare_la(a,b,d,r)
    a,b,d = deepcopy((base,inherited,q))
    a.el.grids.trusted_energy[1] = !a.el.grids.trusted_energy[1]
    @test_throws ArgumentError compare_la(a,b,d,r)
end

end
