module LinkedModularThermalPhaseTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem(id,shift=0)
    cells = [1,1,1]
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=sum(cells),N_b=3,P_basis=1,N_E=21,spatial_layer_cells=cells,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    idx = 1 .+ [0;cumsum(cells)]
    @test maximum(abs,faces[idx]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[idx[2:3]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    model = LT.linked_modular_model(id)
    q = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),model;
        shift,periods=3,workers=1,max_bytes=2^28,phases=17,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    return q
end

const measure = LT.linked_modular_thermal_phase
saved(r) = (;r.used,r.fresh,data=(;r.data.G,r.data.L,r.data.P))

function fixture(id,factor)
    base = problem(id)
    q = LT.linked_modular_offgrid(base,factor)
    x = LT.linked_modular_seed(base;width=.09,mu=.031,potential=[.017,-.003,-.014])
    expand(A) = repeat(A;inner=(1,1,factor,1))
    flat = (;n=expand(x.n),p=expand(x.p),x.U,x.mu)
    _,thermal = LT._modular_offgrid_pair(q,flat)
    # Две независимые прямые подстановки. В первой обе инжекции строго
    # повторены. Во второй повторена только Γ, с разделением на каждой E.
    F = LT.linked_modular_step(q,flat;check_pairs=true)
    T = LT.linked_modular_step(q,thermal;check_pairs=true)
    return (;q,base,x,F,T)
end

function distance(A,B,w)
    total(X) = sum(w[k]*norm(X[:,:,:,k])^2 for k in eachindex(w))
    return sqrt(total(A-B)/max(total(A),total(B),floatmin(Float64)))
end

# Независимый расчёт на полных матрицах с прямым фононным оператором
# и буквальным распределением Ферми. В этом малом окне экспоненты конечны.
function reference(q,G,mu,s)
    (;op,units) = q
    l,p = similar(G),similar(G)
    profile = zeros(op.nz)
    for k in 1:op.nk,e in 1:op.ne
        j = (cld(e,s)-1)*s+s÷2+1
        z = (op.en[j]-mu)/op.kT
        g = G[:,:,e,k]
        a = im*(g-g')
        l[:,:,e,k] .= a ./ (1+exp(z))
        p[:,:,e,k] .= a ./ (1+exp(-z))
        w = op.step*op.wk[k]*units.spin/(2π*units.target_dimless)
        profile .+= w.*real.(diag(l[:,:,e,k]))
    end
    fresh = LT.linked_modular_scatter(op,l,p)
    channels = LT.linked_modular_power(op,l,p,fresh.by_channel;
        units.spin,units.energy_scale_eV,units.current_scale,voltage=0.,check_pairs=true)
    return (;L=l,P=p,fresh,channels,profile)
end

@testset "Проверка двух тепловых разделений одного A при нуле" begin
    for (id,s) in ((:M3,3),(:M5,3),(:M8,5))
        (;q,base,x,F,T) = fixture(id,s)
        wk = q.op.wk
        @test T.used.n+T.used.p≈F.used.n+F.used.p rtol=2.e-15
        @test T.data.G≈F.data.G rtol=2.e-10
        @test T.used.U==F.used.U && T.used.mu==F.used.mu
        for j in 1:s
            phase = (j-s÷2-1)/s
            old = LT.linked_modular_cell_phase(base,x,phase)
            for key in (:G,:L,:P)
                @test old[key]≈F.data[key][:,:,j:s:end,:] rtol=2.e-10
            end
        end
        compact = saved(T)
        retained = deepcopy(compact)
        report = measure(q,compact)
        @test retained==compact
        @test report==measure(q,T)
        @test report.ne==q.op.ne && report.factor==s && iszero(report.shift)
        @test report.mu==x.mu && report.kT==q.op.kT && report.df_max>0.
        (;actual,centre,difference,check) = report
        @test all(v->abs(v)<=1.e-10,check)
        @test actual.kms_kinetic<=1.e-10 && actual.kms_fresh<=1.e-10
        @test iszero(actual.kms_fresh_predicted)
        @test centre.kms_kinetic>1.e-10 && centre.kms_fresh>1.e-10
        @test centre.kms_fresh_centre<=1.e-10
        @test centre.kms_fresh≈centre.kms_fresh_predicted atol=2.e-13
        @test centre.kms_fresh_relative≈report.df_max atol=2.e-13
        @test actual.I≈T.metrics.I rtol=2.e-10
        @test centre.I≈F.metrics.I rtol=2.e-10
        @test actual.profile≈T.profile rtol=2.e-10
        @test centre.profile≈F.profile rtol=2.e-10
        @test difference.number≈T.metrics.I-F.metrics.I atol=2.e-10
        @test difference.profile≈T.profile-F.profile atol=2.e-10
        @test difference.profile_l1≈norm(T.profile-F.profile,1) atol=2.e-10
        a,b = reference(q,T.data.G,x.mu,1),reference(q,T.data.G,x.mu,s)
        for key in (:L,:P)
            @test difference[key]≈distance(a[key],b[key],wk) atol=2.e-13
        end
        for key in (:n,:p)
            @test difference[key]≈distance(a.fresh[key],b.fresh[key],wk) atol=2.e-13
        end
        @test difference.width≈distance(a.fresh.n+a.fresh.p,b.fresh.n+b.fresh.p,wk) atol=2.e-13
        for (row,ref) in ((actual,a),(centre,b))
            @test row.profile≈ref.profile rtol=2.e-13
            for key in (:LO,:acoustic)
                out = row.channels[key]
                direct = ref.channels[key]
                scale = max(1.,direct.gain,direct.loss)
                for k in (:gain,:loss,:collision,:collision_L1,:power,:power_L1)
                    @test out[k]≈direct[k] atol=2.e-12*scale
                end
                for k in keys(out.pairs)
                    @test out.pairs[k]≈direct.pairs[k] atol=2.e-12*scale
                end
                # Даже у ветви с неверным общим μ фазы не смешиваются:
                # при всех передачах, кратных s, оба баланса малы.
                @test abs(out.power)<=2.e-12*scale
                @test abs(out.pairs.power)<=2.e-12*scale
                @test abs(out.pairs.absorption-out.pairs.emission)<=2.e-12*scale
            end
        end
        # Если в архив попало распределение центра, его расхождение
        # с T обязано остаться видимым в исходных данных.
        frozen = measure(q,saved(F))
        @test frozen.check.kms_used>1.e-10
        @test frozen.check.kms_kinetic>1.e-10
        @test frozen.check.kms_fresh>1.e-10
        for key in (:L,:P,:n,:p,:width)
            @test frozen.check[key]≈difference[key] atol=2.e-10
        end
    end
end

@testset "Малый сигнал и компенсация вне диагонали" begin
    (;q,T) = fixture(:M8,3)
    r = saved(T)
    ref = measure(q,r)
    # Синтетическая проверка чувствительности измерителя. Все свёртки
    # линейны, поэтому одновременно масштабируем A,L,P и свежую пару.
    # Такое масштабирование само по себе не является решением Дайсона.
    f = r.fresh
    scale = 1.e-12/max(1.,norm(f.n+f.p))
    tiny = (;r.used,fresh=(;f...,n=scale*f.n,p=scale*f.p),
        data=(;G=scale*r.data.G,L=scale*r.data.L,P=scale*r.data.P))
    v = measure(q,tiny)
    @test 0<v.centre.kms_fresh<1.e-10
    @test v.centre.kms_fresh≈v.centre.kms_fresh_predicted rtol=2.e-10
    @test v.centre.kms_fresh_relative≈ref.centre.kms_fresh_relative rtol=2.e-10
    @test v.difference.L≈ref.difference.L rtol=2.e-10

    # Эрмитово меняем только недиагональные L и P с противоположными
    # знаками. Сумма, заряд и все диагональные каналы остаются прежними.
    y = deepcopy(r)
    e = q.op.ne÷2+1
    ε = minimum(a->eigmin(Hermitian(a[:,:,e,1])),(y.data.L,y.data.P))/4
    @test ε>0
    for (a,d) in ((y.data.L,ε),(y.data.P,-ε))
        a[1,2,e,1] += d
        a[2,1,e,1] += d
    end
    changed = measure(q,y)
    @test changed.check.kms_kinetic>1.e-10
    @test changed.check.L>ref.check.L && changed.check.P>ref.check.P
    @test changed.check.n==ref.check.n && changed.check.p==ref.check.p
    @test changed.actual==ref.actual && changed.centre==ref.centre
end

@testset "Границы контроля тепловых фаз" begin
    (;q,base,T) = fixture(:M5,3)
    r = saved(T)
    (;nz,ne,nk) = q.op
    budget = q.storage.required_bytes+LT.linked_modular_phase_plan(nz,ne,nk,3).extra_bytes
    @test measure((;q...,max_bytes=budget),r).factor==3
    @test_throws ArgumentError measure((;q...,max_bytes=budget-1),r)
    @test_throws ArgumentError measure(base,r)
    @test_throws ArgumentError measure(LT.linked_modular_offgrid(problem(:M5,1),3),r)
    @test_throws ArgumentError measure((;q...,dispersion=:truncated),r)
    @test_throws ArgumentError measure((;q...,model=LT.linked_modular_model(:M9)),r)
    @test_throws ArgumentError measure((;q...,offgrid=(;q.offgrid...,factor=5)),r)
    @test_throws ArgumentError measure((;q...,line=(;q.line...,backend=:direct)),r)
    @test_throws ArgumentError measure(q,(;r...,cells=(;)))
    @test_throws ArgumentError measure(q,(;r...,fresh=(;r.fresh...,mu=r.fresh.mu+.001)))
    @test_throws ArgumentError measure(q,(;r...,data=(;r.data.L,r.data.P)))
    @test_throws DimensionMismatch measure(q,(;r...,data=(;r.data...,G=r.data.G[:,:,1:3:end,:])))
    for channel in (:LO,:acoustic)
        bad = deepcopy(q)
        term = only(t for t in bad.op.terms if t.channel===channel)
        term.shifts[end] += 1
        @test_throws ArgumentError measure(bad,r)
    end
    bad = deepcopy(q)
    bad.el.grids.wᴱ[1] *= 2
    @test_throws ArgumentError measure(bad,r)
    bad = deepcopy(q)
    bad.radial.faces[2] *= .9
    @test_throws ArgumentError measure(bad,r)
    bad = deepcopy(r)
    bad.fresh.n[1,1,1,1] += 1.
    @test_throws ArgumentError measure(q,bad)
    bad = deepcopy(r)
    bad.used.p[1,2,1,1] = eps()
    @test_throws ArgumentError measure(q,bad)
    bad = deepcopy(r)
    bad.used.U[1] = Inf
    @test_throws ArgumentError measure(q,bad)
    bad = deepcopy(r)
    bad.data.G[1,1,1,1] += 1.0im
    @test_throws ArgumentError measure(q,bad)
    bad = deepcopy(r)
    bad.data.L[1] = NaN
    @test_throws ArgumentError measure(q,bad)
end

end
