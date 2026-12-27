module LinkedModularLAGroupTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const opts = (;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.,vertex=:cell)

# Шаг электрона 4 мэВ до дробления. Широкая радиальная сетка оставляет
# кинематически запрещённые пары на малых передачах тонкой сетки.
function fixture(id,m,s)
    c = joint_grid()
    phys,scales = c.phys,c.s
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=4,k_max=1.6u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    grids = build_grids(phys,n,scales)
    q0 = LT.linked_modular_problem(phys,n,scales,grids,build_profiles(phys,n,scales,grids),
        LT.linked_modular_model(id);shift=m,periods=3,workers=1,max_bytes=2^27,la_options=opts)
    return LT.linked_modular_offgrid(q0,s),phys,q0
end

# Раздельные кинетики с ненулевыми внедиагональными элементами.
# При theta=0 соблюдена KMS на каждой фактической энергии.
function kinetics(q,theta;uniform=false)
    (;op) = q
    L = zeros(ComplexF64,op.nz,op.nz,op.ne,op.nk)
    P = similar(L)
    for k in 1:op.nk,e in 1:op.ne
        f = inv(1+exp((op.en[e]-.11)/op.kT))
        fill = f+theta[mod1(e,length(theta))]*f*(1-f)
        ring = uniform ? 1 : k
        v = [(.37+.14ring+.17j+.05sin(.13*e*j))*cis(.37j*ring) for j in 1:op.nz]
        A = Hermitian(v*v')+.2I
        L[:,:,e,k] .= fill .* A
        P[:,:,e,k] .= (1-fill) .* A
    end
    return L,P
end

function probe(q,p,L,P;kwargs...)
    return LT.linked_modular_la_group(q,p,L,P;la_options=opts,kwargs...)
end

function reference_kernel(q,p;elastic=false,separate=false)
    return LT.linked_modular_kernels(p,q.el.scales,q.el.grids,q.el.profiles;
        lo=false,la=elastic ? :elastic_cutoff : :inelastic_paired,
        impurity=false,alloy=false,ifr=false,lo_groups=1,
        other_groups=separate ? q.op.nk : 1,covariance=:diagonal,
        la_options=opts,max_bytes=q.max_bytes)
end

# Полная свёртка канала и независимый явный перебор по радиусам.
# Для поглощения строим вес по закону Бозе из испускания.
function check_direct(q,op,L,P,result)
    (;nz,ne,nk,wk) = op
    (;spin,current_scale,energy_scale_eV) = q.units
    groups = q.offgrid.factor
    w = spin*current_scale*q.op.step/(2π)
    t = only(t for t in op.terms if t.channel===:acoustic)
    merged = length(t.rings.blocks)==1
    source = LT.linked_modular_scatter(op,L,P).by_channel.acoustic
    density = zeros(groups)
    power = 0.
    for e in 1:ne,k in 1:nk
        delta = w*wk[k]*real(dot(source.n[:,:,e,k],P[:,:,e,k])-dot(source.p[:,:,e,k],L[:,:,e,k]))
        density[mod1(e,groups)] += delta
        power += (op.en[e]-q.line.voltage/2)*energy_scale_eV*delta
    end
    flow = zeros(groups,groups)
    cross = 0.
    for (r,m) in enumerate(t.shifts)
        iszero(m) && continue
        u = q.op.step*m
        em = t.emission[r]
        ab = em*exp(-u/q.op.kT)
        @test t.absorption[r]≈ab rtol=2.e-13
        for e in 1:ne-m
            a,b = mod1(e,groups),mod1(e+m,groups)
            a==b && continue
            for i in 1:nk,j in 1:nk,z in 1:nz
                pair = merged ? 1 : min(i,j)+max(i,j)*(max(i,j)-1)÷2
                v = w*wk[i]*wk[j]*t.covariance[z,1,r,pair]
                up = v*ab*real(L[z,z,e,i]*P[z,z,e+m,j])
                down = v*em*real(L[z,z,e+m,j]*P[z,z,e,i])
                flow[a,b] += up
                flow[b,a] += down
                cross += u*energy_scale_eV*(up-down)
            end
        end
    end
    scale = max(result.gain,result.loss)
    @test scale>0.
    atol = 2.e-10*scale
    watol = atol*energy_scale_eV
    @test result.trace≈density atol=atol
    @test result.net≈density atol=atol
    @test result.net≈result.incoming-result.outgoing atol=atol
    @test result.activity≈result.incoming+result.outgoing atol=atol
    @test result.incoming≈vec(sum(flow;dims=1)) atol=atol
    @test result.outgoing≈vec(sum(flow;dims=2)) atol=atol
    @test abs(sum(result.net))<=atol && abs(result.collision)<=atol
    @test maximum(abs,(result.trace_error,result.sum_error,result.gain_error,
        result.loss_error))<=atol
    @test result.power≈power atol=watol
    @test result.pair_power≈power atol=watol
    @test result.cross_power≈cross atol=watol
    @test result.pair_power≈result.absorption_power-result.emission_power atol=watol
    @test abs(result.power_error)<=watol
    @test result.thermal_error<=1.e-12
    @test length(result.cuts)==groups*(groups-1)÷2
    for cut in result.cuts
        (;a,b) = cut
        @test 1<=a<b<=groups
        @test cut.a_to_b≈flow[a,b] atol=atol
        @test cut.b_to_a≈flow[b,a] atol=atol
        @test cut.net_to_a≈flow[b,a]-flow[a,b] atol=atol
        @test cut.resolved==(cut.activity>result.threshold)
        @test cut.sign_resolved==(abs(cut.net_to_a)>result.threshold)
        @test cut.relative==(cut.resolved ? cut.net_to_a/cut.activity : 0.)
    end
end

@testset "Сохранённая кинетика, замена передач LA и раздельные кольца" begin
    for (model,m,s) in ((:M5,1,3),(:M6,-1,3),(:M7,1,5),(:M8,-2,5))
        q,p,_ = fixture(model,m,s)
        theta = zeros(s)
        theta[1],theta[end] = .08,-.07
        L,P = kinetics(q,theta)
        saved = deepcopy((L,P,q.op.en,q.op.la_opened_pairs))
        old = only(t for t in q.op.terms if t.channel===:acoustic)
        initial = copy(old.covariance)
        info = probe(q,p,L,P;workers=2)
        @test info.model==String(model)
        @test saved==(L,P,q.op.en,q.op.la_opened_pairs)
        @test initial==old.covariance
        @test info.groups==info.factor==info.period==s
        @test info.labels==collect(1:s)
        @test info.shift==s*m && info.step==info.parent_step/s
        @test info.original.shifts==[0,s,2s]
        @test info.fine.shifts==collect(0:ceil(Int,6.5*s/4))
        @test info.original.groups==s && info.fine.groups==1
        @test info.elastic.shifts==[0]
        for v in (info.original,info.original_rings,info.elastic)
            @test all(iszero,v.activity) && all(iszero,v.net)
            @test all(iszero,v.relative) && !any(v.resolved) && !any(v.sign_resolved)
            @test iszero(v.cross_power)
        end
        @test iszero(info.elastic.pair_power)
        @test all(info.fine.resolved) && all(info.fine_rings.resolved)
        @test info.fine.net[1]<0<info.fine.net[end]
        @test info.fine_rings.net[1]<0<info.fine_rings.net[end]
        check_direct(q,q.op,L,P,info.original)
        check_direct(q,reference_kernel(q,p),L,P,info.fine)
        check_direct(q,reference_kernel(q,p;separate=true),L,P,info.fine_rings)
        check_direct(q,reference_kernel(q,p;elastic=true),L,P,info.elastic)
        @test [r.opened_count for r in info.original_support.rows]==q.op.la_opened_pairs
        @test !isempty(info.fine_support.rows[2].kinematic)
        @test info.fine_support.rows[2].opened_weight>0
        for v in (info.original_support,info.fine_support)
            @test sum(pair.weight for pair in v.pairs)≈1.
            for (r,row) in enumerate(v.rows)
                @test row.native_shift==r-1
                @test row.opened_count==length(row.opened_ids)
                @test row.opened_weight≈sum(i->v.pairs[i].weight,row.opened_ids;init=0.)
                @test all(i->v.pairs[i].min_energy>=row.upper,row.kinematic)
                @test isempty(intersect(row.kinematic,row.other_zeros))
                for pair in v.pairs
                    i,j = pair.i,pair.j
                    @test pair.weight≈q.op.wk[i]*q.op.wk[j]*(i==j ? 1 : 2)/sum(q.op.wk)^2
                end
            end
        end
        # При одинаковой кинетике всех радиусов исчезает различие
        # средних и независимых ковариаций в интегральных потоках.
        l,h = kinetics(q,theta;uniform=true)
        flat = probe(q,p,l,h)
        for (u,v) in ((flat.original,flat.original_rings),(flat.fine,flat.fine_rings))
            @test u.gain≈v.gain rtol=2.e-11
            @test u.net≈v.net atol=2.e-11*u.gain
            @test u.activity≈v.activity atol=2.e-11*u.gain
            @test u.pair_power≈v.pair_power atol=2.e-11*u.gain*q.units.energy_scale_eV
        end
    end
end

@testset "Равновесие Бозе и знак обмена у противоположных стартов" begin
    q,p,_ = fixture(:M5,0,3)
    theta = [.04,0.,-.04]
    minus,base,plus = map((-theta,zero(theta),theta)) do h
        L,P = kinetics(q,h)
        probe(q,p,L,P)
    end
    for key in (:fine,:fine_rings)
        m,b,v = minus[key],base[key],plus[key]
        expected = zeros(3)
        for cut in b.cuts
            a,d = cut.a,cut.b
            @test cut.a_to_b≈cut.b_to_a rtol=1.e-10
            flux = cut.a_to_b*(theta[d]-theta[a])
            expected[a] += flux
            expected[d] -= flux
        end
        @test all(b.resolved)
        @test maximum(abs,b.net)<=2.e-11*b.gain
        @test abs(b.power)<=2.e-11*b.gain*q.units.energy_scale_eV
        @test (v.net-m.net)/2≈expected rtol=1.e-10
        @test dot(theta,v.net-m.net)<0
        @test v.sign_resolved[1] && v.sign_resolved[3]
    end
    # Пустая занятая кинетика оставляет те же рёбра графа без потока.
    L,P = kinetics(q,theta)
    empty = probe(q,p,zero(L),P)
    @test empty.fine.groups==1
    @test !any(empty.fine.resolved) && !any(empty.fine.sign_resolved)
    @test all(iszero,empty.fine.relative)
    @test all(c->iszero(c.relative) && !c.resolved,empty.fine.cuts)
end

@testset "Подмена ядра, физических осей, кинетики и лимита памяти" begin
    q,p,parent = fixture(:M5,1,3)
    L,P = kinetics(q,zeros(3))
    plan = LT.linked_modular_la_group_plan(q,p;la_options=opts)
    @test plan.coarse_shifts==2 && plan.fine_shifts==5
    @test plan.required_bytes==q.storage.required_bytes+plan.extra_bytes
    @test_throws ArgumentError probe(q,p,L,P;max_bytes=plan.required_bytes-1)
    @test probe(q,p,L,P;max_bytes=plan.required_bytes).extra_bytes==plan.extra_bytes
    @test_throws ArgumentError probe(parent,p,L,P)
    @test_throws ArgumentError probe((;q...,model=LT.linked_modular_model(:M6)),p,L,P)
    @test_throws ArgumentError probe(q,p,L,P;workers=0)
    @test_throws ArgumentError probe((;q...,pad=0),p,L,P)
    @test_throws DimensionMismatch probe(q,p,L[:,:,2:end,:],P)
    bad = copy(P)
    bad[1,2,1,1] += .2
    @test_throws ArgumentError probe(q,p,L,bad)
    bad = copy(L)
    bad[1,1,1,1] = -1.
    @test_throws ArgumentError probe(q,p,bad,P)
    @test_throws ArgumentError LT.linked_modular_la_group(q,p,L,P;
        la_options=(;opts...,cutoff=5.1u"meV"))
    for key in (:emission,:absorption,:shifts,:covariance)
        op = deepcopy(q.op)
        t = only(t for t in op.terms if t.channel===:acoustic)
        getproperty(t,key)[2] += 1
        @test_throws ArgumentError probe((;q...,op),p,L,P)
    end
end
end
