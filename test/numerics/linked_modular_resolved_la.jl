module LinkedModularResolvedLATests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const opts = (;cutoff=6.5u"meV",vertex=:cell,nangle=8,order=16,phase_limit=6.)
const limit = 2^27

function fixture(id,shift,factor;la_options=opts)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=4,k_max=1.6u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    model = LT.linked_modular_model(id)
    args = (;shift,periods=3,workers=1,max_bytes=limit,la_options)
    base = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),model;args...)
    parent = LT.linked_modular_plan(phys,n,s,g,model;args...)
    plan = LT.linked_modular_offgrid_plan(parent,model,factor;max_bytes=limit)
    inherited = LT.linked_modular_offgrid(base,factor)
    return (;base,inherited,model,plan,phys,s,g)
end

function estimate(a;plan=a.plan,model=a.model,la_options=opts,workers=1,max_bytes=limit)
    return LT.linked_modular_resolved_la_plan(plan,model,a.phys,a.s,a.g;
        la_options,workers,max_bytes)
end

acoustic(op) = only(t for t in op.terms if t.channel===:acoustic)
resolve(q,p;la_options=opts) = LT.linked_modular_resolved_la(q,p;la_options)

# Два соседних узла относятся к разным старым компонентам. Проверяем
# отдельно обе ориентации разрешённой и запрещённой пар на m=1.
# После группировки обе получают один положительный коэффициент.
function check_exchange(inherited,q,id,blocked)
    (;op,units) = q
    raw,mask = q.la_pairs.fine_rings,q.la_pairs.fine_support
    (;i,j) = mask.pairs[id]
    @test (id in mask.rows[2].kinematic)==blocked
    @test (id in mask.rows[2].opened_ids)==blocked
    @test iszero(raw.covariance[:,1,2,id])==blocked
    C = acoustic(op).covariance[:,1,2,1]
    z = argmax(C)
    @test C[z]>0
    low,high = (z,z,1,i),(z,z,2,j)
    x = op.step/op.kT
    emission = x/(2*(1-exp(-x)))
    absorption = emission*exp(-x)
    scale = units.spin*units.current_scale*op.step/(2π)
    for (a,b,weight,sign) in ((high,low,emission,-1),(low,high,absorption,1))
        L = zeros(ComplexF64,op.nz,op.nz,op.ne,op.nk)
        P = zero(L)
        L[a...] = P[b...] = 1.
        old = LT.linked_modular_scatter(inherited.op,L,P).by_channel
        fresh = LT.linked_modular_scatter(op,L,P).by_channel
        part = LT._modular_apply!((;n=zero(L),p=zero(P)),op,raw,L,P,1)
        @test iszero(part.n[b...])==iszero(part.p[a...])==blocked
        @test part.n[b...]≈op.wk[a[4]]*weight*raw.covariance[z,1,2,id] rtol=2.e-13
        @test part.p[a...]≈op.wk[b[4]]*weight*raw.covariance[z,1,2,id] rtol=2.e-13
        @test iszero(old.acoustic.n[b...]) && iszero(old.acoustic.p[a...])
        @test fresh.acoustic.n[b...]≈op.wk[a[4]]*weight*C[z] rtol=2.e-13
        @test fresh.acoustic.p[a...]≈op.wk[b[4]]*weight*C[z] rtol=2.e-13
        for key in op.channels
            key===:acoustic || @test fresh[key]==old[key]
        end
        rates = LT.linked_modular_power(op,L,P,fresh;units.current_scale,units.spin,
            units.energy_scale_eV,q.line.voltage,check_pairs=true).acoustic
        event = scale*op.wk[i]*op.wk[j]*weight*C[z]
        power = sign*event*op.step*units.energy_scale_eV
        @test rates.gain≈event rtol=2.e-13
        @test rates.loss≈event rtol=2.e-13
        @test abs(rates.collision)<=2.e-13*event
        @test rates.power≈power rtol=2.e-12
        @test rates.pairs.power≈power rtol=2.e-13
    end
end

# Свёртку до группировки проверяем отдельно по каждой физической
# диагонали и по всем упорядоченным парам, включая обратный порядок.
function check_pairs(inherited,q,trial,setup)
    v = q.la_pairs
    @test keys(v)==(:original_rings,:fine_rings,:original_support,:fine_support,:hv)
    @test v.hv==setup.coarse.a.hv==setup.fine.a.hv>0
    @test v.original_support==trial.original_support
    @test v.fine_support==trial.fine_support
    for (op,key,support,step) in ((inherited.op,:original_rings,v.original_support,q.offgrid.step),
            (q.op,:fine_rings,v.fine_support,q.op.step))
        raw,saved,ref = v[key],q.la_audit[key],trial[key]
        t = acoustic(op)
        @test raw.shifts==t.shifts==ref.shifts
        @test raw.emission==t.emission==ref.emission
        @test raw.absorption==t.absorption==ref.absorption
        @test raw.rings.group==collect(1:op.nk)
        @test raw.covariance==saved==ref.covariance
        @test !Base.mightalias(raw.covariance,saved)
        @test !Base.mightalias(raw.covariance,t.covariance)
        # Равные ширины БДД у первой и третьей ячеек. На диагонали
        # клеточной вершины множитель фазы исчезает.
        @test raw.covariance[1,:,:,:]≈raw.covariance[3,:,:,:] rtol=2.e-13
        @test length(support.pairs)==10
        @test sum(p->p.weight,support.pairs)≈1.
        wk = op.wk./sum(op.wk)
        for pair in support.pairs
            (;i,j) = pair
            @test pair.id==i+j*(j-1)÷2
            @test pair.weight≈wk[i]*wk[j]*(i==j ? 1 : 2)
            @test pair.min_energy≈v.hv*abs(op.radii[i]-op.radii[j])
        end
        for (r,row) in enumerate(support.rows)
            @test row.native_shift==r-1 && row.shift==t.shifts[r]
            @test row.upper≈min(r*step,setup.fine.a.cap)
            kin = [p.id for p in support.pairs if p.min_energy>=row.upper]
            zero_ids = [p.id for p in support.pairs if iszero(raw.covariance[:,1,r,p.id])]
            @test row.kinematic==kin && row.other_zeros==setdiff(zero_ids,kin)
            @test row.opened_ids==(iszero(t.covariance[:,1,r,1]) ? Int[] : zero_ids)
            @test length(row.opened_ids)==row.opened_count==op.la_opened_pairs[r]
            @test row.zero_weight≈sum(i->support.pairs[i].weight,zero_ids;init=0.)
            @test row.kinematic_weight≈sum(i->support.pairs[i].weight,kin;init=0.)
            @test row.opened_weight≈sum(i->support.pairs[i].weight,row.opened_ids;init=0.)
            average = zeros(op.nz)
            for i in 1:op.nk,j in 1:op.nk
                a,b = minmax(i,j)
                average .+= (wk[i]*wk[j]) .* raw.covariance[:,1,r,a+b*(b-1)÷2]
            end
            @test average≈t.covariance[:,1,r,1] rtol=2.e-13
        end
    end
end

@testset "LA на подцентрах и измеритель на фиксированной кинетике" begin
    channels = (;M5=(:LO,:acoustic),M6=(:LO,:acoustic,:impurity),
        M7=(:LO,:acoustic,:impurity,:alloy),M8=(:LO,:acoustic,:impurity,:IFR,:alloy))
    for (id,m,s) in ((:M5,0,3),(:M5,1,5),(:M6,0,3),(:M6,-1,5),
            (:M7,0,5),(:M7,1,3),(:M8,0,5),(:M8,-2,3))
        a = fixture(id,m,s)
        (;inherited,phys,plan) = a
        old = acoustic(inherited.op)
        saved = deepcopy((old.covariance,old.shifts,old.emission,old.absorption,
            inherited.op.la_opened_pairs,inherited.op.shifts,inherited.groups))
        cost = estimate(a)
        q = resolve(inherited,phys)
        @test !hasproperty(inherited,:la_sampling) && q.la_sampling===:resolved
        @test cost.pair_version===1 && cost==q.la_plan && cost.step==plan.step==inherited.op.step
        @test cost.coarse_shifts==2 && cost.fine_shifts==ceil(Int,6.5*s/4)
        @test q.storage===inherited.storage && q.offgrid===inherited.offgrid
        @test q.line===inherited.line && q.el===inherited.el
        @test q.line.shift==s*m && q.op.stride==s*a.base.op.stride
        @test a.base.op.channels==inherited.op.channels==q.op.channels==channels[id]
        for (t,u,v) in zip(a.base.op.terms,inherited.op.terms,q.op.terms)
            @test t.channel==u.channel==v.channel
            @test u.shifts==s .* t.shifts && u.covariance===t.covariance
            @test u.emission===t.emission && u.absorption===t.absorption
            if t.channel!==:acoustic
                @test u===v
                @test only(v.shifts)==(t.channel===:LO ? q.op.stride : 0)
            end
        end
        @test old.shifts==[0,s,2s] && inherited.groups.groups==s
        @test 1 in q.op.shifts && q.groups.groups==1
        @test LT._modular_resolved_validate(inherited,q)===nothing
        setup = LT._modular_la_group_setup(inherited,phys,opts,1)
        trial = LT._modular_la_group_terms(inherited,setup)
        fine = acoustic(q.op)
        @test fine.shifts==trial.fine.shifts==collect(0:cost.fine_shifts)
        @test fine.emission==trial.fine.emission && fine.absorption==trial.fine.absorption
        @test fine.covariance==trial.fine.covariance && fine.covariance!==old.covariance
        @test q.op.la_opened_pairs==[r.opened_count for r in trial.fine_support.rows]
        @test fine.absorption[1]==fine.emission[1]==.5
        @test all(>=(0),fine.covariance)
        for r in eachindex(fine.shifts)
            @test fine.absorption[r]≈fine.emission[r]*exp(-fine.shifts[r]*q.op.step/q.op.kT)
        end
        graph,support = LT._modular_group_graph(q.op,q.line.shift,q.groups)
        @test graph.plan_matches && graph.rings.groups==1
        @test all(row->!row.active || row.mutual,support)
        check_pairs(inherited,q,trial,setup)
        @test q.la_pairs.original_support.rows[1].kinematic==[7]
        forbidden = s==3 ? [4,7,8] : [2,4,5,7,8,9]
        @test q.la_pairs.fine_support.rows[2].kinematic==forbidden
        check_exchange(inherited,q,first(forbidden),true)
        check_exchange(inherited,q,3,false)
        @test isequal(saved,(old.covariance,old.shifts,old.emission,old.absorption,
            inherited.op.la_opened_pairs,inherited.op.shifts,inherited.groups))
    end
end

@testset "Угловой пропуск у физически разрешённой пары 44 на нулевой оболочке" begin
    for angles in (8,16)
        la_options = (;opts...,nangle=angles)
        a = fixture(:M5,0,5;la_options)
        q = resolve(a.inherited,a.phys;la_options)
        (;fine_support,fine_rings,hv) = q.la_pairs
        row = first(fine_support.rows)
        @test fine_support.pairs[10].min_energy==0.
        @test row.kinematic==[2,4,5,7,8,9]
        @test row.other_zeros==(angles==8 ? [10] : Int[])
        @test (2hv*last(q.op.radii)*sin(π/(4angles))>=row.upper)==(angles==8)
        @test iszero(fine_rings.covariance[:,1,1,10])==(angles==8)
        @test !iszero(acoustic(q.op).covariance[:,1,1,1])
        @test (10 in row.opened_ids)==(angles==8)
        if angles==8
            la_pairs = deepcopy(q.la_pairs)
            empty!(la_pairs.fine_support.rows[1].other_zeros)
            @test_throws ArgumentError LT._modular_resolved_validate(a.inherited,(;q...,la_pairs))
        end
    end
end

@testset "Предварительный бюджет и отказы при смене меры" begin
    a = fixture(:M8,1,3)
    (;base,inherited,phys,plan) = a
    cost = estimate(a)
    (;nz,ne,nk,matrix) = plan
    f = cost.fine_shifts+1
    pairs = nk*(nk+1)÷2
    shells = cost.coarse_shifts+1+f
    witness = 8nz*pairs*shells+(4096+512pairs)*shells+2^20
    @test cost.extra_bytes==24matrix+8nz*(nz+256+8*f*(pairs+1))+
        (8192+512pairs)*f+128ne+2^21+2witness
    @test cost.disk_bytes==8nz*(f+6)+4096*f+2^20+witness
    needed = plan.required_bytes+cost.extra_bytes
    @test estimate(a;max_bytes=needed)==cost
    @test_throws ArgumentError estimate(a;max_bytes=needed-1)
    for id in (:M4,:M9)
        model = LT.linked_modular_model(id)
        @test_throws ArgumentError estimate(a;model)
        @test_throws ArgumentError resolve((;inherited...,model),phys)
    end
    # M7 допустима со своим оператором. У M8 перед сплавом есть IFR.
    @test_throws ArgumentError resolve((;inherited...,model=LT.linked_modular_model(:M7)),phys)
    forged = (;a.model...,id=:M7)
    @test_throws ArgumentError estimate(a;model=forged)
    op = deepcopy(inherited.op)
    op.terms[4],op.terms[5] = op.terms[5],op.terms[4]
    @test_throws ArgumentError resolve((;inherited...,op),phys)
    @test_throws ArgumentError estimate(a;workers=0)
    @test_throws ArgumentError estimate(a;plan=(;plan...,step=nextfloat(plan.step)))
    @test_throws ArgumentError estimate(a;plan=(;plan...,shift=-plan.shift))
    @test_throws ArgumentError estimate(a;plan=(;plan...,offgrid=(;plan.offgrid...,factor=7)))
    for options in ((;opts...,cutoff=110u"meV"),(;opts...,vertex=:point),(;opts...,nangle=0))
        @test_throws ArgumentError estimate(a;la_options=options)
        @test_throws ArgumentError resolve(inherited,phys;la_options=options)
    end
    @test_throws ArgumentError resolve(base,phys)
    @test_throws ArgumentError resolve((;inherited...,dispersion=:truncated),phys)
    @test_throws ArgumentError resolve((;inherited...,line=(;inherited.line...,backend=:direct)),phys)
    # Сохранено число грубых оболочек, но смещена физическая отсечка.
    @test_throws ArgumentError resolve(inherited,phys;la_options=(;opts...,cutoff=5.1u"meV"))
    budget = inherited.storage.required_bytes+cost.extra_bytes
    @test_throws ArgumentError resolve((;inherited...,max_bytes=budget-1),phys)
    @test resolve((;inherited...,max_bytes=budget),phys).la_plan==cost
    q = resolve(inherited,phys)
    @test_throws ArgumentError resolve(q,phys)
    check = LT._modular_resolved_validate
    @test_throws ArgumentError check((;inherited...,model=forged),(;q...,model=forged))
    @test_throws ArgumentError check(inherited,(;q...,groups=inherited.groups))
    @test_throws ArgumentError check(inherited,(;q...,la_plan=(;cost...,extra_bytes=0)))
    @test_throws ArgumentError check(inherited,(;q...,la_plan=(;cost...,pair_version=true)))
    @test_throws ArgumentError check(inherited,(;q...,la_pairs=nothing))
    @test_throws ArgumentError check(inherited,(;q...,la_pairs=(;q.la_pairs...,hv=nextfloat(q.la_pairs.hv))))
    for key in (:original_rings,:fine_rings)
        for name in (:shifts,:emission,:absorption,:covariance)
            la_pairs = deepcopy(q.la_pairs)
            array = getproperty(la_pairs[key],name)
            array[1] = name===:shifts ? 1 : nextfloat(array[1])
            @test_throws ArgumentError check(inherited,(;q...,la_pairs))
        end
        la_pairs = deepcopy(q.la_pairs)
        la_pairs[key].rings.group[2] = 1
        @test_throws ArgumentError check(inherited,(;q...,la_pairs))
    end
    for key in (:original_support,:fine_support)
        la_pairs = deepcopy(q.la_pairs)
        empty!(la_pairs[key].rows[1].kinematic)
        @test_throws ArgumentError check(inherited,(;q...,la_pairs))
        la_pairs = deepcopy(q.la_pairs)
        la_pairs[key].rows[1].opened_ids[1] = 1
        @test_throws ArgumentError check(inherited,(;q...,la_pairs))
        la_pairs = deepcopy(q.la_pairs)
        list = la_pairs[key].pairs
        list[1] = (;list[1]...,weight=2*list[1].weight)
        @test_throws ArgumentError check(inherited,(;q...,la_pairs))
    end
    @test check(inherited,q)===nothing
    for key in (:shifts,:emission,:absorption,:covariance)
        for source in (inherited,q)
            op = deepcopy(source.op)
            getproperty(acoustic(op),key)[2] += 1
            bad = (;source...,op)
            if source===inherited
                @test_throws ArgumentError check(bad,q)
                @test_throws ArgumentError resolve(bad,phys)
            else
                @test_throws ArgumentError check(inherited,bad)
            end
        end
    end
    op = deepcopy(q.op)
    op.la_opened_pairs[2] += 1
    @test_throws ArgumentError check(inherited,(;q...,op))
    op = deepcopy(q.op)
    first(op.terms).covariance[1] += 1.
    @test_throws ArgumentError check(inherited,(;q...,op))
end
end
