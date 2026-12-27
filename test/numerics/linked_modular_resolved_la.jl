module LinkedModularResolvedLATests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const opts = (;cutoff=6.5u"meV",vertex=:cell,nangle=8,order=16,phase_limit=6.)
const limit = 2^27

function fixture(id,shift,factor)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=4,k_max=1.6u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    model = LT.linked_modular_model(id)
    args = (;shift,periods=3,workers=1,max_bytes=limit,la_options=opts)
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
# отдельно обе ориентации одной пары. Её исходные радиусы запрещены
# кинематикой оболочки m=1, после группировки вес отличен от нуля.
function check_exchange(inherited,q,trial)
    (;op,units) = q
    mask = trial.fine_support
    id = first(mask.rows[2].kinematic)
    (;i,j) = mask.pairs[id]
    @test id in mask.rows[2].opened_ids
    @test iszero(trial.fine_rings.covariance[:,1,2,id])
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

@testset "LA на подцентрах и измеритель на фиксированной кинетике" begin
    for (id,m,s) in ((:M5,0,3),(:M8,0,5),(:M5,1,5),(:M8,-2,3))
        a = fixture(id,m,s)
        (;inherited,phys,plan) = a
        old = acoustic(inherited.op)
        saved = deepcopy((old.covariance,old.shifts,old.emission,old.absorption,
            inherited.op.la_opened_pairs,inherited.op.shifts,inherited.groups))
        cost = estimate(a)
        q = resolve(inherited,phys)
        @test !hasproperty(inherited,:la_sampling) && q.la_sampling===:resolved
        @test cost==q.la_plan && cost.step==plan.step==inherited.op.step
        @test cost.coarse_shifts==2 && cost.fine_shifts==ceil(Int,6.5*s/4)
        @test q.storage===inherited.storage && q.offgrid===inherited.offgrid
        @test q.line===inherited.line && q.el===inherited.el
        @test q.line.shift==s*m && q.op.stride==s*a.base.op.stride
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
        check_exchange(inherited,q,trial)
        @test isequal(saved,(old.covariance,old.shifts,old.emission,old.absorption,
            inherited.op.la_opened_pairs,inherited.op.shifts,inherited.groups))
    end
end

@testset "Предварительный бюджет и отказы при смене меры" begin
    a = fixture(:M8,1,3)
    (;base,inherited,phys,plan) = a
    cost = estimate(a)
    (;nz,ne,nk,matrix) = plan
    f = cost.fine_shifts+1
    pairs = nk*(nk+1)÷2
    @test cost.extra_bytes==12matrix+8nz*(nz+256+8*f*(pairs+1))+
        (8192+512pairs)*f+128ne+2^21
    @test cost.disk_bytes==8nz*(f+6)+4096*f+2^20
    needed = plan.required_bytes+cost.extra_bytes
    @test estimate(a;max_bytes=needed)==cost
    @test_throws ArgumentError estimate(a;max_bytes=needed-1)
    @test_throws ArgumentError estimate(a;model=LT.linked_modular_model(:M7))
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
    @test_throws ArgumentError check(inherited,(;q...,groups=inherited.groups))
    @test_throws ArgumentError check(inherited,(;q...,la_plan=(;cost...,extra_bytes=0)))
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
