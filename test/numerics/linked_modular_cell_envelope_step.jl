module LinkedModularCellEnvelopeStepTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const RULE = (;level=5,guard_order=8,cell_rule=:resonance,cell_moments=true)
const STEP = (;quadrature=:adaptive,cell_level=RULE.level,RULE.guard_order,RULE.cell_rule,
    RULE.cell_moments,check_pairs=true)

function fixture(shift)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    q = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(:M5);shift,periods=3,workers=1,max_bytes=2^28,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    x = LT.linked_modular_seed(q;width=.075,mu=.031,potential=[-.014,.002,.018])
    for k in 1:q.op.nk,e in 1:q.op.ne
        x.n[:,:,e,k] .*= 1+.08sin(.21*e+.7k)
        x.p[:,:,e,k] .*= 1+.09cos(.16*e-.4k)
    end
    return q,x
end

function plan(q;kw...)
    (;nz,ne,nk) = q.op
    return LT.linked_modular_cell_plan(nz,ne,nk,q.pad,q.workers;RULE...,kw...)
end

# Независимая опора на малой БДД. До поиска экстремумов считаем след
# каждой отдельной фазы. Вес этой фазы и норма проектора сюда не входят.
function sample(q,data)
    (;nz,ne,nk,step) = q.op
    y = [real(data.L[i,i,e,k]+data.P[i,i,e,k]) for i in 1:nz,e in 1:ne,k in 1:nk]
    return (step/(2π)).*vcat(y,sum(y;dims=1))
end

function reference(q,x,r)
    (;info,support) = r.cells
    p = LT._modular_cell_panels(info.panels.bounds,info.panels.orders;max_nodes=plan(q).max_nodes)
    @test info.nodes==p.high.nodes && info.weights==p.high.weights
    @test info.support.high.nodes==length(p.high.nodes)
    @test info.support.combined.nodes==info.panels.distinct==p.count
    @test info.count==p.max_real && info.count<=plan(q).max_real
    measure(t) = sample(q,LT.linked_modular_cell_phase(q,x,t))
    main = measure.(p.high.nodes)
    combined = [main;measure.(p.shifted.nodes);[sample(q,r.cells.direct.data)]]
    @test keys(support)==(:high_min,:high_max,:union_min,:union_max)
    for (lo,hi,values) in ((support.high_min,support.high_max,main),
            (support.union_min,support.union_max,combined))
        @test size(lo)==size(hi)==(q.op.nz+1,q.op.ne,q.op.nk)
        @test eltype(lo)===eltype(hi)===Float64
        @test lo≈reduce((a,b)->min.(a,b),values) rtol=2.e-10 atol=2.e-12
        @test hi≈reduce((a,b)->max.(a,b),values) rtol=2.e-10 atol=2.e-12
    end
    @test all(support.union_min .<= support.high_min)
    @test all(support.union_max .>= support.high_max)
    @test sample(q,r.data)≈sum(w*t for (w,t) in zip(info.weights,main)) rtol=2.e-10 atol=2.e-12
end

function check_reports(q,info)
    @test !info.coverage_verified && keys(info.support)==(:high,:combined)
    for a in info.support
        @test !a.coverage_verified && a.components==(q.op.nz+1)*q.op.ne*q.op.nk
    end
    @test !hasproperty(only(info.history),:support)
    expected = Symbol[]
    any(a->a.invalid_low+a.invalid_high+a.invalid_values>0,info.support) && push!(expected,:support_invalid)
    any(a->a.gaps>0,info.support) && push!(expected,:support_gap)
    any(a->a.unreachable>0,info.support) && push!(expected,:support_mass)
    failures = only(info.history).failures
    @test filter(f->startswith(String(f),"support_"),failures)==expected
    @test failures[end-length(expected)+1:end]==expected
    @test info.reason===(isempty(failures) ? :consistent : :level_limit)
    if hasproperty(info,:gates)
        @test (:quadrature in info.gates)==!isempty(failures)
    end
    return expected
end

@testset "План контроля узлов и закрытые режимы" begin
    q,x = fixture(-4)
    for level in 5:8
        a,b = plan(q;level),plan(q;level,cell_support=:audit)
        @test a==plan(q;level,cell_support=:none)
        @test !hasproperty(a,:cell_support) && !hasproperty(a,:support_bytes)
        @test b.cell_support===:audit
        @test b.support_bytes==64*(q.op.nz+1)*q.op.ne*q.op.nk+2^20
        @test b.extra_bytes==a.extra_bytes+b.support_bytes
        @test all(k->k===:extra_bytes || a[k]==b[k],keys(a))
    end
    limited = (;q...,max_bytes=q.storage.required_bytes+plan(q;cell_support=:audit).extra_bytes-1)
    @test_throws ArgumentError LT.linked_modular_step(limited,x;STEP...,cell_support=:audit)
    @test_throws ArgumentError LT.linked_modular_step(q,x;cell_support=:audit)
    @test_throws ArgumentError LT.linked_modular_iterate(q,x;STEP...,cell_support=:invalid)
    @test_throws ArgumentError plan(q;cell_rule=:edge_cubic,cell_support=:audit)
    @test_throws ArgumentError plan(q;cell_rule=:fejer2,cell_support=:audit)
    @test_throws ArgumentError plan(q;cell_moments=false,cell_support=:audit)
    @test_throws ArgumentError plan(q;level=4,cell_support=:audit)
end

@testset "Те же физические подстановки и полные экстремумы в поле" begin
    q,x = fixture(4)
    before = deepcopy(x)
    plain = LT.linked_modular_step(q,x;STEP...)
    audited = LT.linked_modular_cell_integral(q,x;RULE...,cell_support=:audit,check_pairs=true)
    @test x==before
    a,b = plain.cells,audited.cells
    @test !hasproperty(a,:support) && !hasproperty(a.info,:support)
    @test all(k->k===:cells || isequal(plain[k],audited[k]),keys(plain))
    @test all(k->k===:info || isequal(a[k],b[k]),keys(a))
    @test all(k->k in (:history,:reason,:gates) || isequal(a.info[k],b.info[k]),keys(a.info))
    extra = check_reports(q,b.info)
    old = only(a.info.history)
    @test only(b.info.history)==(;old...,failures=[old.failures;extra])
    reference(q,x,audited)

    # Подготовка с компактной парой использует те же дуги и ту же опору.
    short = LT._modular_compact(q,x)
    layout = plan(q;cell_support=:audit)
    compact = LT._modular_cell_quadrature(q,short,layout)
    original = LT._modular_cell_quadrature(q,short,plan(q))
    @test !hasproperty(original,:support) && !hasproperty(original.witness,:support)
    @test isnothing(original.cache)==isnothing(compact.cache)
    @test original.high==compact.high && original.centre==compact.centre
    for name in (:L,:P)
        full = audited.data[name]
        diagonal = [real(full[i,i,e,k]) for i in 1:q.op.nz,e in 1:q.op.ne,k in 1:q.op.nk]
        @test compact.high.data[name]≈diagonal rtol=2.e-9 atol=2.e-11
    end
    @test compact.witness.compact && compact.witness.panels==b.info.panels
    @test compact.witness.guard==b.info.guard
    check_reports(q,compact.witness)
    for key in keys(b.support)
        @test compact.support[key]≈b.support[key] rtol=2.e-9 atol=2.e-11
    end
    for changed in ((;short...,n=.8*short.n),(;short...,p=1.3*short.p),
            (;short...,U=short.U+[.012,-.003,-.008]))
        fresh = LT._modular_cell_quadrature(q,changed,layout)
        @test !isapprox(fresh.support.high_max,compact.support.high_max)
        @test !isapprox(fresh.support.union_min,compact.support.union_min)
    end

    saved = NamedTuple[]
    job = LT.linked_modular_iterate(q,x;STEP...,cell_support=:audit,accelerator=:diagonal,
        prepare=:damped,steps=1,free=2,save_step=(i,r)->push!(saved,r))
    @test only(job.preparation).cell==compact.witness
    @test length(saved)==2 && saved[1].fresh===saved[2].used
    @test saved[1].cells.support.high_max!=saved[2].cells.support.high_max
    for (row,r) in zip(job.checks,saved)
        @test row.cell===r.cells.info && !row.cell.compact
        check_reports(q,row.cell)
        @test row.failures==[LT.linked_modular_failures(r.metrics,q.line.shift);row.cell.gates]
    end
end

end
