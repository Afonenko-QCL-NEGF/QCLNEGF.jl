module LinkedModularRadialIterationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function problem(id,shift;cells=[1,1,1],history=0,width=.12)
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
        shift,periods=3,workers=1,max_bytes=2^28,phases=17,history,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    return q,LT.linked_modular_seed(q;width,mu=.031)
end

function compare(r,t)
    for k in (:G,:L,:P,:face_current,:collision,:excluded,:continuity)
        @test r.data[k]≈t.data[k] rtol=2.e-11 atol=2.e-12
    end
    for k in (:n,:p,:U)
        @test r.fresh[k]≈t.fresh[k] rtol=2.e-11 atol=2.e-12
    end
    @test r.profile≈t.profile rtol=2.e-11 atol=2.e-12
end

const opts = (;radial_rule=:rational,radial_order=4,radial_rank=1,radial_nodes=16)

@testset "Неполный поиск и два полных прямых шага" begin
    for (id,shift,cells) in ((:M3,0,[1,1,1]),(:M5,4,[1,1,1]),(:M10,-4,[1,1,1]),
                            (:M1,3,[3,3,3]))
        q,x = problem(id,shift;cells)
        t = LT.linked_modular_iterate(q,x;opts...,check_pairs=true)
        r = t.result
        @test t.tail==0
        @test :radial_fallback in t.checks[1].failures
        @test r.radial.info.fallback==q.op.nk
        @test !r.radial.info.coverage_verified
        @test all(v->v.search.reason===:rank && v.rule.mode===:direct,r.radial.rings)
        compare(r.radial.original,LT.linked_modular_step(q,x;check_pairs=true))
        compare(r,LT.linked_modular_step(q,x;radial_rule=:gauss,radial_order=4))
        compare(r.radial.control,LT.linked_modular_step(q,x;radial_rule=:gauss,radial_order=8))
    end
end

@testset "Связанные энергии, обновление полюсов и история" begin
    q,x = problem(:M5,4;history=3)
    v = (;radial_rule=:rational,radial_order=12,radial_nodes=240)
    first = LT.linked_modular_radial_integral(q,x;v...)
    @test all(r->r.search.complete,first.radial.rings)
    @test all(r->r.search.count==3*(21+2*4),first.radial.rings)
    initial = deepcopy(x)
    states = Any[]
    t = LT.linked_modular_iterate(q,x;v...,prepare=:damped,steps=2,free=2,
        save_step=(i,r)->push!(states,r))
    @test x==initial && length(states)==2 && states[1].fresh===states[2].used
    @test length(t.preparation)==2 && all(row->haskey(row,:radial),t.preparation)
    for (r,row) in zip(states,t.checks)
        @test row.radial===r.radial.info
        @test all(in(row.failures),r.radial.info.gates)
        repeat = LT.linked_modular_step(q,r.used;v...)
        compare(r,repeat)
        @test isequal(r.radial.rings,repeat.radial.rings)
        @test r.radial.control.used===r.radial.original.used===r.used
    end
end

@testset "План и отдельная мера" begin
    q,x = problem(:M5,-4)
    plan = LT.linked_modular_radial_plan(3,21,2,0,3,-4;opts...)
    @test plan.max_real==13 && plan.rank==24 && !plan.use_poles && plan.pole_bytes==0
    @test_throws ArgumentError LT.linked_modular_step(q,x;opts...,audit=false)
    @test_throws ArgumentError LT.linked_modular_step(q,x;radial_rule=:gauss,audit=false)
    for unused in ((;radial_order=-1),(;radial_nodes=-1),(;radial_rank=-1),
                   (;radial_order=8),(;radial_nodes=256),(;radial_rank=256))
        @test_throws ArgumentError LT.linked_modular_step(q,x;unused...)
        @test_throws ArgumentError LT.linked_modular_iterate(q,x;unused...)
    end
    @test_throws ArgumentError LT.linked_modular_step(q,x;opts...,quadrature=:adaptive)
    @test_throws ArgumentError LT.linked_modular_step(q,x;opts...,accelerator=:diagonal)
    @test_throws ArgumentError LT.linked_modular_step(q,x;radial_rule=:other)
    @test_throws ArgumentError LT.linked_modular_radial_plan(3,21,2,0,3,-4;radial_order=33)
    @test_throws ArgumentError LT.linked_modular_radial_plan(3,21,2,0,3,-4;radial_rank=0)
    @test_throws ArgumentError LT.linked_modular_radial_plan(3,21,2,0,3,-4;radial_nodes=1)
    limit = q.storage.required_bytes+plan.extra_bytes
    @test_throws ArgumentError LT.linked_modular_step((;q...,max_bytes=limit-1),x;opts...)
    @test !isnothing(LT.linked_modular_step((;q...,max_bytes=limit),x;opts...))
end
end
