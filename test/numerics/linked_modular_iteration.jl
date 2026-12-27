module LinkedModularIterationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture(shift;depth=0)
    (;phys,n,s,g,profiles)=joint_grid()
    model=LT.linked_modular_model(:M10)
    opts=(;shift,periods=3,workers=2,max_bytes=2^26,history=depth,
        la_options=(;cutoff=3.5u"meV",order=20,phase_limit=6.,nangle=8))
    plan=LT.linked_modular_plan(phys,n,s,g,model;opts...)
    q=LT.linked_modular_problem(phys,n,s,g,profiles,model;opts...)
    @test plan.required_bytes>=q.storage.required_bytes
    @test plan.classes==q.line.d && plan.voltage==q.line.voltage
    @test plan.history==depth
    return q
end

@testset "Подготовка не входит в историю свободных подстановок" begin
    q=fixture(0;depth=3)
    x=LT.linked_modular_seed(q;width=.04)
    before=deepcopy(x)
    rows=NamedTuple[]
    states=NamedTuple[]
    out=LT.linked_modular_iterate(q,x;prepare=:thermal,steps=4,free=2,blend=.5,
        observe=v->push!(rows,v),save_step=(i,r)->push!(states,r))
    @test before==x && length(rows)==out.steps
    @test all(r->r.mode===:thermal && abs(r.metrics.I-1.)<1e-10,out.preparation)
    @test length(states)==length(out.checks)==2
    @test states[1].fresh===states[2].used
    @test all(r->r.mode===:free,out.checks)
    @test states[1].fresh.mu===states[2].fresh.mu
    @test out.result===last(states)
    next=LT.linked_modular_iterate(q,states[1].fresh)
    @test next.result.fresh==states[2].fresh
    for s in (-3,3)
        f=fixture(s;depth=2)
        raw=LT.linked_modular_iterate(f,out.result.fresh)
        @test raw.result.used===out.result.fresh
        @test !haskey(raw.result.metrics,:kms)
        @test raw.steps==1 && isempty(raw.preparation)
        d=LT.linked_modular_iterate(f,out.result.fresh;prepare=:damped,steps=3,free=2)
        @test d.result.used.mu===out.result.fresh.mu
        @test length(d.checks)==2 && d.steps<=5
        @test_throws ArgumentError LT.linked_modular_iterate(f,x;prepare=:thermal,steps=1)
    end
    for options in ((;steps=-1),(;free=0),(;blend=NaN),(;steps=2),
                    (;prepare=:thermal),(;prepare=:charge,steps=2),(;free=1051))
        @test_throws ArgumentError LT.linked_modular_iterate(q,x;options...)
    end
end
end
