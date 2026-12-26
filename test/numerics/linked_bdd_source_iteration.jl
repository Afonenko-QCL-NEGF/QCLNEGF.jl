module LinkedBDDSourceTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_shared.jl")
include("../support/bdd_joint.jl")

@testset "История источников на общей мере" begin
    @test isnothing(LT._source_controls(0,0,0,false))
    @test isnothing(LT._source_controls(12,3,24,true))
    @test isnothing(LT._source_controls(2,0,2,true))
    for bad in ((-1,0,1,true),(1,0,1,false),(0,0,1,true),(1,2,2,true),
            (2,1,3,true),(2,0,1,true),(true,0,1,true),(2,0,2.,true))
        @test_throws ArgumentError LT._source_controls(bad...)
    end
    z = ComplexF64[1 .1im;-.1im .7]
    weights = [.23,.77]*[.25 .75]
    w = [.25,.75]
    function state(a)
        n = repeat(reshape(z,2,2,1,1,1),1,1,2,2,2)
        return (;n=(1+a)*n,p=(2-a)*n,U=[3a,-a],mu=.05)
    end
    r = state(.2)
    expected = sum(weights[k,j]*sum(abs2,r.n[:,:,:,k,j]) for k=1:2, j=1:2)
    @test LT._source_inner(r.n,r.n,weights)≈expected
    @test_throws DimensionMismatch LT._source_inner(r.n,r.n,ones(1,2))
    rows = NamedTuple[]
    y = state(.1)
    pass = LT._source_prediction!(rows,r,y,(;before=.2),weights,.1,0,w)
    @test isempty(rows) && pass.candidate===y
    a = LT._source_prediction!(rows,r,y,(;before=.2),weights,.1,3,w)
    b = LT._source_prediction!(rows,y,state(.05),(;before=.1),weights,.1,3,w)
    @test a.candidate===y && a.coefficients==[1.]
    @test b.coefficients≈[-1.,2.] atol=1e-10
    @test b.count==0 && iszero(b.change)
    @test abs(dot(w,b.candidate.U))<1e-15
    for key in (:n,:p,:U)
        @test b.candidate[key]≈state(0.)[key] atol=1e-10
    end
    broken = state(.4)
    broken.p[1,1,1,2,1] = -1.e-12
    limit = LT._source_fallback!(broken,r,weights)
    @test limit.count==1 && limit.change>0
    for key in (:n,:p)
        @test broken[key][:,:,1,2,1]==r[key][:,:,1,2,1]
        @test broken[key][:,:,1,1,1]==state(.4)[key][:,:,1,1,1]
    end
    plain = (;candidate=2.,coefficients=[1.])
    extra = (;candidate=.4,coefficients=[-1.,2.])
    probe(s) = (;score=s)
    @test LT._source_probe_choice!(probe,plain,0.,.1).input==2.
    @test LT._source_probe_choice!(probe,extra,1.,.5).accepted
    refused = LT._source_probe_choice!(probe,extra,.11,.4)
    @test refused.rejected===:score && refused.input==.11 && refused.result.score==.11
    fail(s) = s==.4 ? throw(LT._FieldTransferRange(.1,.05,1.1)) : probe(s)
    @test LT._source_probe_choice!(fail,extra,.01,.5).rejected===:range
    @test_throws ArgumentError LT._source_probe_choice!(s->throw(ArgumentError("не скрывать")),extra,1.,.5)
end

function one_map(sign,number)
    ctx,X = fixture(sign)
    (;profiles,g,s) = joint_grid()
    el = (;profiles,grids=g,scales=s)
    kT,op,sub = .055,ctx.op,ctx.rule
    nodes = LT.linked_bdd_causal_nodes(2;area_rule=:midpoint)
    ctx = (;ctx...,drive_shift=sign,el,verify_transfer=false,p=(;ctx.p...,energy_scale_eV=.1))
    n,p = (cat((copy(A) for _ in nodes)...;dims=5) for A in (X.n,X.p))
    seed = (;n,p,U=X.U.-dot(g.wˣ,X.U),mu=.086)
    raw = LT._source_raw(seed)
    @test LT._source_start(raw,ctx.p,sub,nodes)==seed
    memory = LT._source_memory(ctx.p,sub,nodes)
    LT._area_repeat!(memory,ctx,sub,raw,nodes,1,:midpoint,7;limiter=:continuous)
    root = (;seed.U,seed.mu,roots=0)
    samples = [LT._area_charge_sample(memory,ctx,op,(;sub...,phase=sub.phase+node.phase),
        root,kT,j,1;directions=true) for (j,node) in enumerate(nodes)]
    sheet = sum(a.direct*b.weight for (a,b) in zip(samples,nodes))*ctx.p.target_dimless/number
    el.profiles.Nᴰ .*= sheet/dot(g.wˣ,el.profiles.Nᴰ)
    ctx = (;ctx...,p=(;ctx.p...,target_dimless=sheet))
    log = NamedTuple[]
    args = (memory,ctx,op,sub,kT,seed,nodes,1)
    run = LT._source_iteration!(args...;steps=1,depth=0,observe=v->push!(log,v))
    @test only(log)==run.log
    @test run.log.info.before≈number-1. atol=1.e-12
    @test run.log.metrics.I≈1. atol=1.e-12
    @test run.log.trials==1 && run.log.rejected===:none
    @test LT._source_iteration!(args...;steps=1,depth=3)==run
    @test LT._source_iteration!(args...;steps=8,depth=3,tolerance=run.log.score)==run
    @test LT._source_iteration!(args...;steps=8,depth=3,budget=1)==run
    @test_throws ArgumentError LT._source_iteration!(args...;steps=0,depth=0)
    direct = LT._area_return!(memory,ctx,op,sub,kT,root,nodes,1)
    @test direct.metrics.wn≈run.log.metrics.wn
    @test direct.metrics.wp≈run.log.metrics.wp
    @test direct.metrics.width≈run.log.metrics.width
    @test direct.fresh.U≈run.fresh.U
    @test direct.currents.current≈run.log.currents.current
    @test memory.blocks.fresh_n==run.fresh.n && memory.blocks.fresh_p==run.fresh.p
    @test LT._source_start(LT._source_raw(run.fresh),ctx.p,sub,nodes)==run.fresh
    prep = LT._source_prepare(ctx,op,sub,kT,raw,nodes,1,7,:continuous,1,0,1)
    @test prep.input==seed
    @test only(prep.report.log)==LT._source_entry(run.log)
    @test prep.report.reason===:steps
    @test prep.report.initial_U==seed.U && prep.report.initial_mu==seed.mu
    trial = LT._source_probe!(memory,ctx,op,sub,kT,prep.input,nodes,1,7,:continuous)
    @test isnothing(LT._source_compare(prep,trial,root))
    @test_throws ErrorException LT._source_compare(prep,trial,(;root...,mu=0.))
    changed = (;trial...,info=(;trial.info...,alpha=trial.info.alpha+.01))
    @test_throws ErrorException LT._source_compare(prep,changed,root)
end

@testset "Прямой возврат совместного шага" begin
    one_map(2,1.001)
    one_map(-2,.999)
end
end
