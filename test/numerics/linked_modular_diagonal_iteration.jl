module LinkedModularDiagonalIterationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture(shift;depth=0,id=:M5,backend=:band)
    (;phys,n,s,g,profiles) = joint_grid()
    model = LT.linked_modular_model(id;representation=id===:E0 ? :bdd_coordinates : nothing)
    return LT.linked_modular_problem(phys,n,s,g,profiles,model;
        shift,periods=3,workers=2,max_bytes=2^26,history=depth,backend,
        la_options=(;cutoff=3.5u"meV",order=20,phase_limit=6.,nangle=8))
end

function compare(q,x,mode)
    initial = deepcopy(x)
    opts = (;prepare=mode,steps=3,free=2,blend=.55,check_pairs=true)
    full = LT.linked_modular_iterate(q,x;opts...)
    steps = NamedTuple[]
    cp = LT.linked_modular_iterate(q,x;opts...,accelerator=:diagonal,
        save_step=(i,r)->push!(steps,r))
    @test x==initial
    @test cp.steps==full.steps
    @test length(cp.preparation)==length(full.preparation)
    for (a,b) in zip(cp.preparation,full.preparation)
        @test a.mode===b.mode
        @test a.mu≈b.mu rtol=2e-8 atol=1e-12
        for key in keys(a.metrics)
            @test a.metrics[key]≈b.metrics[key] rtol=2e-8 atol=1e-11
        end
        @test a.mixing.coeff≈b.mixing.coeff rtol=2e-8 atol=1e-10
    end
    @test length(steps)==2
    @test steps[1].fresh===steps[2].used
    @test size(steps[1].data.G)==size(x.n)
    @test all(s->!isnothing(s.window) && hasproperty(s.metrics,:psd),steps)
    for key in (:n,:p,:U,:mu)
        @test cp.result.used[key]≈full.result.used[key] rtol=2e-7 atol=1e-10
        @test cp.result.fresh[key]≈full.result.fresh[key] rtol=2e-7 atol=1e-10
    end
    @test cp.result.moments.current≈full.result.moments.current rtol=2e-7 atol=1e-7
    @test cp.result.profile≈full.result.profile rtol=2e-7 atol=1e-11
    @test cp.result.fresh==LT.linked_modular_step(q,cp.result.used).fresh
    return cp
end

@testset "Подготовка диагоналей с полными подстановками после выхода" begin
    for (model,d) in ((:M3,0),(:M5,3),(:M8,3),(:E0,0))
        q = fixture(0;depth=d,id=model)
        x = LT.linked_modular_seed(q;width=.04)
        @test LT._modular_expand(LT._modular_compact(q,x))==x
        @test LT.linked_modular_iterate(q,x;accelerator=:diagonal).result.used===x
        z = compare(q,x,:thermal)
        for shift in (-3,3)
            f = fixture(shift;depth=d,id=model)
            compare(f,z.result.fresh,:damped)
            compare(f,z.result.fresh,:transfer)
        end
    end
end
@testset "Сохранение отрицательной части и отказы на неподходящих данных" begin
    q = fixture(0)
    x = LT.linked_modular_seed(q;width=.04)
    @test_throws ArgumentError LT.linked_modular_iterate(q,x;accelerator=:bad)
    for f in (fixture(0;id=:M9),fixture(0;backend=:direct))
        @test_throws ArgumentError LT.linked_modular_iterate(f,x;accelerator=:diagonal)
    end
    for (i,j,a) in ((2,1,1e-180),(1,1,1.e-100im))
        y = deepcopy(x)
        y.p[i,j,1,1] += a
        @test_throws ArgumentError LT.linked_modular_iterate(q,y;accelerator=:diagonal)
    end
    trial = (;n=[-2.,-3.,1.,0.,1.,2.],p=[1.,0.,2.,-4.,0.,1.])
    info = LT._modular_clip_diagonal!(trial,3)
    @test info.clipped==2 && info.amount==sqrt(29.)
    @test trial.n==[0.,0.,1.,0.,1.,2.] && trial.p==[1.,0.,2.,0.,0.,1.]
end
end
