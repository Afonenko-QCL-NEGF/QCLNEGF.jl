module LinkedModularHistoryWindowTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const BASE = (;prepare=:damped,blend=.5,anderson=:fixed,accelerator=:none,
    quadrature=:centres,radial_rule=:original)

function problem(shift;history=2)
    (;phys,s,n,g,profiles) = joint_grid()
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    return LT.linked_modular_problem(phys,n,s,g,profiles,LT.linked_modular_model(:M5);
        shift,history,periods=3,workers=1,max_bytes=2^28,phases=17,
        la_options=(;cutoff=3.5u"meV",nangle=8,order=16,phase_limit=6.))
end

seed(q) = LT.linked_modular_seed(q;width=.04)

function check_window(q,opts,part,rows,origin)
    w = part.window
    (;nz,ne,nk) = q.op
    compact = opts.accelerator===:diagonal
    h = q.storage.history
    plan = LT.linked_modular_window_plan(nz,ne,nk,h,w.completed,compact)
    packed = 3ne*nk*(compact ? nz : nz*(nz+1)÷2)+nz
    m = min(h,w.completed)
    @test plan.packed==packed && plan.capacity==h
    @test plan.disk_bytes==32packed*m && plan.extra_bytes>0
    @test w.completed isa Int && all(a->a isa Vector{Float64},(w.scale,w.number,w.coeff))
    @test all(a->a isa Vector{Vector{Float64}},(w.dU,w.profile))
    @test length(w.trial)==length(w.residual)==length(w.coeff)==m
    for columns in (w.trial,w.residual)
        @test columns isa Vector{Vector{ComplexF64}}
        @test all(v->length(v)==packed && all(isfinite,v),columns)
    end
    @test w.coeff==rows[w.completed].mixing.coeff
    U = sum(w.coeff[i]*real.(w.trial[i][end-nz+1:end]) for i in 1:m)
    @test U≈part.start.U rtol=2.e-13 atol=2.e-14
    if opts.anderson===:fixed
        @test isempty(w.dU) && isempty(w.profile) && isempty(w.number)
        @test w.scale[1:3]≈[norm(origin.n+origin.p),norm(origin.n),norm(origin.p)] rtol=2.e-14
        @test w.scale[4:5]==[1.e-22,.01sqrt(nz)]
    else
        @test isempty(w.scale)
        @test length(w.dU)==length(w.profile)==length(w.number)==m
        # Упакованные поправки U и три коротких блока сверяем с журналом
        # в порядке от самого старого из оставшихся шагов к последнему.
        for i in 1:m
            j = rows[w.completed-m+i].mixing.joint
            @test w.dU[i]==j.dU==w.residual[i][end-nz+1:end]
            @test w.profile[i]==j.profile && w.number[i]==j.number
        end
    end
end

function segment(q,x,opts,steps;resume=nothing,free=1)
    inherited = isnothing(resume) ? 0 : resume.completed
    rows,saved,windows = NamedTuple[],NamedTuple[],NamedTuple[]
    function record(w)
        @test isempty(windows) && isempty(saved)
        @test length(rows)==steps-inherited
        # Решатель переиспользует выбывающие векторы. Снимок для
        # повторного чтения должен принадлежать получателю окна.
        push!(windows,deepcopy(w))
        return nothing
    end
    function save(i,r)
        @test length(windows)==1 && i==length(saved)+1
        push!(saved,r)
        return nothing
    end
    before = deepcopy(x)
    out = LT.linked_modular_iterate(q,x;opts...,steps,free,save_history=record,
        resume_history=deepcopy(resume),observe=r->push!(rows,r),save_step=save)
    @test x==before && out.steps==steps+free
    @test [r.step for r in out.preparation]==collect(inherited+1:steps)
    @test [r.step for r in out.checks]==collect(steps+1:steps+free)
    @test isequal(rows,[out.preparation;out.checks])
    @test length(saved)==free && out.result===last(saved)
    @test all(i->saved[i].fresh===saved[i+1].used,1:free-1)
    window = only(windows)
    @test window.completed==steps
    return (;out,window,saved,start=first(saved).used)
end

function same_free(a,b)
    @test a.out.tail==b.out.tail && a.out.steps==b.out.steps
    @test isequal(a.out.checks,b.out.checks)
    @test length(a.saved)==length(b.saved)
    for (r,s) in zip(a.saved,b.saved)
        for key in (:used,:fresh,:profile,:metrics,:moments,:channels)
            @test isequal(r[key],s[key])
        end
        for key in (:G,:L,:P)
            @test isequal(r.data[key],s.data[key])
        end
    end
    for key in keys(a.window)
        @test isequal(a.window[key],b.window[key])
    end
end

function compare(q,opts;eviction=true)
    x = seed(q)
    steps = eviction ? 4 : 2
    whole = segment(q,x,opts,steps;free=2)
    prefix = segment(q,x,opts,1;free=2)
    rows = whole.out.preparation
    @test isequal(prefix.out.preparation,rows[1:1])
    check_window(q,opts,prefix,rows,x)
    check_window(q,opts,whole,rows,x)
    # При глубине два первое возобновление пополняет неполное окно,
    # следующее начинается с окна, в котором уже нет первой пробы.
    parent = prefix
    if eviction
        parent = segment(q,prefix.start,opts,3;resume=prefix.window)
        @test isequal(parent.out.preparation,rows[2:3])
        check_window(q,opts,parent,rows,x)
    end
    final = segment(q,parent.start,opts,steps;resume=parent.window,free=2)
    @test isequal(final.out.preparation,rows[steps:steps])
    same_free(whole,final)
    return parent
end

function damaged(q,opts,parent)
    w,x = parent.window,parent.start
    function resume(bad;state=x,steps=w.completed+1)
        LT.linked_modular_iterate(q,state;opts...,steps,save_history=identity,
            resume_history=deepcopy(bad))
    end
    @test_throws ArgumentError resume(w;steps=w.completed)
    @test_throws ArgumentError resume(w;state=first(parent.saved).fresh)
    @test_throws ArgumentError resume(w;state=(;x...,U=x.U .+ .01))
    bad = deepcopy(w)
    pop!(bad.trial)
    @test_throws DimensionMismatch resume(bad)
    bad = deepcopy(w)
    pop!(bad.residual[1])
    @test_throws DimensionMismatch resume(bad)
    bad = deepcopy(w)
    bad.residual[1][1] = Inf
    @test_throws ArgumentError resume(bad)
    # Старейший буфер будет перезаписан. Его повторное использование
    # внутри того же окна испортило бы следующую невязку.
    bad = deepcopy(w)
    bad.residual[2] = bad.residual[1]
    @test_throws ArgumentError resume(bad)
    bad = deepcopy(w)
    bad.trial[1][1] += .01  # Γ изменилась при неизменных n и p.
    @test_throws ArgumentError resume(bad)
    bad = deepcopy(w)
    bad.trial[argmax(abs.(bad.coeff))][end] += .01
    @test_throws ArgumentError resume(bad)
    # Нормировка остаётся единичной, но коэффициенты противоречат
    # восстановленной матрице Грама.
    bad = deepcopy(w)
    bad.coeff .+= [.25,-.25]
    @test sum(bad.coeff)≈1.
    @test_throws ArgumentError resume(bad)
    bad = deepcopy(w)
    if opts.anderson===:fixed
        bad.scale[2] = 0.
        @test_throws ArgumentError resume(bad)
    else
        pop!(bad.dU[1])
        @test_throws DimensionMismatch resume(bad)
        bad = deepcopy(w)
        bad.number[1] = NaN
        @test_throws ArgumentError resume(bad)
    end
end

@testset "Окно до и после вытеснения" begin
    q = problem(4)
    @testset "Мера центров, $method" for method in (:fixed,:joint,:joint_floor)
        opts = (;BASE...,anderson=method)
        parent = compare(q,opts)
        damaged(q,opts,parent)
        # Обычный переход из used или fresh без окна начинает новую историю.
        for start in (parent.start,parent.out.result.fresh)
            reset = LT.linked_modular_iterate(q,start;opts...,steps=1)
            row = only(reset.preparation)
            @test row.step==1 && row.mixing.coeff==[1.]
        end
    end

    @testset "Подцентры, адаптивная подготовка и кольца" begin
        compare(LT.linked_modular_offgrid(q,3),(;BASE...,anderson=:joint);eviction=false)
        adaptive = (;BASE...,anderson=:joint_floor,accelerator=:diagonal,
            quadrature=:adaptive,cell_level=2,guard_order=2)
        (;nz,ne,nk) = q.op
        h = q.storage.history
        window = LT.linked_modular_window_plan(nz,ne,nk,h,2,true)
        joint = LT.linked_modular_anderson_plan(nz,ne,nk,h,2,adaptive.anderson)
        cell = LT.linked_modular_cell_plan(nz,ne,nk,q.pad,q.workers;level=2,guard_order=2)
        bytes = q.storage.required_bytes+joint.extra_bytes+cell.extra_bytes+window.extra_bytes
        @test_throws ArgumentError LT.linked_modular_iterate((;q...,max_bytes=bytes-1),seed(q);
            adaptive...,steps=2,save_history=identity)
        a = compare((;q...,max_bytes=bytes),adaptive;eviction=false)
        @test only(a.out.preparation).cell.compact && !first(a.out.checks).cell.compact
        compare(q,(;BASE...,radial_rule=:gauss,radial_order=2,radial_nodes=8);eviction=false)
    end

    @testset "Восстановление теплового заполнения" begin
        zero_field = problem(0)
        opts = (;BASE...,prepare=:thermal,anderson=:joint_floor,accelerator=:diagonal)
        a = compare(zero_field,opts;eviction=false)
        x = a.start
        @test x.mu==only(a.out.preparation).mu
        changed = (;x...,mu=x.mu+.01)
        @test_throws ArgumentError LT.linked_modular_iterate(zero_field,changed;opts...,steps=2,
            save_history=identity,resume_history=deepcopy(a.window))
    end

    @testset "Поправка знака при восстановлении последней пробы" begin
        x = seed(q)
        y = deepcopy(x)
        y.n[1,1,1,1] = -1.
        z,h,mix = LT._modular_trial(q,x,y,nothing,1.,false)
        @test mix.clipped==1 && iszero(z.n[1,1,1,1])
        w = LT._modular_export_window(h,1,mix.coeff)
        restored = LT._modular_restore_window(q,z,w,:fixed,false)
        @test only(restored.trial)===only(h.trial)
        @test only(restored.residual)===only(h.residual)
        @test restored.gram==h.gram
    end

    @testset "Недопустимый план" begin
        x = seed(q)
        @test_throws ArgumentError LT.linked_modular_iterate(q,x;save_history=identity)
        @test_throws ArgumentError LT.linked_modular_iterate(problem(4;history=1),x;
            prepare=:damped,steps=1,save_history=identity)
        @test_throws ArgumentError LT.linked_modular_iterate(q,x;
            prepare=:transfer_newton,steps=3,save_history=identity)
        for (history,steps) in ((1,1),(25,1),(2,0),(2,1050))
            @test_throws ArgumentError LT.linked_modular_window_plan(3,81,2,history,steps,false)
        end
    end
end

end
