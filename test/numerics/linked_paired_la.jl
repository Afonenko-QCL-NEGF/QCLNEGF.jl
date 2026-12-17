module LinkedPairedLATests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_la_reference.jl")

# На сетке из трёх ячеек добавляем ненулевые тестовые вершины остальных
# каналов. Первая ось вещественной Q нужна для точной проверки сдвигов.
function synthetic(x,Q)
    la = Q==x.Q ? x.la : LT.linked_inelastic_la(x.phys,x.s,x.g,Q;
        cutoff=cap,nangle=angle_count,order=20,phase_limit=6.,max_bytes=2^23,workers=2)
    K = [exp(-abs(i-j))/(k+l) for i in 1:3,j in 1:3,k in 1:2,l in 1:2]
    v = LT.LocalCollisionKernels(Q,x.g.wᵏ,zeros(3),[.1,.2,.3],[.5 .5 0.],
        [.7 .1;.1 .3],K,0.07K, x.lo.lo_plus,x.lo.lo_minus,x.lo.bose)
    geom = merge(x.geom,(;local_frame=Q))
    field = LT.linked_field_problem(geom,x.phys,x.s,x.g,LT.with_inelastic_la(v,la),x.anchor)
    return (;x...,Q,field)
end

function check_impulses(p,plan)
    # Вход на втором кольце. Обрезка за границами без перенормировки.
    # Для нулевой оболочки LA обе половины входят в одну ячейку.
    v,la = p.v,p.v.la
    occ = zeros(9,2,p.ne,2)
    for (e,c) in ((1,1),(41,2),(81,1))
        occ[1,c,e,2] = .013*e
    end
    out = LT.scatter_linked_kinetics!(fill(NaN,9,2,p.ne,2,5),occ,p,plan)
    expected = zeros(9,2,p.ne,2,2)
    for (e,c) in ((1,1),(41,2),(81,1)), k in 1:2, sign in (-1,1)
        emit = (c==1)==(sign==-1)
        w = occ[1,c,e,2]*3/(4π)
        j = e+sign*20
        if 1≤j≤p.ne
            expected[1,c,j,k,1] += w*(v.bose+emit)/(2+k)
        end
        for m in 0:4
            j = e+sign*m
            1≤j≤p.ne || continue
            b = emit ? la.emission[m+1] : la.absorption[m+1]
            expected[1,c,j,k,2] += w*b*la.covariance[1,1,m+1,k+1]
        end
    end
    for a in 1:2, c in 1:2
        @test out[:,c,:,:,a] ≈ expected[:,c,:,:,a] rtol=1e-12
    end
end

@testset "Пакетное рассеяние с LA на независимых L и U" begin
    base = prepare()
    realQ = ComplexF64[1 0 0;0 .6 .8;0 -.8 .6]
    for Q in (realQ,base.Q)
        x = synthetic(base,Q)
        p = x.field.problem
        plan = LT.LinkedKineticPlan(p;phonon_energy=.2,workers=1)
        Q==realQ && check_impulses(p,plan)
        src = packed(x,injection(x))
        occ = copy(src[:,:,:,:,1])
        occ[:,2,:,:] .= reverse(src[:,2,:,:,2];dims=2)
        before = copy(occ)
        ref = LT.scatter_packed!(similar(src),occ,p.v;workers=1)
        out = fill(NaN,size(ref))
        for workers in 1:2
            @test LT.scatter_linked_kinetics!(out,occ,p,plan;workers) === out
            @test occ==before
            for a in 1:5, c in 1:2
                @test norm(ref[:,c,:,:,a])>0
                @test out[:,c,:,:,a] ≈ ref[:,c,:,:,a] rtol=1e-12
            end
        end
        for field in (p,reversed_problem(x))
            direct = LT.linked_field_step(field,src;phonon_energy=.2,workers=1)
            pair = LT.linked_field_step(field,src;phonon_energy=.2,workers=2,kinetic_plan=plan)
            @test pair.occupation==direct.occupation
            @test pair.report.current_A_cm2==direct.report.current_A_cm2
            @test pair.report.r_K ≈ direct.report.r_K rtol=1e-12
            for a in 1:5, c in 1:2
                @test pair.source[:,c,:,:,a] ≈ direct.source[:,c,:,:,a] rtol=1e-12
            end
        end
        @test_throws ArgumentError LT.LinkedKineticPlan(p;phonon_energy=.201)
        @test_throws ArgumentError LT.LinkedKineticPlan(p;phonon_energy=.2,workers=0)
        @test_throws ArgumentError LT.scatter_linked_kinetics!(out,occ,p,plan;workers=0)
        @test_throws ArgumentError LT.scatter_linked_kinetics!(out,view(out,:,:,:,:,1),p,plan)
        @test_throws DimensionMismatch LT.scatter_linked_kinetics!(out,occ[1:4,:,:,:],p,plan)
        @test_throws DimensionMismatch LT.scatter_linked_kinetics!(out[:,:,:,:,1:4],occ,p,plan)
        saved = copy(out)
        for a in (p.v.lo_covariance,p.v.impurity_covariance,p.v.lo_plus.nzval,
                p.wk,p.v.acoustic,p.v.coordinate_frame)
            value = a[1]
            a[1] += .01
            @test_throws ArgumentError LT.scatter_linked_kinetics!(out,occ,p,plan)
            @test_throws ArgumentError LT.linked_field_step(p,src;phonon_energy=.2,kinetic_plan=plan)
            @test out==saved
            a[1] = value
        end
    end
end

@testset "Поле из одного нуля, два знака и проверяемая LA в свободном шаге" begin
    z = prepare(;bias=0.)
    x = synthetic(z,ComplexF64[1 0 0;0 .6 .8;0 -.8 .6])
    p = x.field.problem
    centers = [-1.,0.,1.]./3
    launch(pos,m;ω=.2) = LT.linked_field_from_equilibrium(p,pos,m;phonon_energy=ω)
    original = copy(p.h)
    for bad in (0,true,1.5,p.ne,-p.ne,typemin(Int))
        @test_throws ArgumentError launch(centers,bad)
    end
    for bad in (reverse(centers),zeros(2),[0.,NaN,.7],[0.,0.,.9],[0.,.1,1.])
        @test_throws ArgumentError launch(bad,2)
    end
    @test_throws ArgumentError launch(centers,2;ω=.21)
    plus = launch(centers,2)
    @test_throws ArgumentError LT.linked_field_from_equilibrium(plus,centers,2;phonon_energy=.2)
    plan = LT.LinkedKineticPlan(p;phonon_energy=.2,workers=1)
    workers = min(2,Threads.nthreads(:default))
    bytes = LT.field_la_storage(p;nfft=18).total
    src = packed(x,injection(x))
    for m in (-2,2)
        field = launch(centers,m)
        @test field.weights == p.weights && field.geo.modes == p.geo.modes && field.v === p.v
        @test field.const_by_channel == p.const_by_channel && field.hops == p.hops
        for k in 1:2
            H,_ = hamiltonian(m*ΔE,k)
            @test field.h[:,:,k] ≈ x.W'*H*x.W rtol=1e-12
            mirror,_ = hamiltonian(-m*ΔE,k)
            @test norm(field.h[:,:,k]-x.W'*mirror*x.W)>1e-3
        end
        guard = LT.field_la_workspace(field;nfft=18,max_bytes=bytes,audit_period=3)
        advance(X;kw...) = LT.linked_field_step(field,X;phonon_energy=.2,workers,kw...)
        @test_throws ArgumentError advance(src;la_workspace=guard)
        @test_throws ArgumentError advance(src;kinetic_plan=plan,la_audit=true)
        @test guard.calls==0
        current = copy(src)
        first_guard = nothing
        for j in 1:4
            ref = advance(current)
            result = advance(current;kinetic_plan=plan,la_workspace=guard,la_audit=j==4)
            @test !haskey(ref.report,:la_guard)
            @test result.occupation == ref.occupation
            @test result.report.current_A_cm2 == ref.report.current_A_cm2
            @test result.report.r_K ≈ ref.report.r_K rtol=2e-12
            for c in 1:5, side in 1:2
                @test result.source[:,side,:,:,c] ≈ ref.source[:,side,:,:,c] rtol=2e-12
            end
            audit = result.report.la_guard
            @test audit.calls==j && !audit.disabled
            @test audit.last.mode==(:audit,:fft,:audit,:freeze)[j]
            j==1 && (first_guard=audit)
            current = result.source
        end
        @test first_guard.calls==1 && first_guard.last.mode==:audit
        @test guard.audits==3
        guard.g.cache.even .*= 1.1
        test = advance(src;kinetic_plan=plan,la_workspace=guard,la_audit=true)
        @test test.report.la_guard.disabled
        fallback = advance(src;kinetic_plan=plan,la_workspace=guard)
        @test fallback.report.la_guard.last.mode==:direct
        @test fallback.source==advance(src;kinetic_plan=plan).source
    end
    @test p.h == original && iszero(p.geo.voltage)
end

@testset "Два независимых заполнения и контроль прямой LA" begin
    sample = prepare()
    x = synthetic(sample, ComplexF64[1 0 0;0 .6 .8;0 -.8 .6])
    p = x.field.problem
    plan = LT.LinkedKineticPlan(p;phonon_energy=.2,workers=1)
    src = packed(x,injection(x))
    occupation = copy(src[:,:,:,:,1])
    occupation[:,2,:,:] .= reverse(src[:,2,:,:,2];dims=2)
    workers = min(2,Threads.nthreads(:default))
    limit = LT.field_la_storage(p;nfft=18).total
    @test_throws ArgumentError LT.field_la_workspace(p;nfft=18,max_bytes=limit-1)
    @test_throws ArgumentError LT.field_la_workspace(p;nfft=18,max_bytes=limit,audit_period=25)
    @test_throws ArgumentError LT.field_la_workspace(sample.field.problem;max_bytes=2^23)
    @test_throws ArgumentError LT.field_la_storage(sample.field.problem)
    @test_throws ArgumentError LT.field_la_storage(p;nfft=9)
    guard = LT.field_la_workspace(p;nfft=18,max_bytes=limit,audit_period=3)
    @test guard.bytes==limit
    answer,reference = similar(src),similar(src)
    function check!(;freeze=false)
        saved = copy(occupation)
        LT.scatter_linked_kinetics!(reference,occupation,p,plan;workers)
        @test LT.scatter_linked_kinetics!(answer,occupation,p,plan,guard;workers,audit=freeze) === answer
        @test isequal(saved,occupation)
        for k in (1,3,4,5)
            @test answer[:,:,:,:,k]==reference[:,:,:,:,k]
        end
        for c in 1:2, e in 1:p.ne, k in 1:p.nk
            a = view(answer,:,c,e,k,2)
            r = view(reference,:,c,e,k,2)
            scale = maximum(abs,r)
            if iszero(scale)
                @test all(iszero,a)
            else
                weights = LT.pack_fro_weights(p.r)
                @test norm(sqrt.(weights).*((a.-r)./scale)) ≤ 2e-12*norm(sqrt.(weights).*(r./scale))
            end
        end
    end
    check!()
    @test guard.last.mode==:audit && !guard.disabled
    @test answer==reference
    occupation[:,1,:,:] .*= 1e-175
    check!()
    @test guard.last.mode==:fft && !guard.disabled
    check!()
    @test guard.last.mode==:audit && answer==reference
    fill!(occupation,0.)
    occupation[1,1,1,2],occupation[1,2,end,1] = 0.3,0.2
    check!()
    # При точном нуле в одном покрытии расхождение до замены может быть
    # бесконечным. В таком случае обязателен внеплановый прямой аудит.
    @test !guard.disabled && 0<guard.last.suspect<=guard.last.repaired<=p.ne*p.nk
    if isfinite(guard.last.raw)
        @test guard.last.mode==:fft && guard.audits==2
    else
        @test guard.last.raw==Inf && guard.last.mode==:audit && guard.audits==3
        @test answer==reference && guard.last.audit<=2e-12
    end
    check!(;freeze=true)
    @test guard.last.mode==:freeze && answer==reference
    saved = copy(answer)
    @test_throws ArgumentError LT.scatter_linked_kinetics!(answer,occupation,sample.field.problem,plan,guard;workers)
    @test_throws ArgumentError LT.scatter_linked_kinetics!(answer,view(answer,:,:,:,:,1),p,plan,guard;workers)
    @test_throws ArgumentError LT.scatter_linked_kinetics!(answer,occupation,p,plan,guard;workers=0)
    value = p.v.la.covariance[1]
    p.v.la.covariance[1] = nextfloat(value)
    @test_throws ArgumentError LT.scatter_linked_kinetics!(answer,occupation,p,plan,guard;workers)
    p.v.la.covariance[1] = value
    @test guard.calls==5 && answer==saved
    # В согласованных, но повреждённых покрытиях прямой аудит должен отключить FFT.
    occupation .= src[:,:,:,:,1]
    guard.g.cache.even .*= 1.1
    check!()
    @test guard.disabled && guard.last.mode==:audit && answer==reference
    check!()
    @test guard.last.mode==:direct && answer==reference
end
end
