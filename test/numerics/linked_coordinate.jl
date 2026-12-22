module LinkedCoordinateTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

@testset "Общая высота на обеих сторонах IFR" begin
    v = [0.2 0.3 0.;0. 0.1 0.4]
    w = [.25,1.,.25]
    D = [Diagonal([.16,.12,0.]),Diagonal([0.,.03,.24])]
    W = LT._field_interface_covariance(v,w)
    X = ComplexF64[1 im 0;-im 1 1;0 1 3]
    @test W.*X ≈ sum(d*X*d for d in D)
    @test !iszero(imag((W.*X)[1,2]))
    @test (W.*X)[1,2] != (Diagonal(diag(W)).*X)[1,2]
    @test eigmin(Symmetric(W))>=-1e-14
    @test_throws ArgumentError LT._field_interface_covariance(v,[-1.,1.,.25])
    @test_throws DimensionMismatch LT._field_interface_covariance(v,w[1:2])
end

@testset "Проекция меньшего ранга с общим положительным входом" begin
    sites = [.5 .25 0.]
    widths = [.25,1.,1.]
    Q = [1. 0.;0. .6;0. .8]
    op = (;frame=Q,wk=[.07,.2],alloy=zeros(3),probes=sites*Q,
        interfaces=[.4 .3;.3 .22],shifts=[0.,.031,.093],covariance=zeros(3,3,4,3))
    grid = (;pad=3,step=.031,length=8)
    z = collect(-5:8).*grid.step
    scatter = LT._field_scatter_plan(op,grid,z,.013,.073)
    chain = (;frame=Q)
    ctx = (;scatter,chain,op)
    x = ComplexF64[1,im,2+im]
    v = x*x'
    G = repeat(v,1,1,14,2)
    for projection in (:full,:projected), interface in (:amplitude,:local_product)
        c,_ = LT._field_coordinate_plan(ctx,sites,widths,projection,interface)
        y = LT._field_scatter(c,op,G,nothing,:n,1)
        A = projection===:full ? I : Q*Q'
        # D_i = (v⋅√w)v_i/√w_i. Сохраняем обе комплексные связи.
        D = interface===:local_product ? Diagonal([.5,.125,0.]) : sites'*sites
        ref = (A*D*A)*v*(A*D*A)
        @test y[:,:,1,1] ≈ dot(op.wk,op.interfaces[:,1])*ref
        @test eigmin(Hermitian(y[:,:,1,1]))>=-1e-14
    end
    @test iszero(scatter.C)
    @test scatter.P==op.probes
end

@testset "Координатный Дайсон и следующий вход" begin
    (;p,chain,thermal,lower,state,args) = joint_input()
    el = args.electrostatics
    function check(ctx,step,lo)
        # В малом примере рама квадратная. Обратная проекция восстанавливает
        # физические зонды до округления, обе реализации проекции совпадают.
        Q = ctx.chain.frame
        sites = ctx.op.probes*Q'
        run(X=step.used;input_frame=:modes,projection=:projected,interface=:amplitude,
            probes=sites) = LT.linked_coordinate_step(ctx,X,el,probes;
                input_frame,projection,interface)
        a,b = run(),run(;projection=:full)
        c,d = run(;interface=:local_product),run(;projection=:full,interface=:local_product)
        @test all(x->x.physical_validation===:pending && x.dispersion===:occupied,(a,b,c,d))
        for x in (a,b,c,d)
            @test x.currents.direct ≈ step.currents.direct atol=1e-6
            @test maximum(abs,x.cells.equation)<1e-6
            @test x.cells.used.source ≈ x.cells.lag+x.cells.fresh.source
            @test sum(x.profile) ≈ x.contour.direct_number
            @test abs(sum(x.cells.fresh.collision))<1e-6
            @test x.gauss.r_P==LT._field_poisson(el,x.used.U,p.target_dimless,x.profile)[2].r_P
        end
        for key in (:r,:n,:p,:h)
            @test a.fresh[key] ≈ b.fresh[key] rtol=1e-10
            @test c.fresh[key] ≈ d.fresh[key] rtol=1e-10
            @test !isapprox(b.fresh[key],d.fresh[key];rtol=1e-11)
        end
        # Обычный расчёт с тепловым разделением и дисперсия L имеют одни n,p.
        for key in (:n,:p)
            @test b.fresh[key] ≈ LT._field_coordinate_lift(complex.(Q),step.fresh[key]) rtol=1e-10
        end
        y = run(d.fresh;input_frame=:coordinates,projection=:full,interface=:local_product)
        @test y.used===d.fresh
        @test y.currents.direct != d.currents.direct
        @test maximum(abs,y.cells.equation)<1e-6
        @test_throws ArgumentError run(;probes=2sites)
        @test_throws ArgumentError run(;projection=:unknown)
        @test_throws ArgumentError run(;interface=:unknown)
        @test_throws ArgumentError run(;input_frame=:unknown)
    end
    LT.linked_bdd_replay(p,chain,thermal,lower;args...,stride=1,workers=1,state,measure=check)
end
end
