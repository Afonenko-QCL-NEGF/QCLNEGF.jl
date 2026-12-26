module LinkedBDDConstrainedTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_shared.jl")
include("../support/bdd_joint.jl")

@testset "Обе колонки прямого числа на источнике" begin
    for sign in (-2,2)
        ctx,X = fixture(sign)
        (;w,p) = ctx
        (;lo) = LT._field_ring_pair(ctx,ctx.radial,X;fit=true)
        for (key,index) in ((:vacancy,3),(:thermal,4))
            B = LT._area_charge_column(w,X,key)
            q = LT._field_shared_response(ctx,X,B)
            function sheet(i,weight)
                sum(p.spin_degeneracy*p.wk[k]*w.step/(2π*p.target_dimless)*
                    lo.kinetics[i].density[a,e,k]*weight[e]
                    for a in 1:p.nz, e in w.centre, k in 1:p.nk)
            end
            @test q.direct≈sheet(index,ones(length(w.lower))) atol=1e-13
            @test q.direct>0
            # Умножение после сведения соседей ставит вес не на ту энергию.
            wrong = index==3 ? sheet(1,w.fb) : sheet(2,w.f)
            @test abs(wrong-q.direct)>1e-6
        end
        thermal = (;n=similar(X.n),p=similar(X.p))
        LT._bdd_occupy!(thermal.n,thermal.p,X.n+X.p,w)
        @test LT._area_charge_column(w,thermal,:vacancy)≈LT._area_charge_column(w,thermal,:thermal)
    end
    @test_throws ArgumentError LT._area_charge_columns([],[])
    @test_throws LT._FieldTransferRange LT._area_charge_columns([(;direct=1.1,vacancy=0.,thermal=1.)],[1.])
    @test_throws LT._FieldTransferRange LT._area_charge_columns([(;direct=.8,vacancy=.5,thermal=.1)],[1.])
end

function constrained_case(sign,number)
    ctx,X = fixture(sign)
    (;profiles,g,s) = joint_grid()
    el = (;profiles,grids=g,scales=s)
    root = (;mu=.086,U=X.U.-dot(g.wˣ,X.U),roots=0)
    kT,op,sub = .055,ctx.op,ctx.rule
    nodes = LT.linked_bdd_causal_nodes(2;area_rule=:midpoint)
    ctx = (;ctx...,drive_shift=sign,el,verify_transfer=false,p=(;ctx.p...,energy_scale_eV=.1))
    actual = sum(nodes[j].weight*sum(direct((;ctx...,rule=(;sub...,phase=sub.phase+nodes[j].phase),
        w=LT._field_split_weights((;sub...,phase=sub.phase+nodes[j].phase),root.mu,kT,sign)),
        (;X...,root.U)).I) for j in eachindex(nodes))
    sheet = actual*ctx.p.target_dimless/number
    el.profiles.Nᴰ .*= sheet/dot(g.wˣ,el.profiles.Nᴰ)
    ctx = (;ctx...,p=(;ctx.p...,target_dimless=sheet))
    saved = Dict{Tuple{Symbol,Int},Array{ComplexF64,4}}()
    read(name,j,k) = haskey(saved,(name,j)) ? copy(saved[(name,j)]) : copy(X[name])
    store = (;get=read,put=(name,j,ring,a)->(saved[(name,j)] = copy(a)))
    args = (store,ctx,op,sub,kT,root,nodes,1)
    probe = LT._area_constrained!(args...)
    (;info,after) = probe
    @test info.before≈number-1. atol=1.e-13
    @test info.key===(number>1. ? :vacancy : :thermal)
    @test info.alpha*info.response≈info.before atol=1.e-13
    @test (number-1.)*info.alpha>0.
    @test info.scale>0 && info.reference>info.scale
    @test info.absolute>1.e-6
    @test abs(info.lambda)<1.e-12
    @test abs(info.gap)<1.e-12
    @test info.width_change<1.e-14
    @test after.metrics.I≈1. atol=1.e-13
    @test after.metrics.wn>1.e-6 && after.metrics.wp>1.e-6
    @test LT._thermal_gauss(el,after.U,sheet*after.profile).r_P<=1.e-10
    for j in eachindex(nodes)
        @test read(:n,j,0)+read(:p,j,0)≈X.n+X.p
    end
    repeat = LT._area_return!(args...)
    @test repeat.metrics.I≈after.metrics.I
    @test repeat.metrics.wn≈after.metrics.wn
    @test repeat.metrics.wp≈after.metrics.wp
    @test repeat.fresh.U≈after.U
    @test repeat.currents.current≈after.currents.current
    report = LT._area_constraint_report(probe,repeat)
    @test report.positions==probe.samples && report.key==info.key
    @test report.signed≈report.lambda*report.scale atol=1.e-13
    @test report.input_n==info.input_n && report.input_p==info.input_p
    changed = (;repeat...,metrics=(;repeat.metrics...,I=repeat.metrics.I+1.e-6))
    @test_throws ErrorException LT._area_constraint_report(probe,changed)
    changed = (;repeat...,fresh=(;repeat.fresh...,U=repeat.fresh.U.+1.e-6))
    @test_throws ErrorException LT._area_constraint_report(probe,changed)
    changed = (;repeat...,currents=(;repeat.currents...,current=repeat.currents.current.+1.e-4))
    @test_throws ErrorException LT._area_constraint_report(probe,changed)
    @test_throws ArgumentError LT._area_constrained!(store,(;ctx...,drive_boundary=:window),
        op,sub,kT,root,nodes,1)
end

@testset "Режим совместного шага" begin
    check = LT._area_constraint_control
    args = (true,true,true,:shared_paired,false,false,:continuous)
    @test isnothing(check(args...))
    @test isnothing(check(false,false,false,:window,false,false,:dyadic))
    for (i,bad) in enumerate((1,false,false,:shared,true,true,:dyadic))
        @test_throws ArgumentError check(Base.setindex(args,bad,i)...)
    end
end

@testset "Полный след до и после ограничения" begin
    constrained_case(2,1.017)
    constrained_case(-2,.983)
end
end
