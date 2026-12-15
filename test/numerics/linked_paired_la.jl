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
end
