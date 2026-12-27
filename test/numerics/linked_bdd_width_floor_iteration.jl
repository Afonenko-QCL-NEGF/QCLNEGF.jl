module LinkedBDDWidthFloorIterationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

# Одна штатная подстановка пяти каналов на общей положительной Γ.
# Исходные n,p получаем с одного μ без предварительной итерации.
@testset "Журнал первого шага совместной истории на I и T" begin
    (;p,chain,args,g)=joint_problem()
    kT=args.thermal_energy
    op=LT._matsubara_scattering(p,args.phonon_energy,kT)
    centred=LT._field_centres(chain,g)
    ctx=(;p,chain=centred,basis=LT._field_frame(centred),el=args.electrostatics,
        thermal_scattering=:direct,verify_transfer=false)
    step=p.v.la.step
    pad=round(Int,maximum(op.shifts)/step)
    sub=(;step,pad,first=-32,length=256,phase=.5,y=kT/step,cut=-kT,tau=kT)
    nodes=LT.linked_bdd_causal_nodes(2;area_rule=:midpoint)
    W=zeros(sub.length*length(nodes),p.r*(p.r+1)÷2,p.nk)
    for i in 1:p.r
        W[:,i*(i+1)÷2,:] .= kT/4
    end
    x=(;width=W,U=zeros(p.nz),mu=2kT)
    saved=deepcopy(x)
    raw=LT._width_seed(x,p,sub,kT,nodes,5,:dyadic)
    function run_once(metric)
        seen=NamedTuple[]
        result=LT._width_prepare!(ctx,op,sub,kT,raw,nodes,1,5,:dyadic,1,1;
            prepare_metric=metric,observe=v->push!(seen,v))
        event=only(seen)
        @test only(result.log)===event.row && event.state===result.state
        @test x==saved && event.row.c==[1.] && !event.row.accepted
        @test abs(event.row.I-1.)<=1.e-10
        return event
    end
    for (base,metric) in ((:joint,:joint_floor),(:contour,:contour_floor))
        old=run_once(base)
        new=run_once(metric)
        @test !hasproperty(old.row,:floor)
        @test hasproperty(new.row,:contour)==(base===:contour)
        @test new.state==old.state && new.row.Iold==old.row.Iold
        @test new.row.limited==old.row.limited
        # При U=0 входная плотность Пуассона совпадает с донорной.
        du=new.out.U-new.previous.U
        profile=new.out.profile-ctx.el.profiles.Nᴰ.*g.wˣ/p.target_dimless
        s=[dot(du,du),dot(profile,profile),(new.row.Iold-1)^2]
        lower=[(kT*1.e-10)^2,(1.e-10/sqrt(p.nz))^2,(1.e-11)^2]
        audit=new.row.floor
        @test length(audit.denominators)==6 && all(>(0),audit.denominators[1:3])
        @test audit.denominators[4:6]≈max.(s,lower) rtol=2.e-13
        @test audit.limited==(s .< lower)
    end
end
end
