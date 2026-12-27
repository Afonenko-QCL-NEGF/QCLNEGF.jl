module LinkedBDDWidthFloorTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

const kT=.125
const nz=4
const limits=(kT*1.e-10,1.e-10/sqrt(nz),1.e-11)

@testset "Пределы в E₀ и долях N₀" begin
    @test LT.linked_bdd_width_limits(kT,nz)==
        (;dU=limits[1],profile=limits[2],number=limits[3])
    @test LT.linked_bdd_width_limits(kT,72).profile==1.e-10/sqrt(72)
    for bad in (0.,-kT,true,Inf,NaN,floatmin(Float64),floatmax(Float64))
        @test_throws ArgumentError LT.linked_bdd_width_limits(bad,nz)
    end
    @test_throws ArgumentError LT.linked_bdd_width_limits(kT,0)
end

# Прямое суммирование по всей симметричной матрице независимо от
# треугольного хранения и обновления одного столбца в Solver.
function reference(rows,defects,energy,p)
    vectors=map(rows,defects) do row,d
        f=1 ./ (1 .+ exp.((energy .- d.mu)/kT))
        b=1 ./ (1 .+ exp.((d.mu .- energy)/kT))
        weighted(g)=[Float64(row.r[e,col,k])*g[e]*sqrt(p.wk[k])
            for k=1:p.nk for col in (1,2,2,3) for e in eachindex(energy)]
        (weighted(ones(length(f))),weighted(f),weighted(b),d.dU,d.profile,[d.number])
    end
    m=length(rows)
    plain,limited=zeros(m,m),zeros(m,m)
    denominators=Float64[]
    for i=1:6
        A=[dot(x[i],y[i]) for x in vectors,y in vectors]
        raw=maximum(diag(A))
        scale=i<=3 ? raw : max(raw,limits[i-3]^2)
        raw>0 && (plain .+= A./raw)
        scale>0 && (limited .+= A./scale)
        push!(denominators,scale)
    end
    return (;plain,limited,denominators)
end

function defect(mu,u,v,w)
    return (;mu,dU=[u*limits[1],0.,0.,0.],profile=[v*limits[2],0.,0.,0.],number=w*limits[3])
end

@testset "Граница, сдвиг окна и отдельные знаменатели Γ, n, p" begin
    p=(;r=2,nk=2,wk=[.125,.75])
    E=[-.25,.02,.25]
    original=LT._width_joint_history(2)
    shared=LT._width_joint_history(2)
    rows,window=NamedTuple[],NamedTuple[]
    previous=NamedTuple[]
    # Во второй строке все три нормы точно равны порогам. Ограничение
    # начнётся только после её выхода из окна, на четвёртом шаге.
    cases=((2.,-3.,4.),(1.,1.,1.),(.5,.25,-.25),(-.125,.5,.75),(1.5,.125,0.),(.125,2.,-3.))
    for (j,values) in enumerate(cases)
        r=Float32[(j+e/8-i/4)*(-1)^(j*k) for e in 1:3,i in 1:3,k in 1:2]
        d=defect(.01j,values...)
        push!(rows,(;r))
        push!(window,d)
        if length(rows)>2
            popfirst!(rows)
            popfirst!(window)
        end
        m=length(rows)
        trial=LT._width_joint_floor(shared)
        raw=LT._width_joint_gram!(original,rows,m,d,E,kT,p)
        G=LT._width_joint_gram!(trial,rows,m,d,E,kT,p)
        ref=reference(rows,window,E,p)
        @test raw≈ref.plain rtol=1.e-13
        @test G≈ref.limited rtol=1.e-13
        @test shared.kinetic==original.kinetic && shared.defects==original.defects==window
        @test !hasproperty(original,:floor)
        a=trial.floor
        @test a.denominators isa Vector{Float64} && length(a.denominators)==6
        @test a.limited isa Vector{Bool} && length(a.limited)==3
        for i in 1:6
            @test a.denominators[i]≈ref.denominators[i] rtol=1.e-13
        end
        if j==4
            @test all(a.limited) && G!=raw
        elseif j==5
            @test a.limited==[false,true,true] && G!=raw
        else
            @test !any(a.limited) && isequal(G,raw)
            @test LT._width_extrapolate(G)==LT._width_extrapolate(raw)
        end
        push!(previous,a)
    end
    @test all(previous[4].limited) && !any(previous[1].limited)
    @test previous[4].denominators[4:6]==collect(limits).^2
end

function accelerate(use_floor,stationary)
    p=(;r=1,nk=1,wk=[1.])
    state=(;width=fill(4.,2,1,1),U=zeros(nz),mu=0.)
    history=LT._width_history(state.width,state.U,2)
    joint=LT._width_joint_history(2)
    result=NamedTuple[]
    for j in 1:3
        d=stationary ? defect(0.,0.,0.,0.) : defect(.01j,j+1.,2.,-3.)
        trial=stationary ? copy(state.width) : state.width+reshape([.5/j,(-1)^j*.25],2,1,1)
        live=use_floor ? LT._width_joint_floor(joint) : joint
        control=(;joint=live,d,energy=[-.2,.1],kT)
        update=(;U=state.U+d.dU,d.mu)
        state,row,n=LT._width_anderson!(history,state,trial,update,p,.5;control)
        push!(result,(;state=deepcopy(state),row,n))
        if stationary && use_floor
            @test live.floor.denominators==[zeros(3);collect(limits).^2]
            @test all(live.floor.limited)
        end
    end
    return result
end

@testset "Та же Γ без активной отсечки и при нулевых невязках" begin
    for stationary in (false,true)
        old=accelerate(false,stationary)
        bounded=accelerate(true,stationary)
        @test isequal(old,bounded)
        if stationary
            @test all(x->x.state.width==fill(4.,2,1,1) && iszero(x.state.U),bounded)
        else
            @test any(x->x.row.accepted,bounded)
        end
    end
end

@testset "Мера заряда, история и повторный вход" begin
    function valid(metric;enabled=false,prior=false,mode=:neutral,thermal=:direct,
            refine=false,mix=1.,rule=:midpoint)
        restart=(;get=identity,contour_charge=prior)
        LT._bdd_contour_control(enabled,metric,mode,rule,2,restart,thermal,refine,mix)
        return true
    end
    for (method,base) in ((:joint_floor,:joint),(:contour_floor,:contour))
        @test LT._width_prepare_metric(method)===LT._width_prepare_metric(base)===base
        @test_throws ArgumentError LT._width_prepare!(nothing,nothing,nothing,kT,nothing,
            nothing,1,5,:dyadic,1,0;prepare_metric=method)
    end
    for method in (:joint,:joint_floor)
        @test valid(method)
        @test_throws ArgumentError valid(method;enabled=true)
        @test_throws ArgumentError valid(method;prior=true)
    end
    for method in (:contour,:contour_floor)
        @test valid(method;enabled=true)
        @test valid(method;enabled=true,prior=true)
        @test_throws ArgumentError valid(method)
        @test_throws ArgumentError valid(method;enabled=true,thermal=:real)
        @test_throws ArgumentError valid(method;enabled=true,rule=:gauss)
        @test_throws ArgumentError valid(method;enabled=true,mix=.5)
        @test_throws ArgumentError valid(method;enabled=true,refine=true)
        @test_throws ArgumentError valid(method;enabled=true,mode=:free,prior=true)
    end
    @test valid(:width;enabled=true,prior=true,mode=:free)
end
end
