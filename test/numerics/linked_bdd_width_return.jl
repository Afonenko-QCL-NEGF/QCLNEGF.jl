module LinkedBDDWidthReturnTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

# Прямой вход пяти каналов. Исходные инжекции нижней опоры служат
# проверочным состоянием, сходимость свободного шага не предполагается.
@testset "Прямая подстановка из предвычисленных блоков" begin
    (;p,chain,thermal,lower,state,args)=joint_input()
    options=(;args...,stride=1,workers=1)
    U,mu=state.U,thermal.mu
    function source(name,j,k)
        name in (:fresh_n,:fresh_p) && 1<=j<=48 && 1<=k<=p.nk || error("неверный вход")
        A=name===:fresh_n ? state.n : state.p
        return A[:,:,:,k]
    end
    raw=(;get=source,U,mu,order=24,area_rule=:midpoint,area_stencil=7,limiter=:continuous)
    dims=(size(state.n)...,48)
    data=Dict(name=>Array{ComplexF64}(undef,dims) for name in (:n,:p,:r,:h,:fresh_n,:fresh_p))
    function put(name,j,k,A)
        if k==0
            data[name][:,:,:,:,j].=A
        else
            data[name][:,:,:,k,j].=A
        end
    end
    function readblock(name,j,k)
        k==0 && name in (:n,:p,:r,:h) || error("неверное чтение")
        return data[name][:,:,:,:,j]
    end
    full=LT.linked_bdd_causal_step(p,chain,thermal,lower;options...,mode=:free,
        interpolation=:hermite5,area_order=24,area_rule=:midpoint,area_stencil=7,
        storage=(;get=readblock,put),restart=raw,limiter=:continuous)
    calls=Tuple{Symbol,Int}[]
    function check(name,j,k,A)
        k==0 && name in (:fresh_n,:fresh_p) || error("запись поверх старого поколения")
        @test isequal(A,view(data[name],:,:,:,:,j))
        push!(calls,(name,j))
    end
    store=(;get=readblock,put=check)
    function replay(rule=full.rule,lo=lower)
        LT.linked_bdd_width_return(p,chain,thermal,lo,store,rule,U,mu;options...,verify_transfer=true)
    end
    result=replay()
    @test calls==[(name,j) for j=1:48 for name in (:fresh_n,:fresh_p)]
    @test result.metrics.roots==0 && length(result.transfer.rows)==48
    @test result.transfer.stride==0 && !result.transfer.correction
    for key in (:data,:metrics,:currents,:nodes,:used,:used_mu,:rule)
        @test isequal(result[key],full[key])
    end
    @test result.fresh.U==full.fresh.U && result.fresh.mu==mu
    @test_throws ArgumentError replay((;full.rule...,step=nextfloat(full.rule.step)))
    @test_throws ArgumentError replay(full.rule,(;lower...,free_count=7))
    @test length(calls)==96
end
end
