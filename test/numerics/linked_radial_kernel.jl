module LinkedRadialKernelTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function grouped(p,groups,reduced)
    v = LT.group_radial_kernels!(deepcopy(p.v),groups;reduced)
    return typeof(p)((name===:v ? v : getproperty(p,name) for name in fieldnames(typeof(p)))...)
end

@testset "Одна группа против полной свёртки на тех же пяти ядрах" begin
    for interface in (:amplitude,:local_product)
        (;p,args) = joint_problem(;interface)
        @test_throws ArgumentError grouped(p,0,false)
        @test_throws ArgumentError grouped(p,2,true)
        @test_throws ArgumentError grouped(p,3,false)
        @test_throws ArgumentError LT._radial_blocks([1.,0.],1)
        small,pair,full = grouped(p,1,true),grouped(p,1,false),grouped(p,2,false)
        @test_throws ArgumentError LT.group_radial_kernels!(small.v,1)
        w = p.wk/sum(p.wk)
        for key in (:lo_covariance,:impurity_covariance)
            X = getproperty(p.v,key)
            ref = sum(X[:,:,i,j]*w[i]*w[j] for i in 1:2, j in 1:2)
            @test all(getproperty(pair.v,key)[:,:,i,j]≈ref for i in 1:2,j in 1:2)
            @test getproperty(full.v,key)==X
        end
        @test pair.v.interface_pair ≈ fill(dot(w,p.v.interface_pair*w),2,2)
        @test pair.v.la.covariance[:,:,:,1] ≈ sum(p.v.la.covariance[:,:,:,LT._la_pair(i,j)]*w[i]*w[j]
            for i in 1:2,j in 1:2)
        μ,kT = .12,args.thermal_energy
        ops = map(x->LT._matsubara_scattering(x,args.phonon_energy,kT),(small,pair,full,p))
        @test ops[3].covariance == ops[4].covariance != ops[2].covariance
        n = length(ops[1].transfer.indices)
        input(n) = [complex(sin(i+j+e+k),cos(i+j-e+k)) for i=1:3,j=1:3,e=1:n,k=1:2]
        G = input(n)
        @test LT._matsubara_scatter(ops[1],G) ≈ LT._matsubara_scatter(ops[2],G) rtol=2e-12
        h = p.v.la.step
        pad = p.v.la.stride
        rule = (;length=67,pad,step=h,first=-31,phase=.5,y=.7,tau=.3,cut=-.2)
        ws = LT._field_split_weights(rule,μ,kT,0)
        G = input(length(ws.lower))
        G[1,2,:,:] .+= .03im
        plans = map(o->LT._field_scatter_plan(o,rule,ws.lower,μ,kT;tile=32),ops)
        for kind in (:n,:p,:r,:upper)
            H = kind in (:n,:p) ? nothing : conj.(G)
            S = map((plan,o)->LT._field_scatter(plan,o,G,H,kind,2),plans,ops)
            @info "Радиальный контроль" interface kind relative=norm(S[1]-S[2])/norm(S[2]) change=norm(S[2]-S[4])/norm(S[4])
            @test S[1] ≈ S[2] rtol=2e-12
            @test S[1][:,:,:,1] == S[1][:,:,:,2]
            @test S[3]==S[4]
            @test !isapprox(S[2],S[4])
        end
    end
end
end
