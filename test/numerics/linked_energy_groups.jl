module LinkedEnergyGroupsTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Прямой обход всех пар на конечном окне без сжатия по остаткам.
function reference(n,s,h,mask)
    labels = zeros(Int,n)
    count = 0
    for root in 1:n
        labels[root]==0 || continue
        count += 1
        labels[root] = count
        queue = [root]
        while !isempty(queue)
            i = popfirst!(queue)
            for j in 1:n
                labels[j]==0 || continue
                distance = abs(j-i)
                distance==abs(s) || any(g->mask[g] && distance==h[g],eachindex(h)) || continue
                push!(queue,j)
                labels[j] = count
            end
        end
    end
    return labels
end

@testset "Компоненты переходов на конечной сетке" begin
    for n in 1:11, s in 1-n:n-1
        for (h,mask) in (([0],[true]),([0,5,3],[false,true,true]),
                ([0,1,2,2,6],[true,false,true,false,true]),([n+1,n],[true,true]))
            q = LT._field_energy_groups(n,s,h,mask)
            labels = reference(n,s,h,mask)
            @test q.n==n && q.stride==s && q.shifts==h && q.active==mask
            @test q.labels[mod1.(1:n,q.period)]==labels
            @test q.groups==maximum(labels)
        end
    end
    # НОД(3,4)=1, но центр 3 не имеет соседей. Запас свёртки не даёт новых вершин.
    q = LT._field_energy_groups(5,0,[0,3,4,5],trues(4))
    @test q.offsets==[3,4] && q.labels==[1,1,2] && q.groups==2
    @test LT._field_energy_groups(5,0,[1,2],falses(2)).groups==5
    for s in (-40,0,40)
        h = [0,1,2,4,320]
        old = LT._field_energy_groups(8643,s,h,[true,false,true,true,true])
        new = LT._field_energy_groups(8643,s,h,trues(5))
        @test old.groups==2 && old.labels==[1,2]
        @test new.groups==1 && new.labels==[1]
    end
    @test_throws ArgumentError LT._field_energy_groups(0,0,[0],[true])
    @test_throws ArgumentError LT._field_energy_groups(3,-3,[0],[true])
    @test_throws ArgumentError LT._field_energy_groups(3,0,[0,-1],trues(2))
    @test_throws ArgumentError LT._field_energy_groups(3,0,[0,1],[true])
    @test_throws ArgumentError LT._field_energy_groups(3,0,[0,1],[1,1])
end

@testset "Ненулевые группы в фактической свёртке" begin
    covariance = zeros(1,1,4,3)
    covariance[1,1,2,end] = 1.e-200
    covariance[1,1,3,1] = .125
    op = (;frame=ones(1,1),wk=[.25,.75],covariance,shifts=[0.,.125,.5],
        alloy=[.25],probes=zeros(0,1))
    rule = (;length=7,pad=4,step=.125)
    z = collect(-7:7).*.125
    base = LT._field_scatter_plan(op,rule,z,.25,.5)
    watched,support = LT._field_watch_scatter(op)
    plan = LT._field_scatter_plan(watched,rule,z,.25,.5)
    @test plan.C==base.C && plan.plus==base.plus && plan.minus==base.minus
    @test support.shifts==[0,1,4] && support.active==[true,true,true]
    @test count(!iszero,plan.C[2:3:end,:,:])==1
    @test LT._field_scatter_support((;op...,reduced=true),plan)==[true,false,true]
    # Шаг по энергии общий для всех позиций. Ферми-факторы меняются, блоки C сохраняются.
    other = LT._bdd_real_plan(watched,rule,z.+.02,.35,.5)
    @test other.C==plan.C && LT._field_active_blocks(other)==support.active
    @test_throws ArgumentError watched.observe_scatter((;plan...,shifts=[0,2,8]))
    @test_throws DimensionMismatch LT._field_active_blocks((;plan...,C=zeros(3,2,1)))
    plan.C[end,end,end] = NaN
    @test_throws ArgumentError LT._field_active_blocks(plan)
end
end
