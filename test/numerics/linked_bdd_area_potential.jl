module LinkedBDDAreaPotentialTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function measured(U,next,profile)
    d=norm(next-U,Inf)
    return (;mu=U[1],profile,next,G=(;r_P=d,mean=sum(U)/length(U),delta_U=d))
end

@testset "Медленный корень при заданной Γ" begin
    for slopes in ([-.48],[.8],[.6,-.45,.3,-.14,.11,-.2])
        target=fill(.0625,length(slopes))
        target=vcat(target,-target)
        λ=vcat(slopes,slopes)
        full(U)=target+λ.*(U-target)
        direct=foldl((U,_)->full(U),1:19;init=zero(target))
        @test norm(full(direct)-direct,Inf)>1e-10
        inputs=Vector{Float64}[]
        buffer=similar(target)
        root=LT._area_potential_root(zero(target)) do U
            push!(inputs,copy(U))
            buffer.=(1 .+U)./length(target)
            measured(U,full(U),buffer)
        end
        rows=root.potential_trace
        @test !hasproperty(root,:potential_factors)
        @test root.roots==length(inputs)==length(rows)<20
        @test root.U==inputs[end] && root.mu==root.U[1]
        @test root.U≈target atol=1e-9
        @test getproperty.(rows,:U)==inputs
        @test getproperty.(rows[1:3],:move)==["initial","direct","vector"]
        @test all(r->r.rank==0 && r.factor==1.,rows[1:2])
        @test rows[2].U==full(rows[1].U)
        @test maximum(r->r.rank,rows)==min(5,length(slopes))
        if first(slopes)==.8
            @test rows[3].factor≈.8
        end
        for (i,r) in enumerate(rows)
            @test r.j==i && r.D==full(r.U)-r.U && r.mu==r.U[1]
            @test r.profile==(1 .+r.U)./length(target)
            @test r.delta_U==r.rP==norm(r.D,Inf)
            @test (max(r.rP,abs(r.mean),r.delta_U)<=1e-10)==(i==length(rows))
            i<3 && continue
            @test r.move=="vector" && 1<=r.rank<=5 && 0<r.factor<=1
            # Независимая опора через псевдообратную последних разностей.
            ix=max(1,i-6):i-1
            Y=diff(reduce(hcat,getproperty.(rows[ix],:D));dims=2)
            S=diff(reduce(hcat,getproperty.(rows[ix],:U));dims=2)
            a=rows[i-1]
            step=a.D-(S+Y)*(pinv(Y;rtol=sqrt(eps(Float64)))*a.D)
            @test r.U≈a.U+min(1.,4norm(a.D)/norm(step))*step atol=1e-13
            @test norm(r.U-a.U)<=4norm(a.D)+1e-15
        end
        @test LT._area_potential_report((;roots=root.roots),root).potential_trace==rows
    end
end

@testset "Проверка фактического ответа, вырождения и границ прогноза" begin
    t=[.0625,-.0625]
    function steps(values)
        n=Ref(0)
        root=LT._area_potential_root(zero(t)) do U
            n[]+=1
            measured(U,U+values[n[]]*t,[.5,.5])
        end
        @test root.roots==n[]==length(values)
        return root
    end
    # При неизменном D ранг равен нулю, в следующую оценку идёт прямой ход.
    rows=steps([1.,1.,.5,0.]).potential_trace
    @test getproperty.(rows,:move)==["initial","direct","direct","vector"]
    @test rows[3].U==2t && rows[4].U≈3t
    # Рост после экстраполяции. Измеряем прямой отклик и в последнем
    # переходе используем только разность между строками 3 и 4.
    rows=steps([1.,.5,-2.,-.5,0.]).potential_trace
    @test getproperty.(rows,:move)==["initial","direct","vector","direct","vector"]
    @test rows[4].U==rows[3].U+rows[3].D
    @test rows[5].U≈(-2/3)*t atol=1e-15
    # Скалярная проба имеет приоритет, но фактическое сжатие недостаточно.
    rows=steps([1.,-2.,1.,0.]).potential_trace
    @test getproperty.(rows,:move)==["initial","direct","scalar","vector"]
    @test rows[3].factor≈1/3 && rows[3].rank==0
    # При тех же наклонах и малом остатке полных шагов достаточно.
    q=steps([1e-6,5e-7,0.])
    @test keys(q)==(:U,:mu,:profile,:roots)
    @test q.U==1e-6*t+5e-7*t
    # Стационарная ошибка не даёт ложного успеха на исчерпании бюджета.
    calls=Ref(0)
    function drift(U)
        calls[]+=1
        return measured(U,U+t,[.5,.5])
    end
    @test_throws ErrorException LT._area_potential_root(drift,zero(t))
    @test calls[]==20
end

@testset "Некорректный вход внутреннего корня" begin
    t=[.0625,-.0625]
    @test_throws ArgumentError LT._area_potential_root(identity,Float64[])
    @test_throws ArgumentError LT._area_potential_root(identity,[NaN,0.])
    good=measured(t,t,[.5,.5])
    for bad in ((;mu=NaN),(;next=[Inf,0.]),(;profile=[0.,NaN]),
                (;G=(;good.G...,mean=-Inf)),(;G=(;good.G...,r_P=-1.)),
                (;G=(;good.G...,delta_U=NaN)))
        @test_throws ArgumentError LT._area_potential_root(U->merge(good,bad),t)
    end
    for bad in ((;next=[0.]),(;profile=[1.]))
        @test_throws DimensionMismatch LT._area_potential_root(U->merge(good,bad),t)
    end
    # Переполнение при построении секущей не должно проникать в следующий вход.
    large=fill(floatmax(Float64),2)
    rows=[(;U=t,D=large),(;U=-t,D=-large)]
    @test isnothing(LT._area_potential_vector(rows,1))
end
end
