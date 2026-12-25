@testset "Предел переноса заряда между двумя инжекциями" begin
    # Единичный вес, F=0. В этой задаче Q = T+n, I = n.
    p=(;nz=1,nk=1,r=1,wk=[1.],spin_degeneracy=1,target_dimless=1.)
    w=(;centre=1:1,step=2π,f=[.75],fb=[.25],F=[0.],B=[.75],Fy=[1. + 0im],stride=1)
    function setup(n,h,T=0.)
        x=(;n=fill(complex(n),1,1,1,1),p=fill(complex(h),1,1,1,1))
        v(a)=(;green=fill((1+2im)*a,1,1,1,1),density=fill(a,1,1,1),flow=fill(-.5a,2,1,1))
        lo=(;kinetics=(v(n),v(h),v(.25n),v(.75h)))
        hi=(;diagonal=fill(-.5im*T,1,1,1))
        return x,lo,hi
    end
    for (n,h,full) in ((2.,4.,true),(1.25,4.,false),(.25,1.,false),(1.,1.,false))
        x,lo,hi=setup(n,h)
        old=deepcopy(x)
        used,charge,transfer=LT._field_prepare(p,w,x,lo,hi,true)
        @test x==old
        @test hasproperty(transfer,:thermal_response)==full
        if full
            @test transfer==(;before=1.,amount=-.5,response=2.,thermal_response=.5)
        end
        @test transfer.before==n-1
        @test charge.direct_number==charge.number==1.
        @test used.n+used.p==old.n+old.p
        @test real(only(used.n))==1.
        # Пересборка с нуля проверяет в том числе порядок записи в общий буфер.
        _,direct,_=setup(1.,n+h-1.)
        @test lo.kinetics[1:2]==direct.kinetics[1:2]
        @test charge==LT._field_density(p,w,direct,hi)
    end
    for (n,h,T) in ((2.,1.,1.5),(.1,1.,0.))
        x,lo,hi=setup(n,h,T)
        old=deepcopy((x,lo,hi))
        @test_throws LT._FieldTransferRange LT._field_prepare(p,w,x,lo,hi,true)
        @test (x,lo,hi)==old
        used,charge,transfer=LT._field_prepare(p,w,x,lo,hi,false)
        @test used===x && iszero(transfer.amount)
        @test charge.number==T+n
    end
    x,lo,hi=setup(2.,1.)
    lo.kinetics[3].density[1]=NaN
    @test_throws ErrorException LT._field_prepare(p,w,x,lo,hi,true)
end

@testset "Деление только недопустимой пробы поля" begin
    data(a)=(;r=[a],n=[2a],p=[3a],h=[im*a],U=[-a])
    anchor=data(0.)
    trial=data(1.)
    failure=LT._FieldTransferRange(3.,.25,2.)
    seen=Float64[]
    value,h=LT._field_retry!(trial,anchor) do x
        push!(seen,only(x.r))
        @test x==data(last(seen))
        last(seen)>.125 && throw(failure)
        x
    end
    @test seen==[1.,.5,.25,.125]
    @test value==data(.125) && anchor==data(0.)
    @test h.fraction==.125 && length(h.rejected)==3
    @test all(q->q==(;before=3.,thermal_response=.25,occupied=2.),h.rejected)
    @test LT._field_retry!(identity,trial,anchor)==(trial,nothing)
    @test_throws ErrorException LT._field_retry!(x->error("ошибка записи"),trial,anchor)
    @test trial==data(.125)
    trial=data(1.)
    @test_throws LT._FieldTransferRange LT._field_retry!(x->throw(failure),trial,anchor)
    @test trial==data(1/256)
end

@testset "Одна доля прямого числа на полевой квадратуре" begin
    for (number,thermal,channel,amount) in ((2.,0.,:occupied,-.5),(.25,1.5,:thermal,.5),
            (0.,1.,:thermal,1.),(1.,.25,:none,0.),(1. + eps(),0.,:none,0.))
        x=LT._area_charge_fraction(number,thermal)
        @test x.before==number-1 && x.thermal==thermal
        @test x.channel===channel && x.amount==amount
        @test abs(number+x.amount*x.response-1.)<=1e-14
    end
    for (number,thermal) in ((.25,.5),(.9,0.),(0.,prevfloat(1.)))
        @test_throws LT._FieldTransferRange LT._area_charge_fraction(number,thermal)
    end
    for bad in (NaN,Inf,-1.)
        @test_throws ArgumentError LT._area_charge_fraction(bad,1.)
        @test_throws ArgumentError LT._area_charge_fraction(1.,bad)
    end
end
