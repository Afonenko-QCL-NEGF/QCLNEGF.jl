module LinkedModularStepScoreTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Независимая опора для проверки самих допусков и соответствия имён.
const TOL = (;I=1.e-10,rP=1.e-9,mean=1.e-10,dU=1.e-7,wn=1.e-8,wp=1.e-8,
    width=1.e-8,dyson=1.e-8,psd_relative=1.e-10,jump=1.e-10,spread=.05,seam_L1=.05,
    continuity_L1=.05,collision_used=.05,collision_fresh=.05,continuity_max=.05,
    field_plus_used=5.e-5,field_plus_fresh=5.e-5,energy_continuity=5.e-5,seam_power=5.e-5,
    window=1.e-3)
const CLEAR = merge(map(zero,TOL),(;I=1.))
const SIGNED = (:I,:mean,:spread,:seam_L1,:continuity_L1,:collision_used,:collision_fresh,
    :continuity_max,:field_plus_used,:field_plus_fresh,:energy_continuity,:seam_power)

function score(m,shift=1)
    s = LT.linked_modular_step_score(m,shift)
    @test s.failures==LT.linked_modular_failures(m,shift)
    @test length(s.ratios)==20 && !hasproperty(s.ratios,:window)
    @test s.R==maximum(s.ratios)
    @test isempty(s.failures)==(s.R<=1 && s.W<=1)
    return s
end

@testset "Все границы полного полевого шага" begin
    names = (;I=:direct_number,rP=:poisson,psd_relative=:psd)
    for (key,tol) in pairs(TOL)
        name = get(names,key,key)
        signs = key in SIGNED ? (-1,1) : key===:psd_relative ? (-1,) : (1,)
        for sign in signs
            edge = CLEAR[key]+sign*tol
            # У числа вблизи единицы саму границу округляет сложение.
            low,high = sign>0 ? (prevfloat(edge),nextfloat(edge)) : (nextfloat(edge),prevfloat(edge))
            @test abs(low-CLEAR[key])<=tol<abs(high-CLEAR[key])
            for value in (low,edge,high)
                m = merge(CLEAR,NamedTuple{(key,)}((value,)))
                s = score(m,sign)
                d = abs(value-CLEAR[key])
                @test s.failures==(d>tol ? [name] : Symbol[])
                if key===:window
                    @test iszero(s.R) && s.W==d/tol
                else
                    @test iszero(s.W) && s.R==s.ratios[name]==d/tol
                end
            end
        end
    end
    @test iszero(score((;CLEAR...,psd_relative=.8)).R)
    mixed = (;CLEAR...,rP=2.e-9,jump=2.e-10,collision_fresh=-.1,seam_power=-.001,window=.003)
    @test score(mixed,-2).failures==[:poisson,:jump,:collision_fresh,:seam_power,:window]
    zero_field = (;mixed...,kms=2.e-10,maximum_current=.05)
    @test LT.linked_modular_failures((;CLEAR...,kms=0.,maximum_current=.1),0)==[:maximum_current]
    @test LT.linked_modular_failures(zero_field,0)==
        [:poisson,:jump,:kms,:collision_fresh,:seam_power,:window]
end

@testset "Нет оценки без полного прямого измерения в поле" begin
    for shift in (0,true,NaN)
        @test_throws ArgumentError LT.linked_modular_step_score(CLEAR,shift)
    end
    for key in (:I,:psd_relative,:continuity_max,:field_plus_fresh,:window)
        incomplete = (;(k=>v for (k,v) in pairs(CLEAR) if k!==key)...)
        @test_throws ArgumentError LT.linked_modular_step_score(incomplete,1)
    end
    for item in ((;kms=0.),(;after=1.),(;psd_relative=Inf),(;mean=NaN),(;window=-Inf),
            (;wp=missing),(;jump=nothing),(;wn=-1.),(;window=-.1),(;rP=floatmax(Float64)))
        @test_throws ArgumentError LT.linked_modular_step_score(merge(CLEAR,item),1)
    end
end

@testset "Инверсии при отборе по невязке" begin
    # Скалярные примеры с измеренными ведущими компонентами. Остальные
    # строки занулены, проверяется только правило сравнения.
    # M5, 9374 и 9415. Максимум по семи ненормированным строкам уменьшается.
    initial = (;CLEAR...,I=1.000411401535014,rP=.00047820445194469334,dU=4.2410978182642195e-6,
        mean=-3.678010931473182e-17,wn=.006134710254354843,wp=.014824054355248617,
        width=.014823390833724909,window=.4150337247382921)
    trial = (;CLEAR...,I=.9949362828066892,rP=.002023942545957962,dU=7.242375343212426e-6,
        mean=-1.8894630629768758e-17,wn=.010983414101701222,wp=.005170196577171657,
        width=.005170353736496525,window=.4261039969269545)
    raw(m) = max(abs(m.I-1.),m.rP,abs(m.mean),m.dU,m.wn,m.wp,m.width)
    a,b = score(initial),score(trial)
    @test raw(trial)<raw(initial)
    @test a.R==a.ratios.direct_number && b.R==b.ratios.direct_number
    @test 12.30<b.R/a.R<12.31

    # M8, 9414 и 9424. Оба максимума за восемь проверок достигнуты
    # на восьмой. Включение окна в максимум меняет порядок кандидатов.
    short = score((;CLEAR...,I=1.000000005991711,window=.3922753005934752))
    long = score((;CLEAR...,I=1.0000000000028064,window=.3922753006400136))
    @test short.R>1>long.R
    @test max(short.R,short.W)<max(long.R,long.W)
    @test short.failures==[:direct_number,:window] && long.failures==[:window]

    # M5, 9374. Первый прямой ответ и худший из восьми имеют разный ранг.
    damped = score((;CLEAR...,I=1.0131737604615252,window=.427700264873197))
    worst_damped = score((;CLEAR...,I=.9548792460318356,window=.4404506975281245))
    worst_transfer = score((;CLEAR...,I=.9341436083685855,window=.422151512505839))
    @test a.R<damped.R && worst_transfer.R>worst_damped.R
end

end
