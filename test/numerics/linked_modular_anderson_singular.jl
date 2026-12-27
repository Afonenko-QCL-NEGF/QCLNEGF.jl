module LinkedModularAndersonSingularTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Прежнее решение на тех матрицах, где оно существует. Сохраняется
# также измеренный до отсечения пик, даже если он превышает 50.
function original(G)
    ridge = max(1.e-42,minimum(diag(G))*1.e-12)
    c = (G+ridge*I)\ones(size(G,1))
    c ./= sum(c)
    peak = maximum(abs,c)
    if peak>50.
        fill!(c,0.)
        c[end] = 1.
    end
    return peak,c,ridge
end

@testset "Регулярные решения остаются прежними" begin
    large = [1.,1.01]*[1.,1.01]'
    for G in (zeros(1,1),zeros(3,3),ones(2,2),[2. .25; .25 1.],
            [1. 0.; 0. 1.e-30],large)
        expected = original(G)
        for g in (G,view(G,:,:))
            @test isequal(LT._modular_anderson_weights(g),expected)
            @test !LT._field_anderson_solution(g).failure
        end
    end
    peak,c,_ = LT._modular_anderson_weights(large)
    @test peak>50 && c==[0.,1.]
    @test_throws ArgumentError LT._field_anderson_solution(fill(NaN,2,2))
    @test_throws DimensionMismatch LT._field_anderson_solution(zeros(2,3))
end

@testset "Две одинаковые невязки и одна нулевая" begin
    for a in (2.0^-30,1.,2.0^30), order in ([1,2,3],[3,1,2],[1,3,2])
        G = [a a 0.; a a 0.; 0. 0. 0.][order,order]
        original_G = copy(G)
        result = LT._field_anderson_solution(G)
        (;peak,coeff,ridge,failure) = result
        @test !failure && ridge==a*1.e-12 && G==original_G
        # (2a+λ)c₁=λc₃, c₁=c₂. Нулевая невязка может быть
        # в начале окна. Возврат к последней пробе тогда неверен.
        expected = [ridge,ridge,2a+ridge][order]/(2a+3ridge)
        @test coeff≈expected atol=2.e-15 rtol=2.e-15
        @test peak==maximum(abs,coeff) && sum(coeff)≈1.
        @test (peak,coeff,ridge)==LT._modular_anderson_weights(view(G,:,:))
    end
end

function state(a)
    n,p = fill(complex(a),1,1,1,1),ones(ComplexF64,1,1,1,1)
    return (;r=n+p,n,p,h=ComplexF64[],U=[0.])
end

@testset "Подстановка, повторная сборка Грама и восстановление пробы" begin
    q = (;op=(;nz=1,ne=1,nk=1,wk=[1.],kT=.25),workers=1,storage=(;history=3))
    x,y = state(1.),state(2.)
    d = (;dU=[0.],profile=[0.],number=0.)
    for metric in (:fixed,:joint,:joint_floor)
        fixed = metric===:fixed
        h = fixed ? LT._field_history(x) : nothing
        replay = (;raw=zeros(3,3,6),gram=zeros(3,3),defects=NamedTuple[],metric,nz=1,kT=.25)
        for (i,u) in enumerate((y,y,x))
            if fixed
                trial,info = LT._field_trial!(h,x,u,1;depth=3,blend=.5)
                @test !hasproperty(info,:failure)
            else
                trial,h,info = LT._modular_anderson!(q,x,u,h,.5,metric,d,LT._field_clip!)
                j = info.joint
                saved = LT._modular_anderson_replay!(replay,(j.width,j.n,j.p),d,i)
                @test !hasproperty(j,:failure) && !hasproperty(saved,:failure)
                @test (saved.peak,saved.coeff,saved.ridge)==(info.peak,info.coeff,j.ridge)
            end
            i==3 || continue
            buffer = (;trial=h.trial,out=similar(last(h.trial)))
            peak,c,ridge = LT._modular_anderson_combine!(buffer,h.gram,1)
            @test ridge==maximum(abs,h.gram)*1.e-12
            @test (peak,c)==(info.peak,info.coeff)
            @test all(isfinite,c) && c[3]>.9999 && peak<=1.
            @test LT._field_unpack(buffer.out,x)==trial
        end
    end
end

@testset "После двух отказов прямой шаг отмечен отдельно" begin
    # Конечный Грам, но обе прибавки к диагонали дают переполнение.
    G = fill(floatmax(Float64),3,3)
    r = LT._field_anderson_solution(G)
    @test r.failure && r.peak==1. && r.coeff==[0.,0.,1.] && 0<r.ridge<Inf
    x = state(1.)
    y = (;x...,n=fill(complex(sqrt(floatmax(Float64))),1,1,1,1))
    trial,info = LT._field_trial!(LT._field_history(x),x,y,1;blend=.5)
    @test info.failure && info.peak==1. && info.coeff==[1.]
    @test trial.n==x.n+.5*(y.n-x.n) && all(isfinite,trial.n)
end

@testset "Старая БДД продолжает свой ряд при потере ранга" begin
    # Отрицательное собственное значение порядка первой поправки.
    # Нормировка равна единице, первый сдвиг делает строки одинаковыми.
    a = 1. - 10.0^(-13)
    for (G,exponent) in (([1. .25; .25 .5],-13),([a 1.; 1. a],-12))
        v = Symmetric(G+10.0^exponent*I)\ones(2)
        @test LT._width_extrapolate(G)==v/sum(v)
    end
    @test LT._width_extrapolate(zeros(3,3))==[0.,0.,1.]
end
end
