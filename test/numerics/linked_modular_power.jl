module LinkedModularPowerTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const tol = 2.e-11
const budget = 2^23

function populations(op)
    L = zeros(ComplexF64,op.nz,op.nz,op.ne,op.nk)
    P = similar(L)
    for k in 1:op.nk, e in 1:op.ne
        u = [cis(.14*e),.7+.3im*k,.2sin(.35*e-k)]
        v = [.45k,.3im,cis(.3*e)]
        L[:,:,e,k] .= .3I+u*u'
        P[:,:,e,k] .= .12I+v*v'
    end
    return L,P
end

function measure(op,L,P,units;check_pairs=true)
    parts = LT.linked_modular_scatter(op,L,P).by_channel
    out = LT.linked_modular_power(op,L,P,parts;units...,check_pairs)
    return out,parts
end

# Исходная реализация баланса на вещественной оси. Токовые поля здесь
# нулевые, потому что нужны только вклады столкновений в правой части.
function field_reference(op,L,P,part,units)
    (;nz,nk,ne,en,wk,step) = op
    prob = (;nz,nk,wk,spin_degeneracy=units.spin,units.current_scale,units.energy_scale_eV)
    grid = (;centre=1:ne,step,stride=round(Int,units.voltage/step),units.voltage,
        lower=complex.(en),upper=complex.(en),F=zeros(ne),B=zeros(ne),
        fb=ones(ne),Fy=zeros(ne))
    flow = zeros(nz+1,ne,nk)
    lo = (;kinetics=((;flow,green=L),(;flow,green=P)))
    hi = (;anti=zeros(ComplexF64,nz-1,ne,nk))
    chain = (;links=zeros(nz-1))
    return LT._field_moments(prob,grid,chain,lo,hi,part,part).balance
end

function check_errors(op,x,units)
    # Бюджет округления от прямых скоростей. При полном равновесии
    # нулевой физический результат не служит относительным знаменателем.
    a = tol*(x.gain+x.loss)
    b = a*units.energy_scale_eV*maximum(abs,op.en.-units.voltage/2)
    @test x.gain>0 && x.loss>0
    @test abs(x.collision)<=a
    @test abs(x.pairs.gain_error)<=a && abs(x.pairs.loss_error)<=a
    @test abs(x.pairs.power_error)<=b
    return a,b
end

@testset "Моменты каждого механизма и независимые потоки пар" begin
    c = joint_problem(;interface=:local_product)
    v = c.p.v
    build(;kw...) = LT.linked_modular_kernels(v;max_bytes=budget,kw...)
    op = build()
    L,P = populations(op)
    units = (;c.p.current_scale,c.p.energy_scale_eV,spin=c.p.spin_degeneracy,voltage=3op.step)
    y,parts = measure(op,L,P,units)
    @test keys(y)==op.channels
    for (name,item) in pairs(y)
        a,b = check_errors(op,item,units)
        ref = field_reference(op,L,P,parts[name],units)
        @test abs(item.collision-ref.collision_used)<=a
        @test abs(item.power-ref.used)<=b
        if name in (:IFR,:alloy,:impurity)
            @test abs(item.power)<=b
            @test item.pairs.elastic>0 && iszero(item.pairs.power)
        end
    end

    # Одинаковая температура электронов и обеих ветвей фононов.
    f = reshape([inv(1+exp((E-.01)/op.kT)) for E in op.en],1,1,:,1)
    eq,_ = measure(op,f.*L,(1 .- f).*L,merge(units,(;voltage=0.)))
    for item in eq
        _,b = check_errors(op,item,merge(units,(;voltage=0.)))
        @test abs(item.power)<=b
        @test abs(item.pairs.emission_power-item.pairs.absorption_power)<=b
    end
    @test eq.LO.pairs.emission≈eq.LO.pairs.absorption rtol=tol
    @test eq.acoustic.pairs.emission_power>0

    # По одной радиальной группе, только диагональ физической ковариации.
    mask = (;lo=false,impurity=false,alloy=false,ifr=false,other_groups=1,covariance=:diagonal)
    E0 = build(;mask...,la=:elastic_cutoff)
    elastic,_ = measure(E0,L,P,units)
    @test keys(elastic)==(:acoustic,)
    _,limit = check_errors(E0,elastic.acoustic,units)
    @test abs(elastic.acoustic.power)<=limit
    @test elastic.acoustic.pairs.elastic>0 && iszero(elastic.acoustic.pairs.emission)
    paired = build(;mask...,la=:inelastic_paired)
    A,B = zero(L),zero(P)
    A[1,1,21,1],B[1,1,20,2] = .7,.3
    loss,_ = measure(paired,A,B,units)
    check_errors(paired,loss.acoustic,units)
    @test loss.acoustic.power<0
    @test loss.acoustic.power≈-loss.acoustic.gain*op.step*units.energy_scale_eV rtol=tol
    @test iszero(loss.acoustic.pairs.absorption) && iszero(loss.acoustic.pairs.elastic)

    # Один переход LO. Начальная и конечная меры колец различаются.
    optical = build(;la=:off,impurity=false,alloy=false,ifr=false)
    low = 1
    high = low+op.stride
    A,B = zero(L),zero(P)
    A[1,1,high,1],B[1,1,low,2] = .7,.3
    lo,raw = measure(optical,A,B,units)
    @test keys(lo)==(:LO,)
    check_errors(optical,lo.LO,units)
    weight = units.spin*units.current_scale*op.step*op.wk[1]*op.wk[2]/(2π)
    rate = weight*.7*.3*(1+v.bose)*real(v.lo_covariance[1,1,1,2])
    expected = -op.stride*op.step*units.energy_scale_eV*rate
    @test lo.LO.gain≈rate rtol=tol
    @test lo.LO.power≈expected rtol=tol
    @test lo.LO.power<0 && iszero(lo.LO.pairs.absorption)
    inverse,_ = measure(optical,B,A,units)
    @test inverse.LO.power≈-expected*exp(-op.stride*op.step/op.kT) rtol=tol
    @test inverse.LO.power>0 && iszero(inverse.LO.pairs.emission)
    cheap = LT.linked_modular_power(optical,A,B,raw;units...)
    @test cheap.LO.power==lo.LO.power && isnothing(cheap.LO.pairs)

    # Подмена одной инжекции видна и в числе, и в первом моменте.
    altered = (;LO=(;n=2raw.LO.n,p=raw.LO.p))
    bad = LT.linked_modular_power(optical,A,B,altered;units...,check_pairs=true).LO
    @test bad.collision≈rate rtol=tol
    @test bad.pairs.gain_error≈rate rtol=tol
    @test bad.pairs.power≈expected rtol=tol
    @test bad.pairs.power_error≈rate*(op.en[low]-units.voltage/2)*units.energy_scale_eV rtol=tol

    # Прежняя амплитудная IFR с отдельными квадратичными формами.
    amp = joint_problem(;interface=:amplitude)
    ifr = LT.linked_modular_kernels(amp.p.v;max_bytes=budget,
        lo=false,la=:off,alloy=false,impurity=false)
    rough,_ = measure(ifr,L,P,units)
    _,b = check_errors(ifr,rough.IFR,units)
    @test abs(rough.IFR.power)<=b

    @testset "Неверная мера или набор вкладов" begin
        for change in ((;current_scale=0.),(;energy_scale_eV=-1.),(;spin=0),(;voltage=NaN))
            @test_throws ArgumentError LT.linked_modular_power(op,L,P,parts;merge(units,change)...)
        end
        @test_throws ArgumentError LT.linked_modular_power(op,L,P,nothing;units...)
        @test_throws ArgumentError LT.linked_modular_power(op,L,P,raw;units...)
        @test_throws ArgumentError LT.linked_modular_power(optical,A,B,(;LO=(;n=raw.LO.n));units...)
        @test_throws DimensionMismatch LT.linked_modular_power(op,L[:,:,2:end,:],P,parts;units...)
    end
end
end
