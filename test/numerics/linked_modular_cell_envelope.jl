module LinkedModularCellEnvelopeTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

const envelope = LT._modular_envelope
const measure! = LT._modular_envelope_add!
const combine! = LT._modular_envelope_merge!
const audit = LT.linked_modular_cell_envelope
const failures = LT._modular_envelope_failures
const rule = (;nodes=[-.25,.25],weights=[.5,.5])
const shifted = (;nodes=[-.125,.125],weights=[.25,.75])

function diagonal(d)
    nz,ne,nk = size(d)
    a = zeros(ComplexF64,nz,nz,ne,nk)
    for k in 1:nk, e in 1:ne, z in 1:nz
        a[z,z,e,k] = d[z,e,k]
    end
    return a
end

function moments(d,t)
    mass = diagonal(d)
    return (;mass,m1=t.*mass,m2=t^2 .* mass)
end

data(d) = (;L=.25 .* d,P=.75 .* d)
arrays(a,b) = (;high_min=a.minimum,high_max=a.maximum,union_min=b.minimum,union_max=b.maximum)

@testset "Полная и компактная фазы, след до экстремумов" begin
    a,b,u = ntuple(_->envelope(2,2,2),3)
    x = reshape(collect(1.:4.),1,2,2)
    for f in (cat(2x,6x;dims=1), cat(6x,2x;dims=1))
        # Добавим мнимую внедиагональ. Физические диагонали остаются теми же.
        full = diagonal(f)
        full[1,2,:,:] .= .25im
        full[2,1,:,:] .= -.25im
        @test measure!(a,data(f),π)===a
        @test measure!(b,data(full),π)===b
    end
    @test a==b
    @test a.minimum==cat(x,x,4x;dims=1)
    @test a.maximum==cat(3x,3x,4x;dims=1)
    @test all(a.maximum[3,:,:].<a.maximum[1,:,:].+a.maximum[2,:,:])
    saved = deepcopy(a)
    measure!(u,data(cat(zero(x),10x;dims=1)),π)
    @test combine!(u,a)===u
    @test u.minimum==cat(zero(x),x,4x;dims=1)
    @test u.maximum==cat(3x,5x,5x;dims=1)
    @test a==saved && a==b
end

@testset "Одни и те же моменты на двух опорах" begin
    # При равенстве максимумов (e=2,k=1) идёт раньше (e=1,k=2).
    f = reshape([1.,2.,2.,1.],1,2,2)
    d = cat(f,3*f;dims=1)
    m = moments(d,.25)
    a,u = envelope(2,2,2),envelope(2,2,2)
    measure!(a,data(zero(d)),2π)
    measure!(u,data(2d),2π)
    combine!(u,a)
    ext = arrays(a,u)
    saved = deepcopy((m,ext))
    result = audit(m,m,2.,rule,shifted,ext)
    @test (m,ext)==saved
    main,both = result.high,result.combined
    @test main.nodes==2 && both.nodes==5 && main.components==both.components==12
    @test !main.coverage_verified && !both.coverage_verified
    @test main.gaps==main.unreachable==12 && both.gaps==both.unreachable==0
    @test main.invalid_low==main.invalid_high==main.invalid_values==0
    @test failures(result)==[:support_gap,:support_mass]
    for worst in (main.gap,main.mass)
        @test worst.flag && worst.e==2 && worst.k==1 && worst.component==0
    end
    @test main.gap.left==-.25 && main.gap.right==.25
    @test main.gap.value==.75
    @test main.gap.lower≈3. atol=1.e-11
    @test main.mass.value==4. && main.mass.side===:above
    @test main.mass.minimum==main.mass.maximum==0.
    for first in (both.gap,both.mass)
        @test !first.flag && iszero(first.lower)
        @test first.e==first.k==first.component==1
    end
    @test both.mass.value==-.5 && both.mass.side===:none
    @test both.mass.minimum==0. && both.mass.maximum==1.
    # Сдвинутая проба попала в среднее. При совпадении берём левый зазор.
    @test both.gap.left==0. && both.gap.right==.125 && iszero(both.gap.value)
    # Сопоставление со скалярной операцией на следе в единицах до /scale.
    scalar = (;mass=8.,m1=2.,m2=.5)
    ref = LT.linked_modular_cell_support(scalar,scalar,LT.linked_modular_cell_support_plan(rule),
        [0.,0.];scale=2.,component=0)
    for field in (:gap,:mass), key in keys(ref[field])
        @test main[field][key]==ref[field][key]
    end
    reverse_rule(r) = (;nodes=reverse(r.nodes),weights=reverse(r.weights))
    @test result==audit(m,m,2.,reverse_rule(rule),reverse_rule(shifted),ext)
    # Строгое объединение с центром. Соседние числа Float64 различаются.
    extra = (;nodes=[-.25,-0.,.125,nextfloat(.125)],weights=fill(.25,4))
    @test audit(m,m,2.,rule,extra,ext).combined.nodes==5
    moved = moments(d,.75)
    changed = audit(moved,moved,2.,rule,shifted,ext)
    @test changed.combined.gaps==12 && changed.combined.gap.right==.5
    @test changed.combined.gap.left==.25
end

@testset "Каждая диагональ достижима, след недостижим" begin
    a,u = envelope(2,1,1),envelope(2,1,1)
    for x in ([1.,0.],[0.,1.])
        measure!(a,data(reshape(x,2,1,1)),2π)
    end
    for x in (0.,1.)
        measure!(u,data(fill(x,2,1,1)),2π)
    end
    combine!(u,a)
    for (x,side) in ((.75,:above),(.25,:below))
        base = moments(fill(x,2,1,1),.5)
        m = (;base.mass,m1=zero(base.m1),base.m2)
        r = audit(m,m,1.,rule,shifted,arrays(a,u))
        @test r.high.gaps==r.combined.gaps==r.combined.unreachable==0
        @test r.high.unreachable==1 && r.high.mass.component==0
        @test r.high.mass.minimum==r.high.mass.maximum==1.
        @test r.high.mass.side===side && r.high.mass.value==.5
        @test failures(r)==[:support_mass]
    end
end

@testset "Невалидные тройки, неопределённость дуг и порядок отказов" begin
    d = ones(1,4,1)
    low,high = moments(d,0.),moments(d,0.)
    low.m2[1,1,1,1] = -.25
    high.m1[1,1,2,1] = .25
    a = envelope(1,4,1)
    f = zero(d)
    f[1,3,1] = -.125
    measure!(a,data(f),2π)
    r = audit(low,high,1.,rule,shifted,arrays(a,a))
    for m in r
        @test m.invalid_low==m.invalid_high==m.invalid_values==2
        @test m.components==8 && m.unreachable==2
        @test m.mass.e==4 && m.mass.component==1
    end
    @test r.high.gaps==2 && r.high.gap.component==1 && r.combined.gaps==0
    @test failures(r)==[:support_invalid,:support_gap,:support_mass]
    low.m2[1,1,4,1] = -.25
    q = audit(low,high,1.,rule,shifted,arrays(a,a))
    @test failures(q)==[:support_invalid] && q.high.invalid_low==4
    @test !q.high.mass.flag && q.high.mass.side===:none && q.high.mass.e==1
    @test q.high.mass.value==1. && iszero(q.high.mass.lower)
    # У обеих дуг допустимые моменты. Разность дуг подавляет оба сигнала.
    a = measure!(envelope(1,1,1),data(fill(.99,1,1,1)),2π)
    high = moments(ones(1,1,1),0.)
    low = moments(fill(.98,1,1,1),0.)
    low.m2[1] = .25
    r = audit(low,high,1.,rule,shifted,arrays(a,a))
    @test isempty(failures(r))
    @test 0<r.high.gap.value<r.high.gap.uncertainty
    @test 0<r.high.mass.value<r.high.mass.uncertainty
end

@testset "Проверка формы, границ и конечности" begin
    @test_throws ArgumentError envelope(0,1,1)
    @test_throws ArgumentError envelope(typemax(Int),1,1)
    a,u = envelope(1,1,1),envelope(1,1,1)
    d = ones(1,1,1)
    m = moments(d,0.)
    @test_throws ArgumentError combine!(u,a)
    @test_throws ArgumentError measure!(a,data(d),0.)
    @test_throws ArgumentError measure!(a,data(fill(NaN,1,1,1)),1.)
    @test_throws ArgumentError measure!(a,data(fill(1+im,1,1,1)),1.)
    @test_throws DimensionMismatch measure!(a,data(ones(2,1,1)),1.)
    @test_throws DimensionMismatch combine!(a,envelope(1,1,2))
    @test_throws ArgumentError audit(m,m,1.,rule,shifted,arrays(a,u))
    measure!(a,data(d),2π)
    measure!(u,data(2d),2π)
    @test_throws ArgumentError audit(m,m,1.,rule,shifted,arrays(a,u))
    combine!(u,a)
    @test_throws ArgumentError audit(m,m,NaN,rule,shifted,arrays(a,u))
    @test_throws ArgumentError audit(m,m,1.,rule,(;nodes=[.5],weights=[1.]),arrays(a,u))
    @test_throws DimensionMismatch audit(m,moments(ones(1,2,1),0.),1.,rule,shifted,arrays(a,u))
    @test_throws DimensionMismatch audit(m,m,1.,rule,shifted,arrays(a,envelope(1,1,2)))
    m.m1[1] = Inf
    @test_throws ArgumentError audit(m,m,1.,rule,shifted,arrays(a,u))
end

end
