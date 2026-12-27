module LinkedModularCellMomentsTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

diagonal(A) = [real(A[i,i,e,k]) for i in axes(A,1), e in axes(A,3), k in axes(A,4)]

@testset "Нормировка dE/(2π), знак фазы и две независимые кинетики" begin
    L = repeat(ComplexF64[6 2im; -2im 4],1,1,3,2)
    P = repeat(ComplexF64[4 1-im; 1+im 8],1,1,3,2)
    for (a,b) in ((L,P),(diagonal(L),diagonal(P)))
        arrays = LT._modular_cell_moment_arrays((;L=a,P=b))
        @test keys(arrays)==(:real_L1,:real_L2,:real_P1,:real_P2)
        @test all(x->iszero(x) && typeof(x)==typeof(a) && size(x)==size(a),arrays)
        # ΔE=π, t=±1/2, вес каждой боковой точки 1/4. На центральном
        # узле оба момента равны нулю даже при большой массе.
        LT._modular_cell_moment_add!(arrays,(;L=20a,P=10b),0.,.5,π)
        @test all(iszero,arrays)
        LT._modular_cell_moment_add!(arrays,(;L=a,P=2b),-.25,.25,π)
        LT._modular_cell_moment_add!(arrays,(;L=4a,P=b),.25,.25,π)
        @test arrays.real_L1 == (3/16)*a
        @test arrays.real_L2 == (5/32)*a
        @test arrays.real_P1 == (-1/16)*b
        @test arrays.real_P2 == (3/32)*b
    end
end

function sample(compact)
    nz,ne,nk = 4,3,2
    q = (;op=(;nz,ne,nk))
    Z = zeros(ComplexF64,nz,nz,ne,nk)
    h = LT._modular_cell_moment_arrays((;L=Z,P=Z))
    h.real_L1[1,1,1,1] = 3
    h.real_P1[2,2,1,1] = 4
    h.real_L1[1,1,2,1] = -4
    h.real_P1[1,1,1,2] = 7
    h.real_L2[1,1,1,1] = 2
    h.real_L2[1,1,2,2] = 7
    h.real_P2[2,2,3,2] = 7
    b,c = deepcopy(h),deepcopy(h)
    # L1+P1 не меняется. Между энергиями разности тоже противоположны.
    b.real_L1[1,1,1:2,1] .+= [2.,-2.]
    b.real_P1[1,1,1:2,1] .-= [2.,-2.]
    b.real_L2[1,1,1,2] += 1
    b.real_P2[1,2,2,1] = 3im
    b.real_P2[2,1,2,1] = -3im
    c.real_L1[1,1,1,1] += 5
    c.real_L1[1,1,1,2] -= 5
    c.real_P1[1,1,1,2] += 1
    c.real_L2[1,1,1,1] -= .5
    c.real_P2[1,1,1,1] += .5
    high = (;mass=zero(Z),m1=zero(Z),m2=zero(Z),edge=[0. 4.; 2. 0.; 3. 0.],edge_height=.01)
    high.m1[1,2,2,1] = 3im
    high.m1[2,1,2,1] = -3im
    high.m2[1,1,2,2] = 3
    high.m2[2,2,3,2] = 3
    low = (;deepcopy(high)...,edge=fill(99.,ne,nk),edge_height=.02)
    low.m1[1,2,2,1] += 2im
    low.m1[2,1,2,1] -= 2im
    low.m1[1,1,1,2] += 2
    low.m1[1,1,3,2] -= 2
    low.m2[1,1,1:2,1] .+= 1
    control = (;low,high,guard=(;scale=2.))
    wrap(a) = (;moments=compact ? map(diagonal,a) : a)
    return q,control,wrap(h),wrap(b),wrap(c)
end

@testset "Блок, кольцо, максимум и контроль обеих дуг" begin
    for compact in (false,true)
        q,control,high,low,other = sample(compact)
        before = deepcopy((control,high,low,other))
        m = LT._modular_cell_moment_report(q,control,high,low,other)
        @test (control,high,low,other)==before
        @test keys(m)==(:m1,:m2,:edge,:nested,:shifted)
        @test keys(m.m1)==keys(m.m2)==(:contour,:kinetic,:peak,:rings,:guard_rings)
        @test keys(m.nested)==keys(m.shifted)==(:L1,:L2,:P1,:P2)
        # Норма первого блока 5. Во втором блоке 4 на диагонали
        # и пара ±3i вне неё. Самый большой блок в другом кольце.
        first_ring = (5+(compact ? 4. : sqrt(34.)))/2
        @test m.m1.rings ≈ [first_ring,3.5]
        @test m.m1.kinetic ≈ first_ring
        @test m.m1.peak == (;e=1,k=2,value=3.5)
        @test m.m1.guard_rings ≈ [sqrt(2.),2.]
        @test m.m1.contour == 2.
        @test m.m2.rings == [1.,4.] && m.m2.kinetic==4.
        @test m.m2.guard_rings == [1.,0.] && m.m2.contour==1.
        @test m.m2.peak == (;e=2,k=2,value=2.)
        @test m.edge == (;risk=5.,peak=(;e=1,k=2,value=4.),low_height=.02,
            high_height=.01,rings=[5.,4.])
        @test m.nested.L1==m.nested.P1==2. && m.nested.L2==.5
        @test m.nested.P2 ≈ (compact ? 0. : sqrt(18.)/2)
        @test m.shifted == (;L1=2.5,L2=.25,P1=.5,P2=.25)
        @test LT._modular_cell_moment_gates(m) == [:contour_m1,:moment_1,
            :contour_m2,:moment_2,:edge_risk,:kinetic_nested,:kinetic_shifted]
        twice = (;control...,guard=(;scale=1.))
        scaled = LT._modular_cell_moment_report(q,twice,high,low,other)
        @test scaled.edge.rings == 2m.edge.rings
        @test scaled.m1.guard_rings == 2m.m1.guard_rings
        @test scaled.m2.rings == 2m.m2.rings
        @test scaled.nested.L1 == 2m.nested.L1 && scaled.shifted.P2 == 2m.shifted.P2
    end
end

@testset "Границы допусков и сохранение порядка отказов" begin
    m1,m2 = (;contour=1.e-5,kinetic=0.),(;contour=0.,kinetic=1.e-3)
    edge = (;risk=1.e-3)
    nested = shifted = (;L1=0.,L2=1.e-3,P1=0.,P2=0.)
    m = (;m1,m2,edge,nested,shifted)
    gates = LT._modular_cell_moment_gates
    @test gates(m)==Symbol[]
    @test gates((;m...,m1=(;m1...,contour=nextfloat(1.e-5))))==[:contour_m1]
    @test gates((;m...,m1=(;m1...,kinetic=.000995)))==[:moment_1]
    @test gates((;m...,m2=(;contour=1.e-3,kinetic=0.)))==[:contour_m2]
    @test gates((;m...,m2=(;m2...,kinetic=nextfloat(1.e-3))))==[:moment_2]
    @test gates((;m...,edge=(;risk=nextfloat(1.e-3))))==[:edge_risk]
    @test gates((;m...,nested=(;nested...,P1=nextfloat(1.e-3))))==[:kinetic_nested]
    @test gates((;m...,shifted=(;shifted...,P2=nextfloat(1.e-3))))==[:kinetic_shifted]
    @test_throws ArgumentError gates((;m...,m1=(;m1...,kinetic=NaN)))
    @test_throws ArgumentError gates((;m...,edge=(;risk=Inf)))
    @test_throws ArgumentError gates((;m...,shifted=(;shifted...,L1=-1.)))
end

@testset "Неверные оси и нечисловые входы" begin
    q,control,high,low,other = sample(true)
    report = LT._modular_cell_moment_report
    full = last(sample(false))
    @test_throws DimensionMismatch report(q,control,high,low,full)
    Z = zeros(4,3,2)
    @test_throws DimensionMismatch LT._modular_cell_moment_arrays((;L=Z,P=zeros(4,2,3)))
    @test_throws DimensionMismatch LT._modular_cell_moment_arrays((;L=zeros(2,3),P=zeros(2,3)))
    @test_throws DimensionMismatch LT._modular_cell_moment_add!(high.moments,
        (;L=zeros(4,2,3),P=zeros(4,2,3)),.1,1.,1.)
    for (phase,w,step) in ((-.5,1.,1.),(.5,1.,1.),(0.,-1.,1.),(.1,1.,0.),(.1,Inf,1.))
        @test_throws ArgumentError LT._modular_cell_moment_add!(high.moments,(;L=Z,P=Z),phase,w,step)
    end
    for scale in (0.,-1.,Inf,NaN)
        @test_throws ArgumentError report(q,(;control...,guard=(;scale,)),high,low,other)
    end
    fake = (;control.low...,m1=Z)
    @test_throws DimensionMismatch report(q,(;control...,low=fake),high,low,other)
    bad = (;control.high...,edge_height=0.)
    @test_throws ArgumentError report(q,(;control...,high=bad),high,low,other)
    corrupted = deepcopy(control)
    corrupted.low.edge[1,1] = -eps()
    @test_throws ArgumentError report(q,corrupted,high,low,other)
    corrupted = deepcopy(control)
    corrupted.low.m2[1,2,1,1] = NaN
    @test_throws ArgumentError report(q,corrupted,high,low,other)
    other.moments.real_P2[1,2,1] = Inf
    @test_throws ArgumentError report(q,control,high,low,other)
end

end
