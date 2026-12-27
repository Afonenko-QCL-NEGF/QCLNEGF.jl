module LinkedModularCellMomentBlindTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Самостоятельная БДД с ячейками [−1,0], [0,1] в E₀ и двумя кольцами.
# В первом направлении Γ=2⁻⁷². Во втором Γ больше порога слабой
# ширины, но уровень удалён от окна на 1023, его вес меньше 2·10⁻¹³.
function reference(energy,shift,order)
    hop = -2.0^-130
    widths,centres = [.5,.5],[.25,.75]
    nodes,weights = [0.,1.],[.25,.75]./(4π)
    slope = fill(2.0^-100,2)
    base = [energy-shift*(.5-centres[1]),1024.]
    radial = (;nodes,weights,base,slope,faces=[0.,.25,1.])
    diagonal = base .+ slope .* transpose(nodes.^2)
    chain = (;diagonal,links=[hop],hop,left=-hop,right=-hop,periods=3,
        x=centres,radial,spatial=(;widths,centres))
    en = [-.5,.5]
    op = LT.LinkedModularKernels(2,2,2,centres,widths,nodes,en,weights,.2,1.,1,
        (),Int[],:elastic_cutoff,:diagonal,1,1,Int[],LT._ModularTerm[])
    line = LT.linked_modular_line(chain,en,1.,shift;periods=3,backend=:band,max_bytes=2^25)
    model = LT.linked_modular_model(:E0;representation=:bdd_coordinates)
    q = (;op,line,model,dispersion=:causal,pad=abs(shift),workers=1,
        storage=(;required_bytes=2^23),max_bytes=2^26)
    n = zeros(ComplexF64,2,2,2,2)
    p = zero(n)
    n[1,1,:,:] .= 2.0^-74
    p[1,1,:,:] .= 3*2.0^-74
    p[2,2,:,:] .= 2.0^-20
    x = (;n,p,U=zeros(2),mu=0.)
    low = LT.linked_modular_cell_guard(q,x;order,moments=true)
    high = LT.linked_modular_cell_guard(q,x;order=2order,moments=true)
    guard = LT._modular_cell_guard_summary(q,low,high,x)
    return q,(;low,high,guard)
end

# Преднамеренная подмена измерений на вещественной оси. Задаём узел t,
# общий положительный вес, номер ячейки и массы на каждом кольце.
# Нормировка атомов независима от дуг. Скачок G согласован с L+P.
function measure(q,atoms,compact;occupation=(.25,.25))
    step = q.op.step
    L = compact ? zeros(2,2,2) : zeros(ComplexF64,2,2,2,2)
    P = zero(L)
    moments = LT._modular_cell_moment_arrays((;L,P))
    @test sum(a->a[2],atoms)==1.
    for (t,w,e,mass) in atoms
        l,p = zero(L),zero(P)
        for k in 1:2
            i = compact ? (1,e,k) : (1,1,e,k)
            a = (2π/step)*(mass[k]/w)
            l[i...] = occupation[k]*a
            p[i...] = (1-occupation[k])*a
        end
        LT._modular_cell_moment_add!(moments,(;L=l,P=p),t/2,w,step)
        L .+= w .* l
        P .+= w .* p
    end
    return (;data=(;L,P,G=(-.5im).*(L.+P)),moments)
end

function check_mass(q,control,sample)
    (;high,guard) = control
    err = ndims(sample.data.L)==3 ?
        LT._modular_cell_compact_error(q,sample.data,high,guard.scale) :
        LT._modular_cell_mass_error(q,sample.data,high,guard.scale)
    @test isempty(LT._modular_cell_gates(guard,err))
    @test max(err.mass_error,get(err,:green_error,0.))<1.e-7
end

@testset "Линия смещена или расщеплена без изменения M₀" begin
    q,c = reference(.625,0,40)
    scale = c.guard.scale
    @test c.high.mass[1,1,2,2]≈1. atol=1.e-8
    @test c.high.m1[1,1,2,2]≈.25 atol=1.e-8
    @test c.high.m2[1,1,2,2]≈.25^2 atol=1.e-8
    # Меняем только второе кольцо. На трёх правилах повторяем один
    # пропуск, так что сравнение правил само его обнаружить не может.
    atoms(a,b,d) = ((-.25,.25,2,(0.,a)),(.25,.5,2,(1.,b)),(.75,.25,2,(0.,d)))
    for compact in (false,true)
        good = measure(q,atoms(0.,1.,0.),compact)
        moved = measure(q,atoms(1.,0.,0.),compact)
        split = measure(q,atoms(.5,0.,.5),compact)
        @test good.data==moved.data==split.data
        for sample in (good,moved,split)
            check_mass(q,c,sample)
        end
        for key in (:real_L1,:real_P1)
            @test good.moments[key]≈split.moments[key] atol=8eps(Float64)
        end
        for key in (:real_L2,:real_P2)
            @test good.moments[key]==moved.moments[key]
        end
        same(s) = LT._modular_cell_moment_report(q,c,s,s,s)
        @test isempty(LT._modular_cell_moment_gates(same(good)))
        for (sample,gate,key,gap) in ((moved,:moment_1,:m1,.5),(split,:moment_2,:m2,.25))
            report = same(sample)
            @test LT._modular_cell_moment_gates(report)==[gate]
            v = report[key]
            @test (v.peak.e,v.peak.k)==(2,2)
            @test v.peak.value≈gap/scale atol=1.e-8
            @test v.rings≈[0.,gap/scale] atol=1.e-8
            @test v.kinetic==maximum(v.rings)
            @test iszero(maximum(report.nested)) && iszero(maximum(report.shifted))
        end

        # Сумма остаётся правильной, но каждое из двух сравнений
        # меняет населённость на своём кольце.
        low = measure(q,atoms(0.,1.,0.),compact;occupation=(.25,.75))
        other = measure(q,atoms(0.,1.,0.),compact;occupation=(.75,.25))
        m = LT._modular_cell_moment_report(q,c,good,low,other)
        @test LT._modular_cell_moment_gates(m)==[:kinetic_nested,:kinetic_shifted]
        for r in (m.nested,m.shifted)
            @test r.L1≈.125/scale && r.P1≈.125/scale
            @test r.L2≈.03125/scale && r.P2≈.03125/scale
        end
    end
end

@testset "Линия на общей грани при согласных M₀, M₁, M₂" begin
    # Обеим ячейкам отдаём по половине массы в ближайшей внутренней
    # точке к грани E=0. В каждой ячейке свой знак первого момента.
    t = prevfloat(1.)
    atoms = ((-t,.5,2,(.5,.5)),(t,.5,1,(.5,.5)))
    for shift in (-1,0,1)
        q,c = reference(0.,shift,24)
        s = measure(q,atoms,false)
        check_mass(q,c,s)
        m = LT._modular_cell_moment_report(q,c,s,s,s)
        @test LT._modular_cell_moment_gates(m)==[:edge_risk]
        @test max(m.m1.kinetic,m.m2.kinetic)<1.e-6
        @test 0<m.edge.high_height<m.edge.low_height
        @test m.edge.rings≈fill(4/c.guard.scale,2) atol=1.e-6
        @test m.edge.risk==maximum(m.edge.rings)
    end
end
end
