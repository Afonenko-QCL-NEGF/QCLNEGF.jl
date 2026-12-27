module LinkedModularCellMomentIterationTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const INTEGRAL = (;level=2,guard_order=2)
const STEP = (;quadrature=:adaptive,cell_level=2,guard_order=2)
const KINETICS = ((:L1,:real_L1),(:L2,:real_L2),(:P1,:real_P1),(:P2,:real_P2))

function fixture(shift)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    q = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(:M5);shift,periods=3,workers=1,max_bytes=2^27,phases=17,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
    x = LT.linked_modular_seed(q;width=.075,mu=.031,potential=[-.014,.002,.018])
    if !iszero(shift)
        for k in 1:q.op.nk,e in 1:q.op.ne
            x.n[:,:,e,k] .*= 1+.08sin(.21*e+.7k)
            x.p[:,:,e,k] .*= 1+.09cos(.16*e-.4k)
        end
    end
    return q,x
end

# Прямая таблица Коши и заранее заданные узлы. Здесь нет отбора
# уровня, накопителей моментов или быстрого пути диагональных источников.
function reference(q,x,points)
    (;nz,ne,nk,step,en) = q.op
    Γ = x.n+x.p
    S = Array{ComplexF64}(undef,nz,nz,ne+2q.pad,nk)
    data = map(points) do (φ,w)
        LT._bdd_cell_segment!(S,Γ,φ-q.pad,0.,1)
        S[:,:,q.pad+1:q.pad+ne,:] .-= .5im .* Γ
        line = (;q.line...,z=en .+ φ*step)
        LT.linked_modular_green(line,x.U,S,x.n,x.p)
    end
    moment(key,j) = step/(2π)*sum(w*(2φ)^j*d[key] for ((φ,w),d) in zip(points,data))
    return (;real_L1=moment(:L,1),real_L2=moment(:L,2),
        real_P1=moment(:P,1),real_P2=moment(:P,2))
end

function ring_error(A,scale,compact=false)
    measure(X) = compact ? norm(diag(X)) : norm(X)
    return maximum(sum(measure(A[:,:,e,k]) for e in axes(A,3)) for k in axes(A,4))/scale
end

function check_history(entry)
    m = entry.moments
    @test (:kinetic_nested in entry.failures)==(maximum(m.nested)>1.e-3)
    @test (:kinetic_shifted in entry.failures)==(maximum(m.shifted)>1.e-3)
    @test (:nested in entry.failures)==!LT._modular_cell_agree(entry.change)
    @test (:shifted in entry.failures)==!LT._modular_cell_agree(entry.shifted)
    @test all(in(entry.failures),LT._modular_cell_moment_gates(m))
end

function check_level2(info,fejer,other,low,high)
    @test info.level==2 && info.count==7 && info.guard.points==12
    entry = only(info.history)
    check_history(entry)
    err(A) = ring_error(A,info.guard.scale,info.compact)
    for (key,L,P) in ((:m1,:real_L1,:real_P1),(:m2,:real_L2,:real_P2))
        # При подготовке ограничены диагоналями только вещественные
        # кинетики. Разность двух дуг всё равно берётся по полным блокам.
        measured = entry.moments[key]
        @test measured.kinetic≈err(fejer[L]+fejer[P]-high[key]) rtol=2.e-9 atol=2.e-11
        @test measured.contour≈ring_error(high[key]-low[key],info.guard.scale) rtol=2.e-9 atol=2.e-11
    end
    for (key,field) in KINETICS
        # На первом уровне t=0 и оба центрированных момента нулевые.
        @test entry.moments.nested[key]≈err(fejer[field]) rtol=2.e-9 atol=2.e-11
        @test entry.moments.shifted[key]≈err(fejer[field]-other[field]) rtol=2.e-9 atol=2.e-11
    end
end

function same_step(a,b)
    @test a.cells.info.level==b.cells.info.level
    @test a.cells.info.nodes==b.cells.info.nodes && a.cells.info.weights==b.cells.info.weights
    @test a.cells.low==b.cells.low && a.cells.high==b.cells.high
    @test isequal(a.cells.direct,b.cells.direct)
    for key in (:used,:data,:fresh,:profile,:moments,:metrics,:channels)
        @test isequal(a[key],b[key])
    end
end

# Искусственно портим только один контроль реального выхода. Каждый
# локальный сдвиг меньше порога, их сумма по модулю превышает порог.
# Суммы L+P по каждой ячейке и знаковые суммы по E остаются прежними.
function cancellation(q,control,m)
    D = zero(m.real_L1)
    D[1,1,1,1] = .00075*control.guard.scale
    D[1,1,2,1] = -D[1,1,1,1]
    original = (;moments=m)
    low = (;moments=(;m...,real_L1=m.real_L1+D,real_P1=m.real_P1-D))
    other = (;moments=(;m...,real_L2=m.real_L2+D,real_P2=m.real_P2-D))
    @test low.moments.real_L1+low.moments.real_P1≈m.real_L1+m.real_P1 atol=1.e-14
    @test other.moments.real_L2+other.moments.real_P2≈m.real_L2+m.real_P2 atol=1.e-14
    for (a,b,hit,miss) in ((low,original,:kinetic_nested,:kinetic_shifted),
            (original,other,:kinetic_shifted,:kinetic_nested))
        report = LT._modular_cell_moment_report(q,control,original,a,b)
        failures = LT._modular_cell_moment_gates(report)
        @test hit in failures && !(miss in failures)
        @test maximum((maximum(report.nested),maximum(report.shifted)))≈.0015 atol=1.e-14
    end
end

@testset "Моменты в плане и запрет неполного бюджета" begin
    q,x = fixture(-4)
    (;nz,ne,nk) = q.op
    plan(;kw...) = LT.linked_modular_cell_plan(nz,ne,nk,q.pad,q.workers;INTEGRAL...,kw...)
    off,on = plan(),plan(cell_moments=true)
    @test off==plan(cell_moments=false)
    @test !hasproperty(off,:cell_moments) && !hasproperty(off,:moment_bytes)
    @test on.cell_moments && on.moment_bytes>0 && on.extra_bytes==off.extra_bytes+on.moment_bytes
    @test on.max_real==off.max_real==7 && on.max_complex==off.max_complex==12
    limited = (;q...,max_bytes=q.storage.required_bytes+on.extra_bytes-1)
    @test_throws ArgumentError LT.linked_modular_cell_integral(limited,x;INTEGRAL...,cell_moments=true)
    @test_throws ArgumentError LT.linked_modular_step(q,x;cell_moments=true)
    @test_throws ArgumentError LT.linked_modular_iterate(q,x;cell_moments=true)
end

@testset "Общая мера в подготовке и полном шаге, сдвиг $shift" for shift in (0,-4)
    q,x = fixture(shift)
    saved = deepcopy(x)
    # Уровень 2 одновременно первый и последний. Дополнительные критерии
    # не могут изменить узлы и физический выход на этой фиксированной мере.
    base = LT.linked_modular_step(q,x;STEP...)
    off = LT.linked_modular_cell_integral(q,x;INTEGRAL...,cell_moments=false)
    @test isequal(base,off)
    @test !hasproperty(off.cells,:moments) && !hasproperty(only(off.cells.info.history),:moments)
    on = LT.linked_modular_cell_integral(q,x;INTEGRAL...,cell_moments=true)
    @test isequal(on,LT.linked_modular_step(q,x;STEP...,cell_moments=true))
    same_step(on,off)
    (;info,moments) = on.cells
    @test !info.compact && !info.coverage_verified
    @test keys(moments)==(:low_m1,:low_m2,:high_m1,:high_m2,:low_edge,:high_edge,
        :real_L1,:real_L2,:real_P1,:real_P2)
    low = LT.linked_modular_cell_guard(q,x;order=2,moments=true)
    high = LT.linked_modular_cell_guard(q,x;order=4,moments=true)
    @test (moments.low_m1,moments.low_m2,moments.low_edge)==(low.m1,low.m2,low.edge)
    @test (moments.high_m1,moments.high_m2,moments.high_edge)==(high.m1,high.m2,high.edge)
    t = sqrt(2.)/4
    fejer = reference(q,x,((-t,1/3),(t,1/3)))
    u,v,z = 7/32,9/32,inv(sqrt(3.))
    other = reference(q,x,((-v-u*z,u),(-v+u*z,u),(u-v*z,v),(u+v*z,v)))
    for (_,field) in KINETICS
        @test moments[field]≈fejer[field] rtol=2.e-9 atol=2.e-11
    end
    check_level2(info,fejer,other,low,high)
    cancellation(q,(;low,high,info.guard),moments)
    if !iszero(shift)
        # На следующем уровне вложенный контроль должен использовать
        # моменты предыдущего правила со старыми весами, а не центр.
        deeper = LT.linked_modular_step(q,x;quadrature=:adaptive,cell_level=3,
            guard_order=2,cell_moments=true)
        history = deeper.cells.info.history
        @test length(history)==2 && first(history)==only(info.history)
        check_history(last(history))
        for (key,field) in KINETICS
            gap = deeper.cells.moments[field]-moments[field]
            @test last(history).moments.nested[key]≈ring_error(gap,info.guard.scale) rtol=2.e-11
        end
    end

    opts = (;STEP...,accelerator=:diagonal,prepare=:damped,steps=1,free=1,blend=.37)
    plain = LT.linked_modular_iterate(q,x;opts...,cell_moments=false)
    seen = NamedTuple[]
    run = LT.linked_modular_iterate(q,x;opts...,cell_moments=true,observe=row->push!(seen,row))
    @test isequal(x,saved) && run.steps==length(seen)==2
    @test !hasproperty(only(only(plain.preparation).cell.history),:moments)
    @test !hasproperty(only(only(plain.checks).cell.history),:moments)
    prep,free = only(run.preparation),only(run.checks)
    @test prep==seen[1] && free==seen[2]
    @test prep.cell.compact && !free.cell.compact && free.cell===run.result.cells.info
    check_level2(prep.cell,fejer,other,low,high)
    check_history(only(free.cell.history))
    @test all(in(free.failures),free.cell.gates)
    @test (:quadrature in free.failures)==!isempty(only(free.cell.history).failures)
    same_step(run.result,plain.result)
    for key in (:n,:p,:U)
        expected = (1-opts.blend).*x[key] .+ opts.blend.*on.fresh[key]
        @test run.result.used[key]≈expected rtol=2.e-9 atol=2.e-11
    end
    updated = LT.linked_modular_cell_guard(q,run.result.used;order=4,moments=true)
    @test run.result.cells.moments.high_m1==updated.m1 && updated.m1!=high.m1
    @test run.result.cells.moments.high_m2==updated.m2 && updated.m2!=high.m2
    @test run.result.cells.moments.high_edge==updated.edge
end
end
