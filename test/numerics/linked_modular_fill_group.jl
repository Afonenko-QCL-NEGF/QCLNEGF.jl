module LinkedModularFillGroupTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const start = LT.linked_modular_fill_group

# Три слоя, шаг исходной сетки 4 мэВ, передача LO пять шагов.
# Подбираем донорный лист только у синтетической задачи с заранее
# известным исходным I. При заданных n,p,U обращение не зависит от
# свежего рассеяния. Геометрию, ядра и паспорт собираем повторно.
function fixture(id,shift,factor,want;empty=false)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    function build(p)
        g = build_grids(p,n,s)
        q = LT.linked_modular_problem(p,n,s,g,build_profiles(p,n,s,g),
            LT.linked_modular_model(id);shift,periods=3,workers=1,max_bytes=2^27,
            la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
        return isone(factor) ? q : LT.linked_modular_offgrid(q,factor)
    end
    q = build(phys)
    x = LT.linked_modular_seed(q;width=.09,mu=iszero(shift) ? .076 : 1.2,
        potential=[.017,-.003,-.013])
    if !iszero(shift)
        for k in 1:q.op.nk,e in 1:q.op.ne,j in 1:q.op.nz
            width = .09+.012sin(.3*e+.43j+.5k)
            f = empty && mod1(e,factor)==1 ? 0. : .31+.04cos(.1*e+.13j+.42k)
            x.n[j,j,e,k] = width*f
            x.p[j,j,e,k] = width*(1-f)
        end
        x.n[2,2,2,1] = x.p[2,2,2,1] = 0.
    end
    raw = LT.linked_modular_step(q,x;audit=false)
    donor = phys.N_dop²ᴰ*(raw.metrics.I/want)
    calibrated = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(phys,k)
        for k in fieldnames(PhysicalParameters))...)
    return build(calibrated),x
end

# Явный след с мерой по физическому кольцу и всей энергии. Метки
# в этих примерах известны из сдвигов, граф решателя не используем.
function numbers(q,L,count)
    charge = zeros(count)
    for k in 1:q.op.nk,e in 1:q.op.ne
        value = q.op.wk[k]*real(tr(L[:,:,e,k]))
        charge[mod1(e,count)] += value
    end
    return charge .* (q.units.spin*q.op.step/(2π*q.units.target_dimless))
end

function check_pair(q,x,count,want;fraction=.01)
    saved = deepcopy(x)
    a,b = 1,count
    cases = map((-1,0,1)) do sign
        (;state,info) = start(q,x;a,b,sign,fraction)
        @test info.groups==count
        @test info.labels==mod1.(1:q.op.ne,count)
        @test (info.a,info.b,info.sign,info.fraction)==(a,b,sign,fraction)
        @test info.I_before≈want atol=1e-10
        @test abs(info.I_base-1)<=1e-10
        @test abs(info.I_start-1)<=1e-10
        @test sum(info.before)≈info.I_before atol=1e-10
        @test sum(info.base)≈info.I_base atol=1e-10
        @test info.t==fraction*min(info.H[a],info.H[b])>0
        @test info.gamma_error<=8eps(Float64)
        @test info.group_error<=1e-10
        @test state.U==x.U && state.mu===x.mu
        @test all(A->all(B->!Base.mightalias(A,B),(x.n,x.p,x.U)),(state.n,state.p,state.U))
        @test !Base.mightalias(state.n,state.p)
        @test state.n+state.p≈x.n+x.p rtol=8eps(Float64)
        for X in (state.n,state.p)
            @test all(z->isreal(z) && real(z)>=0,X)
            @test all(isdiag(view(X,:,:,e,k)) for e in 1:q.op.ne,k in 1:q.op.nk)
        end
        # Полная первая подстановка с настоящими швами и дисперсией,
        # без применения _modular_charge_trial и без подмены свежим входом.
        r = LT.linked_modular_step(q,state;check_pairs=true)
        charge = numbers(q,r.data.L,count)
        @test r.metrics.I≈info.I_start atol=1.e-10
        @test abs(r.metrics.I-1)<=1.e-10
        @test charge≈info.start atol=1.e-10
        @test LT.linked_modular_groups(q,r).charge≈charge atol=1.e-10
        if want>1.
            @test info.amount≈(want-1)/want atol=1.e-10
            @test iszero(info.capacity)
        elseif want<1.
            @test info.amount<0 && info.capacity>0
            @test -info.amount*info.capacity≈1-want atol=1.e-10
        else
            @test iszero(info.amount) && iszero(info.capacity)
        end
        return (;state,info,r,charge)
    end
    minus,base,plus = cases
    @test isequal(x,saved)
    @test !Base.mightalias(plus.state.n,minus.state.n)
    @test !Base.mightalias(plus.state.p,minus.state.p)
    @test !Base.mightalias(plus.state.U,minus.state.U)
    @test minus.info.H≈base.info.H
    @test plus.info.H≈base.info.H
    @test minus.info.t≈base.info.t
    @test plus.info.t≈base.info.t
    signal = zeros(count)
    signal[a],signal[b] = base.info.t,-base.info.t
    @test plus.charge-base.charge≈signal atol=1.e-10
    @test base.charge-minus.charge≈signal atol=1.e-10
    @test (plus.state.n+minus.state.n)/2≈base.state.n rtol=8eps(Float64)
    @test (plus.state.p+minus.state.p)/2≈base.state.p rtol=8eps(Float64)
    @test (plus.r.profile+minus.r.profile)/2≈base.r.profile atol=1.e-10
    S = LT.linked_modular_sigma(x.n,x.p;pad=q.pad,workers=1)
    for y in cases
        T = LT.linked_modular_sigma(y.state.n,y.state.p;pad=q.pad,workers=1)
        @test T≈S rtol=2.e-12
        @test y.r.data.G≈base.r.data.G rtol=1.e-10
        @test y.r.data.L+y.r.data.P≈base.r.data.L+base.r.data.P rtol=1.e-10
    end
    for key in (:L,:P,:face_current)
        mean = (plus.r.data[key]+minus.r.data[key])/2
        @test mean≈base.r.data[key] rtol=1.e-10 atol=1.e-10
    end
    # Полная проба R отдельно от компактного пути Solver.
    R = zero(x.n)
    for i in eachindex(R)
        n,p = real(base.state.n[i]),real(base.state.p[i])
        iszero(n+p) || (R[i] = n*p/(n+p))
    end
    H = LT.linked_modular_green(q.line,x.U,S,R,x.n+x.p-R)
    @test numbers(q,H.L,count)≈base.info.H atol=1.e-10
    return (;minus,base,plus)
end

@testset "Парные старты в поле, обе стороны общей поправки числа" begin
    for (id,m,s,count,want,fraction) in ((:M5,1,3,3,1.3,.01),(:M8,-2,5,5,.82,.1),
            (:M3,5,1,5,1.2,1.),(:M4,-5,3,15,.9,.025))
        q,x = fixture(id,m,s,want)
        @test q.line.shift==m*s
        y = check_pair(q,x,count,want;fraction)
        # Перестановка номеров эквивалентна перемене знака.
        other = start(q,x;a=count,b=1,sign=1,fraction)
        @test other.state.n≈y.minus.state.n rtol=2.e-12
        @test other.state.p≈y.minus.state.p rtol=2.e-12
        @test iszero(other.state.n[2,2,2,1]) && iszero(other.state.p[2,2,2,1])
        @test !isapprox(y.plus.charge,y.minus.charge;rtol=1.e-6)
    end
end

# Измеритель одной взаимной пары разных фаз при тепловом нуле.
# У него единичная диагональная вершина и точное отношение Бозе.
function flux(q,data,a,b,count)
    up = down = 0.
    for e in a:count:q.op.ne, k in 1:q.op.nk,j in 1:q.op.nz
        h = e+b-a
        h<=q.op.ne || continue
        w = q.op.wk[k]^2*q.op.step
        ratio = exp((q.op.en[e]-q.op.en[h])/q.op.kT)
        up += w*ratio*real(data.L[j,j,e,k])*real(data.P[j,j,h,k])
        down += w*real(data.L[j,j,h,k])*real(data.P[j,j,e,k])
    end
    return (;up,down,net=down-up)
end

@testset "Нормированная нулевая опора и знак линейного отклика обмена" begin
    q,x = fixture(:M5,0,3,1.)
    (;minus,base,plus) = check_pair(q,x,3,1.)
    @test base.state==x
    @test base.r.metrics.kms<=1.e-10
    @test plus.r.metrics.kms>1.e-10 && minus.r.metrics.kms>1.e-10
    a,b = 1,3
    m,o,p = map(y->flux(q,y.r.data,a,b,3),(minus,base,plus))
    @test o.up>0 && o.down>0
    @test o.down≈o.up rtol=1.e-10
    @test p.net<0<m.net
    (;H,t) = base.info
    @test (p.net-m.net)/2≈-o.up*t*(1/H[a]+1/H[b]) rtol=1.e-8
    @test_throws ArgumentError start(q,(;x...,n=.5 .* x.n,p=x.p+.5 .* x.n);a,b,sign=0)
end

@testset "Отказы по группам, ёмкости, знаку, сетке и плану" begin
    q,x = fixture(:M5,1,3,1.3)
    args = (;a=1,b=3,sign=1)
    for (a,b,sign) in ((0,1,1),(1,4,0),(2,2,1),(1,3,-2),(3,2,2))
        @test_throws ArgumentError start(q,x;a,b,sign)
    end
    for fraction in (0.,-1.,NaN,Inf,nextfloat(1.),floatmin(Float64))
        @test_throws ArgumentError start(q,x;args...,fraction)
    end
    @test_throws ArgumentError start(q,(;x...,n=-x.n);args...)
    @test_throws ArgumentError start(q,(;x...,mu=Inf);args...)
    @test_throws ArgumentError start(q,(;x...,U=x.U[2:end]);args...)
    broken = deepcopy(x)
    broken.p[1,2,1,1] = broken.p[2,1,1,1] = 1.e-14
    @test_throws ArgumentError start(q,broken;args...)
    bad = (;x...,n=zero(x.n),p=x.p+x.n,mu=-1.e6)
    @test_throws ArgumentError start(q,bad;args...)
    @test_throws ArgumentError start((;q...,pad=0),x;args...)
    @test_throws ArgumentError start((;q...,dispersion=:truncated),x;args...)
    op = deepcopy(q.op)
    op.wk[1] *= 2.
    @test_throws ArgumentError start((;q...,op),x;args...)
    labels = deepcopy(q.groups)
    labels.labels[1] = 2
    @test_throws ArgumentError start((;q...,groups=labels),x;args...)
    q1,x1 = fixture(:M5,1,1,1.3)
    @test_throws ArgumentError start(q1,x1;a=1,b=2,sign=1)
    q2,x2 = fixture(:M5,1,3,1.3;empty=true)
    @test_throws ArgumentError start(q2,x2;args...)
    q3,x3 = fixture(:M9,1,3,1.3)
    @test_throws ArgumentError start(q3,x3;args...)
    (;nz,ne,nk) = q.op
    bytes = LT.linked_modular_fill_group_bytes
    @test_throws ArgumentError bytes(0,ne,nk)
    @test_throws ArgumentError bytes(typemax(Int),ne,nk)
    extra = bytes(nz,ne,nk)
    @test extra>sizeof(x.n)+sizeof(x.p)+sizeof(x.U)
    required = q.storage.required_bytes+extra
    @test_throws ArgumentError start((;q...,max_bytes=required-1),x;args...)
    @test start((;q...,max_bytes=required),x;args...).info.extra_bytes==extra
end
end
