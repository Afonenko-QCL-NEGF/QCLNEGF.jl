module LinkedModularAndersonTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function problem(;depth=3,workers=2)
    op = (;nz=3,ne=3,nk=2,wk=[.0625,.375],kT=.25)
    return (;op,storage=(;history=depth),workers)
end

# У двух колец разные веса. Поправки локализованы в разных энергиях,
# а комплексные связи отличают полную норму от суммы по диагонали.
function pair(step;diagonal=false)
    n = zeros(ComplexF64,3,3,3,2)
    p = zero(n)
    for k in 1:2, e in 1:3, i in 1:3
        n[i,i,e,k] = 8+.25i+.125k+.0625*e
        p[i,i,e,k] = 6+.5k+.25*e+.0625i
    end
    x = (;n,p,U=zeros(3),mu=0.)
    a,b = copy(n),copy(p)
    e,k = mod1(step,3),mod1(step,2)
    a[1,1,e,k] += .125step
    b[3,3,e,3-k] -= .0625step
    # В каждом окне есть общие элементы с разными знаками.
    a[2,2,1,1] += (-1)^step*.0625
    b[1,1,1,2] += .03125*(step-3)
    if !diagonal
        a[1,2,e,k] = complex(.125,-.0625step)
        a[2,1,e,k] = conj(a[1,2,e,k])
        b[1,3,e,3-k] = complex(-.0625step,.125)
        b[3,1,e,3-k] = conj(b[1,3,e,3-k])
        a[2,3,3,1] = complex(.0625step,(-1)^step*.0625)
        a[3,2,3,1] = conj(a[2,3,3,1])
    end
    # В ходе 4 старшая строка впервые покинет окно глубины 3.
    u = step in (1,5) ? .002 : 1.e-13*step
    v = step in (1,6) ? .003 : -2.e-13*step
    number = step==1 ? -.004 : 1.e-14*step
    y = (;n=a,p=b,U=[u,-u,0.],mu=0.)
    d = (;dU=y.U-x.U,profile=[v,0.,-v],number)
    return (;x,y,d)
end

function compact_state(x)
    pack(A) = [real(A[i,i,e,k]) for i in axes(A,1),e in axes(A,3),k in axes(A,4)]
    return (;n=pack(x.n),p=pack(x.p),x.U,x.mu)
end

function advance(q,row,history,metric;compact=false,blend=.5)
    x = compact ? compact_state(row.x) : row.x
    y = compact ? compact_state(row.y) : row.y
    X,Y = LT._modular_mix_state(x),LT._modular_mix_state(y)
    trial,h,info = LT._modular_anderson!(q,X,Y,history,blend,metric,row.d,LT._modular_clipper(x.n))
    return (;n=LT._modular_unmix(trial.n,x.n),p=LT._modular_unmix(trial.p,x.p),trial.U),h,info
end

# Независимая опора на всём окне. Обе половины эрмитовых матриц
# входят явно, старые скалярные произведения не переиспользуются.
# Сумму коэффициентов задаём множителем Лагранжа.
function reference(q,rows,metric,blend)
    m = length(rows)
    defects = map(rows) do r
        (;x,y,d) = r
        return (y.n+y.p-(x.n+x.p),y.n-x.n,y.p-x.p,d.dU,d.profile,d.number)
    end
    raw = zeros(m,m,6)
    for i in 1:m, j in 1:m, g in 1:6
        a,b = defects[i][g],defects[j][g]
        if g<=3
            for k in 1:q.op.nk
                raw[i,j,g] += q.op.wk[k]*real(dot(a[:,:,:,k],b[:,:,:,k]))
            end
        else
            raw[i,j,g] = g==6 ? a*b : dot(a,b)
        end
    end
    denominators = [maximum(raw[i,i,g] for i in 1:m) for g in 1:6]
    limited = fill(false,3)
    if metric===:joint_floor
        lower = [(1.e-10*q.op.kT)^2,(1.e-10/sqrt(q.op.nz))^2,(1.e-11)^2]
        limited .= lower .> denominators[4:6]
        denominators[4:6] .= max.(lower,denominators[4:6])
    end
    G = zeros(m,m)
    for g in 1:6
        denominators[g]>0 && (G += raw[:,:,g]/denominators[g])
    end
    ridge = max(1.e-42,minimum(diag(G))*1.e-12)
    lagrange = [G+ridge*I ones(m); ones(1,m) 0.]
    sol = lagrange \ [zeros(m);1.]
    coeff = sol[1:m]
    function mix(key)
        return sum(coeff[i]*((1-blend)*rows[i].x[key]+blend*rows[i].y[key]) for i in 1:m)
    end
    return (;raw,G,denominators,limited,ridge,coeff,n=mix(:n),p=mix(:p),U=mix(:U))
end

@testset "Шесть групп на скользящем окне, полная и компактная кинетика" begin
    q = problem()
    depth = q.storage.history
    blend = .5
    for compact in (false,true),metric in (:joint,:joint_floor)
        rows = [pair(i;diagonal=compact) for i in 1:6]
        saved = deepcopy(rows)
        history = nothing
        snapshots = []
        for i in eachindex(rows)
            m = min(depth,i)
            evicted = i>depth ? (first(history.residual),first(history.trial)) : nothing
            z,history,info = advance(q,rows[i],history,metric;compact,blend)
            @test keys(info)==(:peak,:coeff,:clipped,:amount,:joint)
            @test keys(info.joint)==(:width,:n,:p,:dU,:profile,:number,:denominators,:ridge,:limited)
            @test info.joint.limited isa Vector{Bool}
            @test length(history.residual)==length(history.trial)==length(history.defects)==m
            if !isnothing(evicted)
                @test history.residual[end]===evicted[1] && history.trial[end]===evicted[2]
            end
            ref = reference(q,rows[i-m+1:i],metric,blend)
            @test history.raw[1:m,1:m,:] ≈ ref.raw rtol=2.e-14
            @test history.gram[1:m,1:m] ≈ ref.G rtol=2.e-14
            for (g,key) in enumerate((:width,:n,:p))
                @test info.joint[key] ≈ ref.raw[:,end,g] rtol=2.e-14
            end
            for key in (:dU,:profile,:number)
                @test info.joint[key]==rows[i].d[key]
            end
            for g in 1:6
                @test info.joint.denominators[g] ≈ ref.denominators[g] rtol=2.e-14
            end
            @test info.joint.ridge ≈ ref.ridge rtol=2.e-14
            @test info.joint.limited==ref.limited
            @test info.coeff ≈ ref.coeff rtol=2.e-12 atol=1.e-14
            @test info.peak ≈ maximum(abs,ref.coeff) rtol=2.e-12
            @test info.clipped==0 && iszero(info.amount)
            expected = compact ? compact_state((;ref...,mu=0.)) : ref
            for key in (:n,:p,:U)
                @test z[key] ≈ expected[key] rtol=2.e-12 atol=1.e-16
            end
            push!(snapshots,(info,deepcopy(info)))
        end
        @test all(a==b for (a,b) in snapshots)
        @test rows==saved
        if metric===:joint_floor
            @test snapshots[3][1].joint.limited==[false,false,false]
            @test snapshots[4][1].joint.limited==[true,true,true]
            @test snapshots[5][1].joint.limited==[false,true,true]
            @test snapshots[6][1].joint.limited==[false,false,true]
        end
    end
end

@testset "До первого ограничения траектории совпадают" begin
    q = problem()
    a = b = nothing
    for i in 1:4
        row = pair(i)
        u,a,fixed = advance(q,row,a,:joint)
        v,b,floored = advance(q,row,b,:joint_floor)
        if i<4
            @test u==v && fixed==floored
        else
            @test fixed.coeff!=floored.coeff && u!=v
        end
    end
end

# После сдвига окна начальные элементы старых столбцов уже относятся
# к вытесненным шагам. Для столбца j в окне нужны только j последних.
@testset "Восстановление по журналу без длинных векторов" begin
    q = problem()
    (;nz,kT) = q.op
    for metric in (:joint,:joint_floor)
        history = nothing
        log = NamedTuple[]
        for i in 1:7
            row = pair(i)
            _,history,info = advance(q,row,history,metric)
            push!(log,info)
            m = min(q.storage.history,i)
            rows = log[i-m+1:i]
            raw,gram = zeros(m,m,6),zeros(m,m)
            for j in 1:m
                v = rows[j].joint
                for (g,key) in enumerate((:width,:n,:p))
                    raw[1:j,j,g] .= raw[j,1:j,g] .= last(v[key],j)
                end
                for a in 1:j
                    u = rows[a].joint
                    raw[a,j,4] = raw[j,a,4] = dot(u.dU,v.dU)
                    raw[a,j,5] = raw[j,a,5] = dot(u.profile,v.profile)
                    raw[a,j,6] = raw[j,a,6] = u.number*v.number
                end
            end
            short = (;metric,kT,nz,raw,gram)
            G,denominators,limited = LT._modular_anderson_gram!(short,m)
            peak,coeff,ridge = LT._modular_anderson_weights(G)
            @test (denominators,limited)==(info.joint.denominators,info.joint.limited)
            @test (peak,coeff,ridge)==(info.peak,info.coeff,info.joint.ridge)
            raw[m,m,1] = NaN
            @test_throws ArgumentError LT._modular_anderson_gram!(short,m)
        end
    end
    @test_throws DimensionMismatch LT._modular_anderson_weights(zeros(3,2))
    @test_throws ArgumentError LT._modular_anderson_weights(fill(NaN,1,1))
end

@testset "Нулевые группы, точное равенство пределу и округление полной Γ" begin
    q = problem()
    (;x) = pair(1)
    zero_d = (;dU=zeros(3),profile=zeros(3),number=0.)
    for metric in (:joint,:joint_floor)
        z,h,m = advance(q,(;x,y=x,d=zero_d),nothing,metric)
        @test z.n==x.n && z.p==x.p && z.U==x.U
        @test m.coeff==[1.] && m.joint.ridge==1.e-42 && iszero(h.gram)
        @test m.joint.limited==fill(metric===:joint_floor,3)
        @test iszero(m.joint.denominators[1:3])
        if metric===:joint
            @test iszero(m.joint.denominators)
        end
    end
    d = (;dU=[1.e-10*q.op.kT,0.,0.],profile=[1.e-10/sqrt(3.),0.,0.],number=1.e-11)
    row = (;x,y=(;x...,U=d.dU),d)
    _,_,m = advance(q,row,nothing,:joint_floor)
    @test !any(m.joint.limited)
    # Δn+Δp остаётся ненулевой, а Γ обоих входных состояний
    # округляется в одно и то же число.
    x.n[1,1,1,1] = 2.0^54
    x.p[1,1,1,1] = 1.
    y = deepcopy(x)
    y.p[1,1,1,1] += .5
    _,_,m = advance(q,(;x,y,d=zero_d),nothing,:joint)
    @test m.joint.width==m.joint.n==[0.]
    @test m.joint.p==[q.op.wk[1]/4]
end

@testset "Возврат к последней пробе и ограничение только после смешивания" begin
    q = problem(;depth=2)
    (;x) = pair(1)
    d = (;dU=zeros(3),profile=zeros(3),number=0.)
    for compact in (true,false)
        history = nothing
        for amplitude in (1.,1.01)
            y = deepcopy(x)
            y.n[1,1,1,1] += amplitude
            z,history,info = advance(q,(;x,y,d),history,:joint;compact)
            if amplitude>1.
                @test info.peak>50. && info.coeff==[0.,1.]
                @test first(z.n)==first(x.n)+.5*(first(y.n)-first(x.n))
            end
        end
        y = deepcopy(x)
        y.n[1,1,1,1] = -2.
        y.n[2,2,1,1] = -1.
        y.p[3,3,2,2] = -3.
        z,_,info = advance(q,(;x,y,d),nothing,:joint_floor;compact,blend=1.)
        @test info.clipped==2 && info.amount≈sqrt(14.)
        @test iszero(first(z.n)) && minimum(real,z.p)>=0
        @test y.p[3,3,2,2]==-3.
    end
end

@testset "Отказ при смене меры, размера и несовместимой поправке" begin
    q,row = problem(),pair(1)
    _,h,info = advance(q,row,nothing,:joint)
    @test_throws ArgumentError advance(q,row,h,:joint_floor)
    @test_throws ArgumentError advance(q,row,h,:fixed)
    @test_throws ArgumentError advance(problem(;depth=1),row,nothing,:joint)
    @test_throws ArgumentError advance(problem(;depth=2),row,h,:joint)
    @test_throws ArgumentError advance(q,row,h,:joint;compact=true)
    @test_throws ArgumentError advance(q,row,h,:joint;blend=0.)
    @test_throws ArgumentError advance((;q...,op=(;q.op...,wk=reverse(q.op.wk))),row,h,:joint)
    @test_throws ArgumentError advance(q,(;row...,d=(;row.d...,dU=zeros(3))),h,:joint)
    @test_throws ArgumentError advance(q,(;row...,d=(;row.d...,number=NaN)),h,:joint)
    @test_throws DimensionMismatch advance(q,(;row...,d=(;row.d...,profile=zeros(2))),h,:joint)
    @test length(h.trial)==1
    saved = deepcopy(row.d)
    fill!(row.d.profile,0.)
    fill!(row.d.dU,0.)
    @test info.joint.profile==saved.profile && info.joint.dU==saved.dU
    fill!(info.joint.profile,0.)
    fill!(info.joint.dU,0.)
    @test only(h.defects)==saved
end

end
