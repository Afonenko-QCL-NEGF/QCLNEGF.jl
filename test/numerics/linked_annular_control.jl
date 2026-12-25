module LinkedAnnularControlTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Площадь пика между узлами, на стыке и у края" begin
    # GL8 и GL16 без поиска обе пропускают большую часть узкой линии.
    center,width = .3673,.0001
    line(x) = width/((x-center)^2+width^2)
    area(a,b) = atan((b-center)/width)-atan((a-center)/width)
    for n in (8,16)
        rule = LT.gauss_rule(n)
        @test dot(rule.weights,line.((1 .+ rule.nodes)./2))/2 < area(0.,1.)/10
    end
    f(x) = (;number=line(x))
    a = LT.linked_resonance_integral(f,0.,1.;rtol=0.)
    @test a.accepted && a.method===:direct && a.reason===:tolerance
    @test minimum(abs.(a.peaks .- center))<1.e-12
    @test abs(a.value.number-area(0.,1.))<1.e-10
    @test a.error.number<=1.e-10
    @test sum(q->sum(q.weights),a.panels)≈1.
    @test all(q->all(>(0),q.weights),a.panels)
    # Спектральная площадь на соседних энергиях и по κ².
    b = LT.linked_resonance_integral(f,-.2,center;axis=:energy,rtol=0.)
    c = LT.linked_resonance_integral(f,center,1.;axis=:energy,rtol=0.)
    @test b.accepted && c.accepted
    @test b.value.number+c.value.number≈area(-.2,1.) atol=1.e-10
    d = LT.linked_resonance_integral(f,0.,1.;axis=:k2,unresolved=3,rtol=0.,
        max_evaluations=8192)
    @test d.accepted && d.fallback===:incomplete_poles && d.method===:direct
    @test 2d.value.number≈a.value.number atol=1.e-10
    @test sum(q->sum(q.weights),d.panels)≈.5
    @test d.evaluations<=8192
    # При наличии полного набора полюсов правило для |D|⁻² подтверждается
    # вложенной прямой квадратурой и независимым сдвинутым разбиением.
    e = LT.linked_resonance_integral(f,-.1,.8;poles=[center-width*im],max_evaluations=8192)
    @test e.accepted && e.method===:poles
    @test e.value.number≈area(-.1,.8) atol=1.e-8
    @test sum(e.candidate.weights)≈.9
    @test all(x->-.1<x<.8,e.candidate.nodes)
    @test all(>(0),e.candidate.weights)
    # Общий отказ сохраняет достигнутую оценку и не выдаёт ложного нуля.
    q = Ref(0)
    count_f(t) = (q[]+=1; f(t))
    failed = LT.linked_resonance_integral(count_f,0.,1.;max_evaluations=100)
    @test !failed.accepted && failed.reason===:budget
    @test q[]==failed.evaluations<=100
    @test failed.error.number>1.e-10
    pilot = LT.linked_resonance_integral(f,0.,1.;max_evaluations=3)
    @test !pilot.accepted && pilot.rule===:trapezoid && pilot.evaluations==3
    @test pilot.value.number≈(line(0.)+2line(.5)+line(1.))/4
    early = LT.linked_resonance_integral(f,0.,1.;max_evaluations=2)
    @test !early.accepted && early.reason===:budget && isnothing(early.error)
    @test isnothing(early.value) && isempty(early.panels)
    exhausted = LT.linked_resonance_integral(f,0.,1.;max_depth=0)
    @test !exhausted.accepted && exhausted.reason===:depth
    for kw in ((;axis=:other),(;order=0),(;poles=[.5]),(;unresolved=-1),
            (;scan=0),(;max_depth=-1),(;rtol=1.),(;atol=-1.))
        @test_throws ArgumentError LT.linked_resonance_integral(f,0.,1.;kw...)
    end
    @test_throws ArgumentError LT.linked_resonance_integral(f,-1.,1.;axis=:k2)
    @test_throws ArgumentError LT.linked_resonance_integral(x->(;number=NaN),0.,1.)
end

@testset "Модули до сложения по двум кольцам и каналам" begin
    f(x) = (;number=exp(4x),profile=[x^9,-x^9],current=[-x^10,x^10],
        spectrum=[0. im*x^12;-im*x^12 0.],power=x^14)
    a = LT.linked_resonance_integral(f,0.,1.;atol=1.e-4,rtol=0.)
    b = LT.linked_resonance_integral(x->map(-,f(x)),0.,1.;atol=1.e-4,rtol=0.)
    @test a.accepted && b.accepted
    rows = [(;ring=1,channel=:lo,index=4,integral=a),(;ring=2,channel=:la,index=5,integral=b)]
    result = LT.linked_resonance_budget(rows;atol=1.e-3,keep=1,original=f(0.),updated=f(1.))
    @test result.accepted && all(iszero,result.value)
    @test !iszero(result.error.number)
    @test result.error.number≈2a.error.number
    @test result.error.profile≈2a.error.profile
    @test result.solution_change==f(1.)
    @test result.measurement_change==map(-,f(0.))
    @test length(result.influential)==1
    high = only(result.influential)
    @test high.error.number+result.remainder.number≈result.error.number
    @test high.ring==1 && high.channel===:lo && high.index==4
    limited = LT.linked_resonance_budget(rows;atol=result.error.number/2)
    @test !limited.accepted && limited.reason===:total
    early = LT.linked_resonance_integral(f,0.,1.;max_evaluations=0)
    bad = LT.linked_resonance_budget([(;rows[1]...,integral=early)];atol=1.e-3)
    @test !bad.accepted && bad.first_failure==1 && isnothing(bad.value)
end

function small_case()
    κ = [0.,1.]
    chain = (;frame=Matrix{Float64}(I,2,2),diagonal=[.1 .85;.2 1.1],
        links=[-.03],x=[.25,.75],periods=3,hop=-.04,left=-.1,right=-.1)
    n = 5
    w = (;lower=complex.(0.1 .* collect(-1:3)),step=.1,centre=1:n,stride=1,
        voltage=.1,f=zeros(n),fb=ones(n),B=zeros(n),F=zeros(n),Fy=zeros(n),
        upper=complex.(0.1 .* collect(-1:3)))
    p = (;wk=[.25,.75]./(4π),spin_degeneracy=2.,target_dimless=.02,
        current_scale=1.e3,energy_scale_eV=.1,nz=2,nk=2,r=2)
    A = [.02 .002im;-.002im .015]
    B = [.01 -.003;-.003 .04]
    rep(M) = repeat(complex.(M),1,1,n,2)
    X = (;r=rep([0. .003im;-.003im .001]),n=rep(A),p=rep(B),U=[.001,-.002])
    return (;p,chain,w,rule=(first=-1,)),X,κ
end

@testset "Одна вещественная ячейка и прямой вход поля БДД" begin
    ctx,X,κ = small_case()
    (;w,p,chain) = ctx
    # Независимый штатный путь даёт прямую сумму на исходных узлах.
    out = LT._field_chain(chain,LT._field_frame(chain),w.lower,LT._field_full_sigma(X),
        X.U,w.step,w.stride,1;sources=LT._field_sources(X,w))
    raw = LT._field_density(p,w,out,out)
    m = LT._field_moments(p,w,chain,out,out,X,X)
    total = mapreduce(LT._resonance_add,Iterators.product(1:p.nk,w.centre)) do (k,j)
        cell = LT._annular_cell(ctx,X,k,j,κ,:k2)
        LT._resonance_scale(LT._annular_sample(cell,κ[k]^2),2π*p.wk[k])
    end
    @test total.number≈raw.direct_number atol=1.e-12
    @test total.profile≈raw.profile atol=1.e-12
    @test total.current≈m.direct atol=1.e-11
    @test total.power≈m.balance.used atol=1.e-12
    k,j = 1,4
    ref = LT.linked_annular_reference(ctx,X,k,j;κ)
    @test !hasproperty(ref,:integral)
    matrix = LT.linked_annular_reference(ctx,X,k,j;κ,matrices=true)
    (;G,L,P) = matrix.integral
    @test im*(G-G') ≈ L+P rtol=1.e-11
    @test w.step/(2π*p.wk[k])*(L+P) ≈ ref.value.spectrum rtol=1.e-11
    @test p.spin_degeneracy*w.step/(2π*p.target_dimless)*real(tr(L)) ≈ ref.value.number
    @test min(eigmin(Hermitian(L)),eigmin(Hermitian(P)))>=-1.e-12
    # Неодинаковые инжекции слева и справа. Полная матрица
    # на старых узлах против прямой квадратуры на серединах.
    different = deepcopy(X)
    different.n[:,:,j-1,k] .*= 2
    different.p[:,:,j+1,k] .*= 3
    faces = [0.,.25,1.]
    nodes = sqrt.([.125,.625])
    mid = LT.linked_bdd_resample(chain,κ,p.wk;nodes,faces)
    full = LT.linked_annular_reference(ctx,different,k,j;κ)
    direct = LT.linked_annular_resolution((;ctx...,chain=mid),different,k,j;
        κ=nodes,method=:direct,rtol=0.)
    @test direct.accepted
    for name in (:number,:profile,:current,:power,:spectrum)
        @test norm(direct.value[name]-full.value[name]) < 1.e-8
    end
    @test norm(full.value.current-ref.value.current)>1.e-6
    @test ref.closure<1.e-11 && ref.back<1.e-11 && length(ref.poles)==6
    atol = (;number=1.e-10,profile=1.e-10,current=1.e-9,spectrum=1.e-9,power=1.e-10)
    r = LT.linked_annular_resolution(ctx,X,k,j;κ,atol,rtol=0.)
    @test r.index==2 && r.j==j && r.k==k && r.energy==.2
    @test r.accepted && r.physical_validation===:pending
    for name in keys(atol)
        @test norm(r.value[name]-ref.value[name]) < atol[name]
    end
    fallback = LT.linked_annular_resolution(ctx,X,k,j;κ,depth=2,radius=100.,
        atol,rtol=0.,max_evaluations=8192)
    @test fallback.accepted && fallback.probe.unresolved>0
    @test fallback.method===:direct && fallback.fallback===:incomplete_poles
    @test length(fallback.probe.rejected)==fallback.unresolved
    @test all(t->any(q->q.lo==t,fallback.panels),fallback.hints)
    @test 0<fallback.numerical_error.current<=fallback.error.current
    # Искусственное нарушение эрмитовости запаздывающей части не должно
    # исчезнуть из бюджета даже при точном интегрировании гладкой функции.
    bad = (;X...,r=copy(X.r))
    bad.r[1,1,j,k] -= .001im
    reject = LT.linked_annular_resolution(ctx,bad,k,j;κ,atol,rtol=0.,method=:direct)
    @test !reject.accepted && reject.reason===:numerical_error
    @test reject.numerical_error.profile>atol.profile
    @test reject.error.profile>=reject.numerical_error.profile
    @test fallback.value.current≈ref.value.current atol=1.e-9
    e = LT.linked_annular_resolution(ctx,X,k,j;κ,axis=:energy,atol,rtol=0.)
    @test e.accepted && e.lo≈.15 && e.hi≈.25
    @test e.value.number≈sum(e.value.profile)
    @test eigmin(Hermitian(e.value.spectrum))>=-1.e-12
    @test_throws ArgumentError LT.linked_annular_reference(ctx,X,k,j;κ,max_dimension=5)
    @test_throws BoundsError LT.linked_annular_resolution(ctx,X,k,0;κ)
    @test_throws ArgumentError LT.linked_annular_resolution(ctx,X,k,j;κ=reverse(κ))
end

@testset "Площадь двух линий на соседних ячейках БДД" begin
    initial,Z,κ = small_case()
    e = [.05,.14998]
    slopes = [.36,.48]
    width = .0015
    fraction = [.1,.7]
    diagonal = e .+ slopes .* transpose(κ.^2)
    chain = (;initial.chain...,hop=0.,links=[0.],diagonal)
    w = (;initial.w...,voltage=0.,stride=0)
    ctx = (;initial...,chain,w)
    fill_rates(v) = repeat(complex.(Matrix(Diagonal(2width*v))),1,1,5,2)
    X = (;r=zero(Z.r),U=zero(Z.U),n=fill_rates(fraction),p=fill_rates(1 .- fraction))
    axis_area(a,b) = (atan.((b .- e)./width)-atan.((a .- e)./width))./π
    area = zeros(2)
    for j in 2:4
        cell = LT.linked_annular_resolution(ctx,X,1,j;κ,axis=:energy,rtol=0.)
        @test cell.accepted
        exact = axis_area(cell.lo,cell.hi)
        @test cell.value.spectrum≈Diagonal(exact) atol=1.e-10
        @test cell.value.profile≈(2ctx.p.wk[1]/ctx.p.target_dimless)*fraction.*exact atol=1.e-10
        @test iszero(cell.value.current) && abs(cell.value.power)<1.e-12
        area .+= real.(diag(cell.value.spectrum))
    end
    @test area≈axis_area(-.05,.25) atol=1.e-10
    k = LT.linked_annular_resolution(ctx,X,1,3;κ,axis=:k2,rtol=0.)
    @test k.accepted
    exact = (atan.((.1 .- e .- slopes.*k.lo)./width) .-
        atan.((.1 .- e .- slopes.*k.hi)./width)).*w.step./(π*(k.hi-k.lo).*slopes)
    @test k.value.spectrum≈Diagonal(exact) atol=1.e-10
end

@testset "Одна радиальная мера для связанных энергий и двух линий" begin
    initial,Z,κ=small_case()
    w=initial.w
    y=.04
    ctx=(;initial...,w=(;w...,upper=w.lower .+ im*y,F=fill(.4,5),Fy=fill(.3-.1im,5)))
    X=(;Z...,h=LT._field_full_sigma(Z))
    indices=[3,4]
    # Для квадратной единичной рамы при Σ(z)=const увеличение p на
    # 2yI переносит запаздывающую резольвенту на верхнюю линию.
    high=deepcopy(Z)
    for k=1:2,j=1:5
        high.p[:,:,j,k]+=2y*I
    end
    group=LT.linked_annular_group(ctx,X,1,indices;κ,order=12,rtol=0.,atol=1.e-9,
        max_evaluations=16384)
    @test group.accepted && group.indices==indices && all(>(0),group.weights)
    @test sum(group.weights)≈.125
    for (col,j) in enumerate(indices)
        direct=LT.linked_annular_reference(ctx,Z,1,j;κ,matrices=true)
        other=LT.linked_annular_reference(ctx,high,1,j;κ,matrices=true)
        @test group.value.current[:,col]≈direct.value.current atol=1.e-9
        @test group.value.profile[:,col]≈direct.value.profile atol=1.e-9
        for key in (:G,:L,:P)
            @test group.value[key][:,:,col]≈direct.integral[key] atol=1.e-9
        end
        @test group.value.upper[:,:,col]≈other.integral.G atol=1.e-9
        @test norm(group.value.G[:,:,col]-group.value.upper[:,:,col])>1.e-4
        c=-w.step*ctx.p.spin_degeneracy/(π*ctx.p.target_dimless)
        @test group.value.T[:,col]≈c*imag.(ctx.w.Fy[j]*diag(other.integral.G)) atol=1.e-9
        @test group.value.FA[:,col]≈c*imag.(ctx.w.F[j]*diag(direct.integral.G)) atol=1.e-9
    end
    failed=LT.linked_annular_group(ctx,X,1,indices;κ,max_evaluations=3)
    @test !failed.accepted && isempty(failed.nodes) && isempty(failed.weights)
    @test_throws ArgumentError LT.linked_annular_group(ctx,X,1,[3,3];κ)
    @test_throws ArgumentError LT.linked_annular_group(initial,X,1,indices;κ)
    @test_throws DimensionMismatch LT.linked_annular_group(ctx,Z,1,indices;κ)
end
end
