module LinkedFieldResponseTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Асимметричная сетка по кольцам, неполные группы по энергии, два
# узла внутри каждого кольца и один фононный сдвиг. Матрицы ковариаций,
# сплав и интерфейсные зонды проходят через штатную свёртку.
function fixture(s;phonon=true)
    chain = (;diagonal=[.105 .118;.145 .157;.203 .231],links=[-.088,-.109],
        hop=-.084,left=.032,right=-.018,frame=[1. 0.;0. .8;0. .6],periods=3,x=[.08,.44,.88])
    basis = LT._field_frame(chain)
    radial = (;order=2,weights=[.5,.5],blocks=[chain,(;chain...,diagonal=chain.diagonal.+.009)])
    p = (;r=2,nz=3,nk=2,wk=[.24,.76],spin_degeneracy=2,current_scale=1.,target_dimless=.41)
    rule = (;length=5,pad=1,step=.041,phase=.5,first=0,y=.4,cut=.15,tau=.1)
    w = LT._field_split_weights(rule,.086,.055,s)
    covariance = [.00036*(g+k)*(.72^abs(i-j)) for i=1:3,j=1:3,g=1:3,k=1:3]
    phonon || fill!(view(covariance,:,:,2,:),0.)
    op = (;chain.frame,p.wk,covariance,shifts=[0.,rule.step],alloy=[.001,.002,.001],
        probes=[.3 .45],interfaces=[.002 .001;.001 .003])
    scatter = LT._field_scatter_plan(op,rule,w.lower,.086,.055;tile=3)
    ctx = (;p,w,chain,basis,radial,op,scatter,rule,workers=1,drive_boundary=:shared_paired)
    n = [.026 -.013im; .013im .040] .* reshape(1.:10.,1,1,5,2) ./ 7
    u = [.056+.0im .013; .013 .114] .* reshape(12.:-1.:3.,1,1,5,2) ./ 7
    r = [.016 .013+.006im; .013-.006im .044] .+ zero(n)
    X = (;n,p=u,r,h=r.-.5im.*(n.+u),U=[.012,-.019,.05])
    return ctx,X
end

function direct(ctx,X)
    (;w,p) = ctx
    (;lo,hi) = LT._field_ring_pair(ctx,ctx.radial,X)
    charge = LT._field_density(p,w,lo,hi;integrals=true)
    I = vec(sum(reshape(charge.zero_measure.I,p.nz,:);dims=2))
    fresh = LT._field_energy_inject(ctx.op,w,ctx.rule,.086,.055,lo,1;paired=true)
    data = LT._field_data(ctx,X,lo,hi)
    st = (;used=X,fresh,data)
    rhs,_ = LT._field_drive(ctx,st)
    return (;st,rhs,I)
end

@testset "Обе инжекции и производная следа в поле" begin
    for s in (2,-2)
        ctx,X = fixture(s)
        a = direct(ctx,X)
        b = LT._field_shared_border(ctx,a.st)
        @test b.scale>0 && minimum(b.c)>0
        @test b.rhs==a.rhs
        @test abs(sum(a.rhs))<1e-12 && norm(a.rhs)>1e-4
        x = [.8,-.4,.21,.4,-.6,.35,.2,.3,.85,.77]
        dn = LT._field_shared_direction(ctx,X,x)
        d = LT._field_shared_action(ctx,a.st,dn)
        @test abs(sum(d.fixed))>1e-6
        @test abs(sum(d.A))<1e-12
        @test d.direct≈sum(d.profile)
        for h in (.01,.001,.0001)
            plus = direct(ctx,(;X...,n=X.n+h*dn,p=X.p-h*dn))
            minus = direct(ctx,(;X...,n=X.n-h*dn,p=X.p+h*dn))
            @test d.A≈(minus.rhs-plus.rhs)/(2h) rtol=2e-9
            @test d.profile≈(plus.I-minus.I)/(2h) rtol=2e-9
        end
        @test_throws ArgumentError LT._field_shared_direction(ctx,X,[1.])
        @test_throws ArgumentError LT._field_shared_direction(ctx,X,fill(Inf,10))
        @test_throws ArgumentError LT._field_shared_action((;ctx...,drive_boundary=:window_paired),a.st,dn)
        @test_throws DimensionMismatch LT._field_shared_response(ctx,X,dn[:,:,:,1:1])
    end
end

function dense(model)
    n = length(model.mass)
    a = zeros(n,n)
    for j in 1:n, i in max(1,j-model.band):min(n,j+model.band)
        a[i,j] = LT._field_coefficient(model.A,i,j,model.band)
    end
    return a
end

@testset "Перестановка, ранг и прямое число" begin
    for (s,phonon) in ((2,true),(-2,true),(2,false))
        ctx,X = fixture(s;phonon)
        a = direct(ctx,X)
        model = LT._field_shared_matrix(ctx,a.st;band_budget=2^20)
        @test isperm(model.layout.order)
        @test model.layout.groups==(phonon ? 1 : 2)
        x = [.8,-.4,.21,.4,-.6,.35,.2,.3,.85,.77]
        dn = LT._field_shared_direction(ctx,X,x)
        d = LT._field_shared_action(ctx,a.st,dn)
        batch = LT._field_shared_product(model,x)
        @test batch.A≈d.A rtol=2e-12
        @test batch.direct≈d.direct rtol=2e-12
        @test maximum(abs,batch.sums)<1e-12
        matrix = dense(model)
        sv = svd(matrix)
        @test count(<(1e-11*sv.S[1]),sv.S)==model.layout.groups
        @test abs(dot(model.mass,sv.V[:,end]))>1e-7
        bordered = [matrix model.border_column; transpose(model.mass) 0.]
        @test rank(bordered)==12-model.layout.groups
        if phonon
            B = LT._field_factor(ctx,model)
            rhs = vcat(model.rhs,1-sum(a.I))
            answer = bordered\rhs
            v,stat = LT._field_solve(B,model.rhs,last(rhs))
            @test answer[1:end-1]≈v rtol=1e-10
            @test abs(stat.scale)<1e-10
            @test abs(stat.mass)<1e-10 && stat.error<1e-10
            out = LT._field_shared_solve(ctx,model,last(rhs))
            @test out.step.x[model.layout.order]≈v
            @test out.unit.direct≈1
            @test out.unit.response>0 && out.unit.gain>0
            @test max(out.unit.original,out.step.original)<1e-12
            @test max(abs(out.unit.lambda),abs(out.step.lambda))<1e-10
        else
            @test_throws ArgumentError LT._field_shared_solve(ctx,model,1-sum(a.I))
        end
        @test_throws ArgumentError LT._field_shared_matrix(ctx,a.st;band_budget=1)
    end
    for s in (29,-29)
        q = LT._field_shared_layout(1045,7,s,[0,19])
        @test q.band<=3*37*7-1
        @test q.groups==1
        @test isperm(q.order) && q.order[q.position]==1:7315
        @test q.original+q.lu<220*2^20
    end
end

@testset "Одна глобальная строка и несвязанные заполнения" begin
    weights = [.37,.63]
    target = .017
    M = zeros(21,20)
    rhs = zeros(21)
    D = zeros(20)
    families = map(eachindex(weights)) do i
        ctx,X = fixture(2;phonon=false)
        if i==2
            # Вторая энергетическая позиция имеет ту же ориентацию и
            # другую опору, без переноса между разными позициями.
            X = (;X...,U=X.U.+[.004,-.003,.009])
        end
        a = direct(ctx,X)
        model = LT._field_shared_matrix(ctx,a.st;band_budget=2^20)
        ix = (10i-9):10i
        order = model.layout.position
        M[ix,ix] .= dense(model)[order,order]
        rhs[ix] .= a.rhs
        M[end,ix] .= weights[i].*model.mass[order]
        for j in 1:5,k in 1:2
            gamma = X.n[:,:,j,k]+X.p[:,:,j,k]
            D[ix[k+2(j-1)]] = weights[i]*ctx.p.wk[k]*sum(abs2,gamma)
        end
        f = LT._field_shared_family(ctx,a.st,model)
        @test length(f.pieces)==2
        if i==1
            invalid = copy(model.rhs)
            invalid[1] += .001
            invalid[end] -= .001
            @test abs(sum(invalid))<1e-12
            g = LT._field_shared_family(ctx,a.st,(;model...,rhs=invalid))
            no = LT._field_shared_minimum([g],[1.],target)
            @test !no.ok
            @test all(q->abs(q.lambda)>1e-5,only(no.result).groups)
        end
        f
    end
    answer = LT._field_shared_minimum(families,weights,target)
    rhs[end] = target
    x = vcat((s.x for s in answer.result)...)
    S = Diagonal(inv.(sqrt.(D)))
    expected = S*pinv(M*S;rtol=1e-11)*rhs
    @test rank(M;rtol=1e-11)==17
    @test answer.ok && abs(answer.direct-target)<1e-12
    @test x≈expected rtol=5e-12
    @test norm(M*x-rhs)<1e-12
    @test dot(D,x.^2)≈answer.norm2
    for z in eachcol(nullspace(M;rtol=1e-11))
        @test abs(dot(D,x.*z))<1e-12
        @test dot(D,(x+z).^2)>answer.norm2
    end
    for s in answer.result, q in s.groups
        @test abs(q.lambda)<1e-12
        @test abs(q.gradient-answer.multiplier)<1e-12
        @test abs(q.t-q.direct)<1e-12
    end
    @test_throws ArgumentError LT._field_shared_minimum(families,[.2,.3],target)
    @test_throws ArgumentError LT._field_shared_minimum(families,weights,NaN)
end

@testset "Границы источников и прямая строка" begin
    # Симметричное преобразование меняет собственные оси, сохраняя
    # границы обобщённой задачи. Два знака в малой компоненте.
    C = ComplexF64[1 .6im; .1-.2im .9]
    n = Matrix(Hermitian(C*Diagonal([.12,.64])*C'))
    p = Matrix(Hermitian(C*Diagonal([.88,.36])*C'))
    a,b,pd = LT._field_shared_interval(n,p)
    @test pd
    @test a≈-.12 atol=2e-8
    @test b≈.36 atol=2e-8
    @test min(eigmin(Hermitian(n+a*(n+p))),eigmin(Hermitian(p-b*(n+p))))>0
    @test eigmin(Hermitian(n+1.001a*(n+p)))<0
    @test eigmin(Hermitian(p-1.001b*(n+p)))<0
    @test LT._field_shared_interval(zeros(2,2),zeros(2,2))==(0.,0.,false)
    box = (;lo=[-.1,-.8],hi=[.4,.2],metric=[8.,.25],mass=[1.,.5])
    other = (;lo=[-.75,0.],hi=[.25,0.],metric=[1.,0.],mass=[1.5,0.])
    weights = [.6,.4]
    # Для первого и последнего узла ограничения активны. На двух
    # остальных уравнения стационарности после деления на θ одинаковы.
    result = [(;x=[.7,-.3]),(;x=[-.4,0.])]
    answer = (;result,ok=true,target=.09)
    ans = LT._field_shared_bounded([box,other],weights,answer)
    @test ans.ok && ans.free≈.4/.7
    @test ans.direct≈answer.target atol=1e-14
    @test ans.alpha≈.18/1.5
    @test ans.result[1].x≈[.4,-.06]
    @test ans.result[2].x≈[-.22,0.]
    @test sum(q.active for q in ans.result)==2
    @test ans.distance≈.6*(8*.3^2+.25*.24^2)+.4*.18^2
    neg = LT._field_shared_bounded([box,other],weights,(;answer...,target=-.5))
    @test neg.ok && neg.alpha<0
    @test neg.direct≈-.5
    @test neg.result[2].x[1]==-.75
    bad = LT._field_shared_bounded([box,other],weights,(;answer...,target=2.))
    @test !bad.ok && isnothing(bad.result) && bad.upper≈.45
    @test_throws ArgumentError LT._field_shared_bounded([box,other],weights,(;answer...,ok=false))
    @test_throws ArgumentError LT._field_shared_bounded([box,other],weights,answer;fraction=0.)
    @test_throws ArgumentError LT._field_shared_bounded([box,other],reverse(weights)./2,answer)
    tiny = LT._field_shared_bounded([box,other],weights,answer;fraction=.5)
    @test tiny.ok && tiny.free==1 && iszero(tiny.alpha) && iszero(tiny.distance)
    @test tiny.direct≈.045
    for scale in (1e-130,1.,1e150)
        rescaled = [(;q...,metric=scale.*q.metric) for q in (box,other)]
        res = LT._field_shared_bounded(rescaled,weights,answer)
        @test res.ok && res.result[1].x≈ans.result[1].x
        @test res.alpha≈scale*ans.alpha
    end
end

@testset "Ограниченная проба при двух ориентациях поля" begin
    for s in (-2,2)
        ctx,X = fixture(s)
        a = direct(ctx,X)
        model = LT._field_shared_matrix(ctx,a.st;band_budget=2^20)
        box = LT._field_shared_limits(ctx,X,model)
        @test box.frozen==0
        f = LT._field_shared_family(ctx,a.st,model)
        target = .017
        answer = LT._field_shared_minimum([f],[1.],target)
        @test answer.ok
        for fraction in (1.,.125)
            ans = LT._field_shared_bounded([box],[1.],answer;fraction)
            @test ans.ok
            q = only(ans.result)
            dn = LT._field_shared_direction(ctx,X,q.x)
            Y = (;X...,n=X.n+dn,p=X.p-dn)
            @test minimum(LT._field_positivity((Y.n,Y.p),1))>=-1e-10
            @test Y.n+Y.p≈X.n+X.p
            trial = direct(ctx,Y)
            v = LT._field_shared_action(ctx,a.st,dn)
            @test sum(trial.I-a.I)≈fraction*target atol=5e-14
            @test trial.I-a.I≈v.profile atol=5e-14
            @test abs(sum(trial.rhs))<1e-12
            raw = norm(trial.rhs)
            d = LT._field_shared_response(ctx,X,dn)
            curvature,_ = LT._field_drive(ctx,d)
            predicted = norm(a.rhs-LT._field_shared_product(model,q.x).A+curvature)
            @test raw≈predicted atol=2e-13
            @test raw<norm(a.rhs)
        end
    end
end

end
