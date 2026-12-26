module LinkedFieldScalingTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

include("../support/field_shared.jl")

# Медленный контроль только для десяти ячеек. Преобразуем множители
# до свёртки, сохраняя вклад, который в Float64 округлился бы в нуль.
function big_drive(ctx,s,data)
    w,p = ctx.w,ctx.p
    result = zeros(BigFloat,p.nk,length(w.centre))
    for j in eachindex(w.centre),k in 1:p.nk
        cell(X) = Complex{BigFloat}.(X[:,:,j,k])
        prefactor = BigFloat(p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π))
        result[k,j] = prefactor*real(
            dot(cell(s.fresh.n)-cell(s.used.n),cell(data.P))-
            dot(cell(s.fresh.p)-cell(s.used.p),cell(data.L)))
    end
    return vec(result)
end

@testset "След слабых источников без обнуления произведений" begin
    @test LT._field_shared_power(0.)==1.
    @test isfinite(LT._field_shared_power(nextfloat(0.)))
    @test_throws ArgumentError LT._field_shared_power(Inf)
    @test_throws ArgumentError LT._field_shared_power(NaN)
    @test_throws ArgumentError LT._field_shared_power(-1.)
    for sign in (-2,2)
        ctx,X = fixture(sign)
        base = direct(ctx,X)
        ref = LT._field_shared_matrix(ctx,base.st;band_budget=2^20)
        normal = LT._field_shared_matrix(ctx,base.st;band_budget=2^20,equilibrate=true)
        @test all(isone,normal.units.left) && all(isone,normal.units.right)
        @test ref.A.values==normal.A.values && ref.rhs==normal.rhs && ref.mass==normal.mass
        t = ldexp(1.,-600)
        n,p = t.*X.n,t.*X.p
        Y = (;X...,n,p,h=X.r.-.5im.*(n+p))
        b = direct(ctx,Y)
        @test all(iszero,b.rhs)
        @test_throws ArgumentError LT._field_shared_matrix(ctx,b.st;band_budget=2^20)
        scaled = LT._field_shared_matrix(ctx,b.st;band_budget=2^20,equilibrate=true)
        (;left,right) = scaled.units
        @test all(>(1.),left) && all(>(1.),right)
        @test all(>(0.),scaled.mass) && all(>(0.),scaled.den)
        @test all(>(0.),LT._field_shared_metric(ctx,Y,scaled.units))
        @test all(iszero,LT._field_shared_metric(ctx,Y))
        @test all(isfinite,scaled.A.values)
        order = scaled.layout.position
        ux = big_drive(ctx,b.st,b.st.data)
        @test norm(ux)>0
        @test norm(BigFloat.(scaled.rhs[order])./left-ux)<big"1e-12"*norm(ux)
        x = [.8,-.4,.21,.4,-.6,.35,.2,.3,.85,.77]
        dn = LT._field_shared_direction(ctx,Y,x)
        resp = LT._field_shared_response(ctx,Y,dn)
        expected = -big_drive(ctx,resp,b.st.data)-big_drive(ctx,b.st,resp.data)
        exact = BigFloat.(dense(scaled)[order,order])*(BigFloat.(x)./right)./left
        @test norm(expected)>0
        @test norm(expected-exact)<big"5e-12"*norm(expected)
        @test abs(sum(exact))<big"1e-12"*norm(exact)
        y = LT._field_shared_product(scaled,x)
        @test y.direct≈resp.direct rtol=2e-12
        box = LT._field_shared_limits(ctx,Y,scaled)
        raw = LT._field_shared_limits(ctx,X,ref)
        @test box.lo.*right≈raw.lo rtol=1e-12
        @test box.hi.*right≈raw.hi rtol=1e-12
    end
end

@testset "Смена масштаба сохраняет окаймление, границы и меру" begin
    ctx,X = fixture(2;phonon=false)
    a = direct(ctx,X)
    b = LT._field_shared_matrix(ctx,a.st;band_budget=2^20)
    order = b.layout.order
    units = (;left=exp2.([8.,16.,6.,2.,9.,2.,5.,12.,16.,8.]),
        right=exp2.([5.,7.,6.,15.,12.,18.,11.,7.,3.,5.]))
    l,r = units.left[order],units.right[order]
    A = deepcopy(b.A)
    for j in eachindex(r),i in max(1,j-b.band):min(length(l),j+b.band)
        A.values[A.offsets[j]+i] *= l[i]*r[j]
    end
    changed = (;b...,A,units,den=l.*b.den.*r,rhs=l.*b.rhs,
        mass=b.mass.*r,border_column=l.*b.border_column)
    target = .017
    results = map((b,changed)) do model
        family = LT._field_shared_family(ctx,a.st,model)
        answer = LT._field_shared_minimum([family],[1.],target)
        @test answer.ok
        @test maximum(g->g.original,only(answer.result).groups)<1e-12
        box = LT._field_shared_limits(ctx,X,model)
        bound = LT._field_shared_bounded([box],[1.],answer)
        @test bound.ok
        y = only(bound.result)
        action = LT._field_shared_product(model,y.x)
        @test action.direct≈bound.target atol=1e-14
        @test maximum(abs,action.sums)<1e-12
        (;x=only(answer.result).x,answer.norm2,bound.distance,trial=y.x,action)
    end
    u,v = results
    @test u.x≈v.x rtol=2e-12
    @test u.norm2≈v.norm2 rtol=2e-12
    @test u.trial≈v.trial rtol=2e-12
    @test u.distance≈v.distance rtol=2e-12
    @test u.action.A≈v.action.A rtol=2e-12
    # Строго пустой блок сохраняет отказ. У масштаба нет нижней
    # отсечки, и в уравнения не добавляется ненулевой источник.
    n,p = zero(X.n),zero(X.p)
    bad = (;used=(;X...,n,p),fresh=(;n,p),data=(;L=n,P=p))
    @test_throws ArgumentError LT._field_shared_matrix(ctx,bad;band_budget=2^20,equilibrate=true)
end

end
