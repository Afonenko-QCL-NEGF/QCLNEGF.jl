module LinkedFieldKineticTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_field_prepare.jl")

const chain = (;diagonal=[.19 .23;.12 .13;.48 .49;3.75 4.81;.15 .21],
    links=[-.042,-.13,-.09,-.11],hop=-.077,left=.025,right=-.018,
    frame=[1. 0.;0. .60;0. .80;0. 0.;0. 0.],periods=5,x=[.07,.26,.44,.74,.92])
const rule = (;first=-1,phase=.25,y=.6,pad=3,cut=-.04,tau=.06,step=.051,length=7)
const op = (;frame=chain.frame,wk=[.07,.2],alloy=[.005,.027,.014,.017,.024],
    probes=[1. 0.;.08 .47],interfaces=[.4 .3;.3 .22],shifts=rule.step.*[0,1,3],
    covariance=[(1+(i==j))*a*b/1000 for i in 1:5,j in 1:5,a in 1:4,b in 1:3])
const params = (;r=2,nz=5,nk=2,wk=op.wk,spin_degeneracy=2,current_scale=320.,target_dimless=.3)
const U = [.02,-.019,.05,.01,-.015]
const n = [.026 -.013im; .013im .040] .* reshape(1.:14.,1,1,7,2) ./ 9
const p = complex.([.056 .013; .013 .114]) .* reshape(16.:-1.:3.,1,1,7,2) ./ 9
const r = [.016 .013+.006im; .013-.006im .044] .+ 0n
const x = (;r,n,p,U)

function context(stride,workers)
    w = LT._field_split_weights(rule,.013,.073,stride)
    scatter = LT._field_scatter_plan(op,rule,w.lower,.013,.073)
    return (;p=params,w,op,chain,basis=LT._field_frame(chain),scatter,workers)
end

@testset "Полный перенос и прямое обращение цепи с двумя контактами" begin
    for stride in (-1,1)
        ctx = context(stride,2)
        # F=0 оставляет в Q прямую кинетику. Целевой лист выбран между
        # границами теплового и полного переноса, независимо от тока.
        original = ctx.w
        w = (;original...,F=zero(original.F),Fy=zero(original.Fy),B=original.f)
        solve(a,fit) = LT._field_chain(chain,ctx.basis,w.lower,LT._field_full_sigma(a),
            U,w.step,stride,ctx.workers;sources=LT._field_sources(a,w),fit)
        lo = solve(x,true)
        hi = (;diagonal=zero(lo.diagonal))
        total(v) = sum(params.spin_degeneracy*params.wk[k]*w.step/(2π)*
            sum(v.density[:,w.centre,k]) for k in 1:params.nk)
        I0 = total(lo.kinetics[1])
        target = (I0-total(lo.kinetics[3]))/2
        @test 0 < target < I0/2
        used,charge,transfer = LT._field_prepare((;params...,target_dimless=target),w,x,lo,hi,true)
        @test transfer.thermal_response < transfer.before < transfer.response
        @test abs(charge.number-1) <= 1e-11
        @test used.n+used.p ≈ x.n+x.p rtol=2e-15
        check = solve(used,false)
        for i in 1:2, key in (:density,:green,:flow)
            @test lo.kinetics[i][key] ≈ check.kinetics[i][key] rtol=1e-12 atol=1e-13
        end
    end
end

function direct(ctx,t)
    (;w,basis,scatter,workers) = ctx
    transfer = (n+p).*reshape(t,1,1,7,2)
    used = (;x...,n=n+transfer,p=p-transfer)
    lo = LT._field_chain(ctx.chain,basis,w.lower,LT._field_full_sigma(used),U,w.step,w.stride,
        workers;sources=LT._field_sources(used,w))
    G,H = lo.kinetics
    for A in (G,H), e in setdiff(axes(A.green,3),w.centre)
        A.green[:,:,e,:] .= 0
    end
    fresh = (;n=LT._field_scatter(scatter,op,G.green,nothing,:n,workers),
        p=LT._field_scatter(scatter,op,H.green,nothing,:p,workers))
    data = (;G=lo.green[:,:,w.centre,:],L=G.green[:,:,w.centre,:],P=H.green[:,:,w.centre,:])
    y = zeros(2,7)
    a = 0.
    for k in 1:2, (q,e) in enumerate(w.centre)
        b = params.wk[k]*params.spin_degeneracy*w.step/(2π)
        a += sum(G.density[:,e,k])*b/params.target_dimless
        y[k,q] = b*params.current_scale*real(
            dot(fresh.n[:,:,q,k]-used.n[:,:,q,k],data.P[:,:,q,k])-
            dot(fresh.p[:,:,q,k]-used.p[:,:,q,k],data.L[:,:,q,k]))
    end
    return (;used,fresh,data),vec(y),a
end

function unpack(m)
    n = length(m.den)
    return [abs(i-j)>m.band ? 0. : m.A[2m.band+1+i-j,j] for i in 1:n,j in 1:n]
end
@testset "Производная после интегрирования по радиусу" begin
    # Две независимые цепи с разной дисперсией и общим источником.
    # Сравниваем с разностью полных столкновений после интегрирования.
    ctx = context(1,2)
    d = [.015,.027,.014,.017,.024]
    blocks = [(;chain...,diagonal=chain.diagonal .+ α .* d) for α in (-1.,.5)]
    weights = [1/3,2/3]
    radial = (;order=2,blocks,weights)
    function integrated(t)
        samples = [direct((;ctx...,chain=c),t) for c in blocks]
        avg(f) = sum(weights[i]*f(samples[i]) for i in eachindex(samples))
        fresh = (;n=avg(a->a[1].fresh.n),p=avg(a->a[1].fresh.p))
        data = (;L=avg(a->a[1].data.L),P=avg(a->a[1].data.P))
        state = (;used=samples[1][1].used,fresh,data)
        return state,first(LT._field_drive(ctx,state)),avg(last)
    end
    state,_,_ = integrated(zeros(7,2))
    m = LT._field_ring_model(ctx,state,radial)
    centre = LT._field_kinetic_matrix(ctx,state,LT._field_transfer(ctx,x))
    packed = LT._field_ring_band(ctx,state,radial,nothing)
    @test packed.mass==m.mass && packed.den==m.den && packed.band==m.band
    @test length(packed.A.values)==sum(abs(i-j)<=m.band for i in 1:14,j in 1:14)
    @test all(LT._field_coefficient(packed.A,i,j,m.band)==m.A[2m.band+1+i-j,j]
        for j in 1:14 for i in max(1,j-m.band):min(14,j+m.band))
    plain = LT._field_factor(ctx,m)
    pre = LT._field_preconditioner(ctx,state;joint=true,radial)
    @test plain.B==pre.kinetic.B
    sizes = LT.linked_field_radial_workspace(7,2,3,1,5,2)
    @test sizes.original_band==sizeof(packed.A.values)+sizeof(packed.A.offsets)
    @test sizes.lu_band==sizeof(pre.kinetic.B)
    @test sizes.row_work==2*8*(2m.band+1)
    @test sizes.tile_rows==13
    @test LT.linked_field_radial_workspace(960,26,64,-35,21,8).tile_rows==384
    @test_throws ArgumentError LT.linked_field_radial_workspace(7,2,3,7,5,2)
    rhs = first(LT._field_drive(ctx,state))
    @test LT._field_solve(pre.kinetic,rhs)==LT._field_solve(plain,rhs)
    # Повторное построение обязано переписывать и углы, и прежние числа.
    fill!(pre.kinetic.A.values,NaN)
    fill!(pre.kinetic.B,NaN)
    new = LT._field_preconditioner(ctx,state;joint=true,radial,previous=pre)
    @test new.kinetic.A===pre.kinetic.A && new.kinetic.B===pre.kinetic.B
    @test LT._field_solve(new.kinetic,rhs)==LT._field_solve(plain,rhs)
    @test_throws DimensionMismatch LT._field_factor(ctx,m;storage=m.A)
    @test_throws ArgumentError LT._FieldBand(2,2)
    for u in ([.016sin(i+j^2) for i in 1:7,j in 1:2],fill(.003,7,2))
        _,plus,b = integrated(u)
        _,minus,c = integrated(-u)
        v = vec(permutedims(u))
        @test isapprox(unpack(m)*v,(minus-plus)/2;rtol=3e-11)
        @test isapprox(dot(m.mass,v),(b-c)/2;rtol=3e-11)
        @test !isapprox(unpack(centre)*v,(minus-plus)/2;rtol=1e-5)
    end
end

@testset "Производная кинетической невязки и числа с двумя контактами" begin
    for stride in (-2,0,1), workers in (1,3)
        ctx = context(stride,workers)
        state,rhs,_ = direct(ctx,zeros(7,2))
        t = LT._field_transfer(ctx,x)
        if workers>1
            @test t==LT._field_transfer((;ctx...,workers=1),x)
        end
        m = LT._field_kinetic_matrix(ctx,state,t)
        if workers>1
            single = (;ctx...,workers=1)
            @test LT._field_direction_columns(ctx,t)==LT._field_direction_columns(single,t)
            @test m==LT._field_kinetic_matrix(single,state,t)
            @test LT._field_drive(ctx,state)==LT._field_drive(single,state)
        end
        A = unpack(m)
        for u in ([.016sin(i+j^2) for i in 1:7,j in 1:2],fill(.003,7,2))
            _,plus,b = direct(ctx,u)
            _,minus,c = direct(ctx,-u)
            v = vec(permutedims(u))
            @test isapprox(A*v,(minus-plus)/2;rtol=3e-11)
            @test isapprox(dot(m.mass,v),(b-c)/2;rtol=3e-11)
        end
        b,den = LT._field_drive(ctx,state)
        @test b≈rhs && den≈m.den
        mat = LT._field_factor(ctx,m)
        for t in (0.,.001)
            y,a = LT._field_solve(mat,rhs,t)
            h = Float64.(BigFloat.([A mat.c; transpose(m.mass) 0.])\BigFloat.([rhs;t]))
            @test isapprox(y,h[1:end-1];rtol=1e-10)
            # Множитель может быть нулём при сохраняющем источнике.
            @test abs(a.scale-h[end])<=64eps(Float64)*max(1.,norm(h,Inf))
            @test norm(A*y+mat.c*a.scale-rhs)<=1e-10*norm(rhs)
            @test a.error<1e-10 && abs(a.mass)<1e-10
        end
        Y = deepcopy(state.fresh)
        info = LT._field_kinetic_update!(Y,ctx,state,mat)
        @test isapprox(Y.n+Y.p,state.fresh.n+state.fresh.p;rtol=1e-13)
        @test info.peak*info.step<=.15+1e-14
        # Когда локальный блок уже внесёт перенос заполнения, при
        # коррекции вычитается настоящий перенос, а не первый прогноз.
        joint = deepcopy(state.fresh)
        joint.n .+= .03 .* (n+p)
        joint.p .-= .03 .* (n+p)
        before = deepcopy(joint)
        drive,_ = LT._field_drive(ctx,(;state...,fresh=joint))
        y,_ = LT._field_solve(mat,rhs)
        du = clamp.(y.-drive./den,-.15,.15)
        q = LT._field_kinetic_update!(joint,ctx,state,mat;joint=true)
        @test q.error<1e-10
        @test isapprox(joint.n+joint.p,before.n+before.p;rtol=1e-13)
        d = reshape(permutedims(reshape(du,2,7)),1,1,7,2)
        @test isapprox(joint.n,before.n+d.*(n+p);rtol=1e-11)
        bad = (;mat...,border=zeros(2,2))
        Y = deepcopy(state.fresh)
        @test LT._field_kinetic_update!(Y,ctx,state,bad).skipped===:singular
        @test Y==state.fresh
        @test_throws ArgumentError LT._field_factor(ctx,(;m...,mass=zero(m.mass)))
        @test_throws DimensionMismatch LT._field_solve(mat,[.1])
        @test all(>(0),m.den)
        @test all(>(0),m.mass)
    end
end
# Независимая матричная подстановка с теми же двумя сдвигами LO
# и без промежуточного фонона. Вектор возбуждает обе части GΓG.
function direct_projection(ctx,state,z)
    (;data,used) = state
    active = deepcopy(ctx.op)
    active.covariance[:,:,2,:] .= 0
    plan = LT._field_scatter_plan(active,rule,ctx.w.lower,.013,.073)
    V = zeros(ComplexF64,2,2,length(ctx.w.lower),2)
    D = similar(V)
    fill!(D,0.)
    A = data.L+data.P
    den = zeros(2,7)
    for k in 1:2, (q,e) in enumerate(ctx.w.centre)
        G = data.G[:,:,q,k]
        gamma = used.n[:,:,q,k]+used.p[:,:,q,k]
        den[k,q] = real(dot(gamma,A[:,:,q,k]))
        f = real(dot(gamma,data.L[:,:,q,k]))/den[k,q]
        V[:,:,e,k] .= z[k,q]*(G*gamma*G)
        D[:,:,e,k] .= (f-.5)*V[:,:,e,k]
    end
    Z = LT._field_scatter(plan,active,V,D,:upper,ctx.workers)
    return [dot(A[:,:,q,k],Z[:,:,q,k])/den[k,q] for k in 1:2,q in 1:7]
end

@testset "Прогноз комплексной части при фиксированном заполнении" begin
    ctx = context(1,2)
    s,_,_ = direct(ctx,zeros(7,2))
    t = LT._field_spectral_factor(ctx,s)
    z = [cis(.71q+2.17k) for k in 1:2,q in 1:7]
    b = direct_projection(ctx,s,z)
    for e in eachindex(t.blocks)
        q = e:t.h:7
        @test isapprox(t.blocks[e]*vec(z[:,q]-b[:,q]),vec(z[:,q]);rtol=1e-12)
    end
    Y = deepcopy(s.used)
    @test LT._field_spectral_update!(Y,ctx,s,t)==0.
    @test Y==s.used
    u = reshape(permutedims(z-b),1,1,7,2)
    R = real.(u).*(n+p)
    W = -2imag.(u).*(n+p)
    Y = (;x...,r=r+R,n=n+.4W,p=p+.6W)
    LT._field_spectral_update!(Y,ctx,s,t)
    expected = reshape(permutedims(z),1,1,7,2).*(n+p)
    @test isapprox(LT._field_full_sigma(Y)-LT._field_full_sigma(x),expected;rtol=1e-12)
end
@testset "Общая комбинация, независимые шкалы и положительность" begin
    X = (;r,n,p,h=r-.5im*(n+p),U)
    hist = LT._field_history(X)
    trial = (;X...,h=X.h.*1.01,n=1.05n,p=.98p,U=U.+.0002)
    d,v = LT._field_mix_input(X,trial,hist.scale,.75)
    @test norm(d)^2≈sum((norm(y-a)/s)^2 for (a,y,s) in zip(X,trial,hist.scale))
    Y,stats = LT._field_trial!(hist,X,trial,2)
    @test all(isapprox(q,a+.75*(y-a);rtol=3e-14) for (a,y,q) in zip(X,trial,Y))
    @test stats.clipped==0 && stats.coeff==[1.]
    for _ in 1:3
        prior = length(hist.trial)==2 ? (hist.residual[1],hist.trial[1]) : nothing
        Z,updated = LT._field_trial!(hist,Y,trial,1;depth=2)
        if !isnothing(prior)
            @test hist.residual[end]===prior[1] && hist.trial[end]===prior[2]
            @test (prior[1],prior[2])==LT._field_mix_input(Y,trial,hist.scale,.75)
        end
        @test length(hist.trial)==2 && sum(updated.coeff)≈1.
        @test all(isapprox(q,y;rtol=1e-8) for (q,y) in zip(Z,trial))
        Y = Z
    end
    bad = (;X...,n=-n,p=copy(p))
    @test LT._field_clip!(bad,2).clipped==14
    @test norm(bad.n)==0 && bad.p==p
    @test n[1,1,1,1]!=0
end
@testset "Слабая передача между торцами и почти ортогональная инжекция" begin
    # Положительная матрица ранга один. Точный результат равен s*δ².
    s,δ,z = 2.0^-900,2.0^-31,1+.5im
    A = s .* [1 z;conj(z) abs2(z)]
    v = [-z+δ,1.]
    @test LT._field_injection(v,A)==s*δ^2
    @test LT._field_injection(v,zero(A))==0.
    # Точная свёртка не должна скрывать отрицательную интенсивность.
    A[2,2] -= s*eps()
    @test LT._field_injection(v,A)==s*(δ^2-eps())
    # Проверяем сжатую раму, комплексную Σ и разные направления.
    H = SymTridiagonal(chain.diagonal[:,1],chain.links)
    σ = LT._field_full_sigma(x)[:,:,3,1]
    Q = chain.frame
    rows = zeros(ComplexF64,2,4)
    for t in (-14.0+0im,1.0+.2im)
        LT._field_physical_contacts!(rows,H,Q,t,σ)
        B = Complex{BigFloat}.(Q)
        ref = inv(t*I-Complex{BigFloat}.(Matrix(H))-B*σ*transpose(B))
        expected = ref[[1,end],:] * hcat(Q,Matrix(I,5,5)[:,[1,5]])
        @test all(isapprox.(rows,expected;rtol=1e-11))
    end
end
end
