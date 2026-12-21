module LinkedFieldQuadratureTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function fixture()
    κ = [0.,.1,.2]
    wk = diff([0.,.05,.15,.2].^2)./(4π)
    diag = [-.1,.01,.04] .+ [1.,2.,.9].*transpose(κ.^2)
    chain = (;frame=Matrix{Float64}(I,3,3),diagonal=diag,links=[-.04,-.05],
        x=[1/6,1/2,5/6],hop=-.02,left=.02,right=.02,periods=3)
    r = (;first=-5,length=12,pad=3,phase=.5,y=2.,step=.04,cut=-.09,tau=.07)
    μ,kT = .015,.045
    w = LT._field_split_weights(r,μ,kT,1)
    ctx = (;chain,basis=LT._field_frame(chain),w,workers=1)
    S = zeros(ComplexF64,3,3,r.length,3)
    for k in axes(S,4),j in axes(S,3),i in axes(S,1)
        S[i,i,j,k] = .005(i-2)-im*.002*(3+.2k+.1j)
    end
    X = LT._field_initial(S,S,zeros(3),w)
    return (;κ,wk,chain,r,μ,kT,ctx,X)
end

@testset "Зависимость переноса и свежих источников от энергии соседей" begin
    (;κ,wk,chain,r,μ,kT,ctx,X) = fixture()
    p = (;wk,r=3,nk=3,nz=3,spin_degeneracy=2.,target_dimless=.02,
        current_scale=1.e3,energy_scale_eV=.1)
    for stride in (-1,1)
        w = LT._field_split_weights(r,μ,kT,stride)
        c = (;ctx...,w,p)
        Y = (;X...,n=1.2X.n,p=.7X.p)
        # Отдельные прямые решения при том же Gᴿ. Первые два
        # источника задают ширину также в проверке свежих кинетик.
        quadrature = LT._field_annular_rule(chain,κ,wk,128)
        function integrated(source,fit)
            a = nothing
            for (block,weight) in zip(quadrature.blocks,quadrature.weights)
                b = LT._field_chain(block,c.basis,w.lower,LT._field_full_sigma(X),
                    X.U,w.step,stride,1;sources=LT._field_sources(source,w),fit)
                isnothing(a) && (a=b)
                LT._field_add_ring!(a,b,weight)
            end
            return a
        end
        expected = integrated(X,true)
        fresh = integrated(Y,false)
        got = LT._annular_lower(c,X,κ;extra=:transfer)
        test = LT._annular_lower(c,X,κ;extra=Y)
        @test size(got.report)==(length(w.lower),p.nk)
        @test all(x->x.method===:full,got.report)
        @test iszero(got.line.anti)
        # Несимметричный ретардированный блок даёт ненулевой вклад.
        # Торцы за пределами центрального окна сохраняют точный нуль.
        skew = deepcopy(X)
        skew.r[2,1,2,1] = .003im
        skew.r[1,2,2,1] = -.003im
        changed = LT._annular_lower(c,skew,κ)
        reference = LT._field_ring_pair(c,quadrature,skew).lo
        @test norm(reference.anti)>1.e-6
        @test changed.line.anti≈reference.anti rtol=2.e-10
        @test iszero(changed.line.anti[:,setdiff(axes(reference.anti,2),w.centre),:])
        # Соседние исполнители одновременно переходят к разным k.
        # Сопоставляем и матрицы, и строки до проекции в раму.
        for workers in (2,4)
            parallel = LT._annular_lower((;c...,workers),X,κ;extra=Y)
            @test parallel.report==test.report
            @test parallel.line==test.line
        end
        for key in (:green,:diagonal,:anti)
            @test got.line[key]≈expected[key] rtol=2.e-10
            @test test.line[key]≈expected[key] rtol=2.e-10
        end
        for key in (:green,:density,:flow), i in 1:4
            @test got.line.kinetics[i][key]≈expected.kinetics[i][key] rtol=2.e-9 atol=5.e-13
            ref = i<=2 ? expected.kinetics[i] : fresh.kinetics[i-2]
            @test test.line.kinetics[i][key]≈ref[key] rtol=2.e-9 atol=5.e-13
        end
        simple = LT._annular_lower(c,X,κ)
        @test length(simple.line.kinetics)==2
        @test simple.line.green≈expected.green rtol=2.e-10
        upper = LT._annular_upper(c,X,κ;orders=(16,32,64))
        top = LT._field_ring_pair(c,quadrature,X).hi
        @test upper.line.green≈top.green rtol=2.e-10
        @test upper.line.diagonal≈top.diagonal rtol=2.e-10
        @test upper.line.anti≈top.anti rtol=2.e-10
        @test last(upper.report).passed
        @test_throws ArgumentError LT._annular_upper(c,X,κ;orders=(1,2))
        @test_throws ArgumentError LT._annular_upper(c,X,κ;orders=(32,32))
        broken = deepcopy(X)
        broken.h[1,1,1,1] = im
        @test_throws ArgumentError LT._annular_upper(c,broken,κ)
        # Проверяемая инжекция сама не должна изменять Gᴿ.
        data = LT._field_data(c,X,simple.line,upper.line)
        check = LT._annular_checks(c,X,Y,data,κ)
        @test check.r_K_n≈.2 atol=1.e-11
        @test check.r_K_p≈.3 atol=1.e-11
        # Сдвиг центрального f на все периоды испортил бы перенос.
        bad = got.line.kinetics[1].density.*reshape(w.fb,1,:,1)
        @test norm(bad-got.line.kinetics[3].density)>1.e-6
        @test_throws ArgumentError LT._annular_lower(c,X,κ;extra=:unknown)
    end
end

@testset "Площадь кольца на общей кинетике и матричном резольвенте" begin
    (;κ,wk,chain,ctx,X) = fixture()
    rule(n) = LT._field_annular_rule(chain,κ,wk,n)
    @test rule(0).blocks[1]===chain
    @test rule(0).nodes[1]==κ.^2
    for degree in (1,2,4,8)
        quadrature = rule(degree)
        t = quadrature.faces.^2
        scale = diff(t)
        @test scale≈4π.*wk
        @test sum(quadrature.weights)≈1 && all(>(0),quadrature.weights)
        for power in 0:2degree-1
            shape(z) = ((z.-t[1:end-1])./scale).^power
            mean = sum(w*shape(z) for (w,z) in zip(quadrature.weights,quadrature.nodes))
            @test all(x->abs(x-1/(1+power))<5.e-13,mean)
        end
    end
    bad = deepcopy(chain)
    bad.diagonal[2,2] += 1.e-5
    @test_throws ArgumentError LT._field_annular_rule(bad,κ,wk,2)
    @test_throws ArgumentError rule(-1)
    @test_throws ArgumentError LT._field_annular_rule(chain,κ,-wk,2)
    @test_throws ArgumentError LT._field_annular_rule(chain,κ[2:end],wk[2:end],2)
    @test_throws ArgumentError LT._field_annular_rule(chain,κ,2wk,2)
    # Отдельные вызовы цепи служат прямым контролем всех усреднённых
    # массивов. Вариант, повторно использующий второй узел, обязан отличаться.
    q = rule(3)
    w = ctx.w
    source = LT._field_sources(X,w)
    S = LT._field_full_sigma(X)
    lower = [LT._field_chain(c,ctx.basis,w.lower,S,X.U,w.step,w.stride,1;
        sources=source) for c in q.blocks]
    upper = [LT._field_chain(c,ctx.basis,w.upper,X.h,X.U,w.step,w.stride,1) for c in q.blocks]
    seen = Int[]
    sample(index,lo,hi) = (push!(seen,index); @test lower[index].diagonal==lo.diagonal;
        @test upper[index].green==hi.green)
    result = LT._field_ring_pair(ctx,q,X;observe=sample)
    @test seen==[1,2,3]
    for (actual,expected) in ((result.lo,lower),(result.hi,upper))
        for key in (:green,:diagonal,:anti)
            wanted = sum(a*getproperty(p,key) for (a,p) in zip(q.weights,expected))
            @test getproperty(actual,key)≈wanted rtol=2.e-14
        end
    end
    for i in 1:2,key in (:green,:density,:flow)
        wanted = sum(a*getproperty(p.kinetics[i],key) for (a,p) in zip(q.weights,lower))
        @test getproperty(result.lo.kinetics[i],key)≈wanted rtol=2.e-14
    end
    @test norm(result.lo.green-lower[2].green)>1.e-7
    @test norm(result.lo.kinetics[1].density-lower[2].kinetics[1].density)>1.e-7
end

@testset "Фазы с сохранением напряжения и отношения кинетик" begin
    (;κ,wk,chain,r,μ,kT,ctx,X) = fixture()
    w = ctx.w
    s = LT._field_pair_half(r)
    h = LT._field_split_weights(s,μ,kT,2)
    new = LT._field_pair_sources(X,w,h)
    @test w.voltage==h.voltage && w.lower==h.lower[2:2:end] && w.upper==h.upper[2:2:end]
    @test new.U==X.U && new.U!==X.U
    for key in (:n,:p,:r,:h)
        @test getproperty(new,key)[:,:,2:2:end,:]==getproperty(X,key)
    end
    @test LT._field_kms((;w=h),new.n,new.p)<1e-14
    mid = LT._cell_shift_sources(X,w,μ,kT,.5,:weighted)
    @test mid.n≈new.n[:,:,3:2:end,:] rtol=5.e-14
    @test mid.p≈new.p[:,:,3:2:end,:] rtol=5.e-14
    @test mid.r≈new.r[:,:,3:2:end,:] rtol=5.e-14
    control = LT._cell_shift_sources(X,w,μ,kT,.5,:rates)
    @test norm(control.n-mid.n)>1.e-7
    @test_throws ArgumentError LT._cell_shift_sources(X,w,μ,kT,0.,:weighted)
    @test_throws ArgumentError LT._cell_shift_sources(X,w,μ,kT,.5,:unknown)
    shifted = LT._cell_shifted_kinetics(chain,ctx.basis,X,w,μ,kT,.5,:weighted,1)
    @test shifted.absolute<=1.e-10*norm(shifted.A,1)
    @test minimum(shifted.L)>0 && minimum(shifted.P)>0
    @test_throws ArgumentError LT._field_pair_half(s)
    @test_throws ArgumentError LT._field_pair_sources(X,w,(;h...,stride=1))
    @test_throws DimensionMismatch LT._field_pair_weave(X.n,new.n)
    @test LT._field_pair_weave(X.n,X.p)[:,:,1:2:end,:]==X.n
    @test LT._field_pair_weave(X.n,X.p)[:,:,2:2:end,:]==X.p
end

@testset "Одни спектральные массы и разные узлы кинетики" begin
    n = 384
    y = 5.75
    x = collect(1.:n)
    pole,μ,kT = 195.175,193.,7.5
    G = @. 1/(x+im*y-pole)
    plan = LT._cell_plan(y,2.5,8,0.)
    function thermal(q)
        grid = 1.:1/q:n
        return (;q,L=LT._contour_fermi.((grid.-μ)./kT),P=LT._contour_fermi.((μ.-grid)./kT))
    end
    result = LT._cell_refinement(plan,G,thermal.([1,2,4]))
    want = LT._contour_fermi((pole-μ)/kT)
    @test result.loss<1e-10 && result.negative<1e-10
    for i in (1,3)
        @test all(z->abs(z-want)<1e-10,sum(result.bin[i,:,:];dims=1))
    end
    @test_throws DimensionMismatch LT._cell_refinement(plan,G,[(;thermal(1)...,q=2)])
    @test_throws ArgumentError LT._cell_refinement(plan,G,[(;thermal(1)...,L=zeros(n))])
end

end
