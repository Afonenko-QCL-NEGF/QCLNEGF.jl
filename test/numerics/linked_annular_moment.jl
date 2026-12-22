module LinkedAnnularMomentTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/linked_annular_contacts.jl")

# Явная формула Родрига независимо от рекурсии Solver.
Pleg(l,x) = sum(binomial(l,k)^2*(x-1)^(l-k)*(x+1)^k for k in 0:l)/2^l

@testset "Полюс на линии, за краем и совпавшая внешняя пара" begin
    poles = ComplexF64[.33+.043im, .61+.35im, .98+.06im,
        -.8+.3im, 1.01+1.e-14im, 3+.1im, 3+.1im, 4.e4]
    rule = LT.gauss_rule(320)
    H = inv.(poles .- transpose((1 .+ rule.nodes)./2))
    count = Ref(0)
    LT._annular_legendre_factors(poles,0.,1.,16) do l,g,K
        w = (rule.weights./2) .* Pleg.(l,rule.nodes)
        @test norm(g-H*w,Inf)<1.e-10
        @test norm(K-(H .* transpose(w))*H',Inf)<1.e-9
        @test norm(K-K',Inf)<1.e-10
        count[] += 1
    end
    @test count[]==17
    γ = 1.e-14
    weight = 2atan(.5/γ)/γ
    LT._annular_legendre_factors([complex(1.5,γ)],1.,2.,16) do l,g,K
        @test abs(K[1]/weight-Pleg(l,0.))<1.e-11
        @test abs(imag(g[1])+γ*real(K[1]))<1.e-11
        if l==2
            @test abs(real(K[1])/weight-(6*(inv(weight)-γ^2)-.5))<1.e-14
        end
    end
    @test_throws ArgumentError LT._annular_legendre_factors(identity,poles,0.,1.,17)
end

# Полные матрицы для пяти периодов. Положение границ кольца и
# коэффициенты гамильтониана задаём независимо от рабочего разбиения.
function reference(ctx,X,k,j,energy,order)
    Q = ctx.chain.frame
    N = zeros(ComplexF64,10,10)
    P,R = zero(N),zero(N)
    H = diagm(1=>repeat([-.047,-.065],5)[1:9])
    H += H'
    H[1,1] -= .1
    H[end,end] -= .06
    for l in -2:2
        z = (5+2l):(6+2l)
        i = j+l*ctx.w.stride
        H[z,z] .+= Diagonal([.1,.2]+X.U+ctx.w.voltage.*([.25,-.25].-l))
        R[z,z] .= Q*X.r[:,:,i,k]*Q'
        N[z,z] .= Q*X.n[:,:,i,k]*Q'
        P[z,z] .= Q*X.p[:,:,i,k]*Q'
    end
    D = Diagonal(repeat([.75,.9],5))
    rule = LT.gauss_rule(order)
    mean,moment,affine = ntuple(_->(;G=zero(N),L=zero(N),P=zero(N)),3)
    high = [map(zero,mean) for _ in 0:16]
    for (s,w) in zip(rule.nodes,rule.weights)
        t = k==1 ? .125*(1+s) : .625+.375s
        G = inv(energy*I-H-t*D-R+.5im*(N+P))
        L,B = G*N*G',G*P*G'
        for (a,value) in pairs((;G,L,P=B))
            mean[a] .+= (w/2).*value
            moment[a] .+= (w*s/2).*value
            affine[a] .+= (w*(2-.75s)/2).*value
            for l in 0:16
                high[l+1][a] .+= (w*Pleg(l,s)/2).*value
            end
        end
    end
    centre(x) = map(A->A[5:6,5:6],x)
    return (;mean=centre(mean),moment=centre(moment),affine=centre(affine),
        high=map(centre,high))
end

@testset "Первый момент κ² в неоднородной цепи" begin
    for stride in (-1,1), k in (1,2)
        ctx,X,κ = contact_case(;periods=5,stride)
        frame = [.8 -.6;.6 .8]
        ctx = (;ctx...,chain=(;ctx.chain...,frame))
        for i in axes(X.n,3)
            X.n[:,:,i,:] .*= .25+.04i
            X.p[:,:,i,:] .*= 1.6-.03i
        end
        saved = deepcopy(X)
        e = .2+.003stride
        a = LT.linked_annular_moment(ctx,X,k,21;κ,at_energy=e)
        @test a.accepted && a.physical_validation===:pending
        @test length(a.report)==3 && all(v->v.accepted,a.report)
        @test a.error.mean.ratio<=1 && a.error.moment.ratio<=1
        @test a.energy==e && X==saved
        @test (a.lo,a.hi) == (k==1 ? (0.,.25) : (.25,1.))
        ref = reference(ctx,X,k,21,e,160)
        alt = reference(ctx,X,k,21,e,192)
        b = LT.linked_annular_moment(ctx,X,k,21;κ,at_energy=e,degree=16)
        @test b.accepted && b.degree==16 && length(b.moments)==17
        @test all(q->q.ratio<=1,b.error.split)
        @test b.mean==b.moments[1] && b.moment==b.moments[2]
        for l in 1:17, name in (:G,:L,:P)
            @test norm(ref.high[l][name]-alt.high[l][name])<1.e-10
            @test norm(ref.high[l][name]-b.moments[l][name])<1.e-10
        end
        for name in (:G,:L,:P)
            μ,u = a.mean[name],a.moment[name]
            @test norm(ref.moment[name]-alt.moment[name])<1.e-10
            @test norm(μ-ref.mean[name])<1.e-10
            @test norm(u-ref.moment[name])<1.e-10
            @test norm((2μ-.75u)-ref.affine[name])<1.e-10
            @test norm(2μ-ref.affine[name])>1.e-4
            @test norm((2μ+.75u)-ref.affine[name])>1.e-4
        end
        for s in (-1,1)
            G,L,P = map((z,u)->(z+s*u)/2,a.mean,a.moment)
            @test norm(im*(G-G')-L-P)<1.e-10
            @test min(eigmin(Hermitian(L)),eigmin(Hermitian(P)))>=-1.e-10
        end
        cell = LT._annular_cell(ctx,X,k,21,κ,:k2;at_energy=e)
        data = LT._annular_full(cell).matrices
        for altered in ((;cell...,hop=0.),(;cell...,d=ones(2)))
            wrong = LT._annular_moment(altered,data)
            @test norm(wrong.moment.L-a.moment.L)>1.e-4
        end
        @test_throws ArgumentError LT._annular_moment((;cell...,axis=:energy),data)
        @test_throws ArgumentError LT._annular_moment((;cell...,hi=cell.lo),data)
        @test_throws ArgumentError LT.linked_annular_moment(ctx,X,k,21;κ,at_energy=.3)
        for degree in (0,-1,17,1.,true)
            @test_throws ArgumentError LT.linked_annular_moment(ctx,X,k,21;κ,degree)
        end
        fail = LT.linked_annular_moment(ctx,X,k,21;κ,max_dimension=3)
        @test !fail.accepted && fail.reason===:integration
        @test isnothing(fail.mean) && isnothing(fail.moment) && isnothing(fail.moments)
    end
end

@testset "Согласование моментов на контактной проекции" begin
    ctx,X,κ = contact_case(;periods=33,stride=1)
    for k in 1:2
        a = LT.linked_annular_moment(ctx,X,k,21;κ,degree=12,orders=(22,26,30,31))
        @test a.accepted && all(x->x.method===:contacts,a.report)
        cell = LT._annular_cell(ctx,X,k,21,κ,:k2)
        p = LT._annular_full_pencil(cell)
        y = LT._annular_weighted_modes((;p...,amplitudes=ones(4)),cell.lo,cell.hi,12)
        for l in 1:13, name in (:G,:L,:P)
            @test norm(a.moments[l][name]-y[l][name][2:3,2:3])<1.e-8
        end
    end
end

end
