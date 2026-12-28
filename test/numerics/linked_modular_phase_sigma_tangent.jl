module LinkedModularPhaseSigmaTangentTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Ветвь Бернштейна выбирает Γ, а не её вариация" begin
    W = LT._modular_bernstein_matrix(3)
    C = zeros(3,4)
    y,dy = ones(4),[18.,0.,0.,0.]
    # На среднем интервале внутренние коэффициенты исходной функции
    # равны 1-(y[1]-1)/9 и 1-(y[1]-1)/18.
    safe = LT._modular_bernstein_tangent!(C,y,dy,W)
    @test safe.ambiguous==safe.active==0
    @test safe.radius ≈ .5 atol=1e-12
    @test C[2,:] ≈ [0.,-2.,-1.,0.]
    @test C[1,:] ≈ [18.,12.,6.,0.]
    @test !isapprox(C,LT._modular_bernstein_coeff!(similar(C),dy,W))

    y[1] = 19. # Один ноль при другом строго отрицательном коэффициенте.
    active = LT._modular_bernstein_tangent!(C,y,dy,W)
    @test active.ambiguous==0 && active.active==1
    @test active.radius ≈ .5 atol=1e-12
    @test all(iszero,C[2,:])
    y[1] = 10. # Ноль рядом с положительным, выбор меняется при смене знака шага.
    @test LT._modular_bernstein_tangent!(C,y,dy,W).ambiguous==2

    for d in (1,3,7,11)
        A = LT._modular_bernstein_matrix(d)
        z,dz = ones(14),[(-1.)^i*(i+1) for i in 1:14]
        D = zeros(13,d+1)
        info = LT._modular_bernstein_tangent!(D,z,dz,A)
        h = 1.e-4
        @test info.ambiguous==info.active==0 && info.radius>h
        @test isinf(info.radius)==(d==1)
        plus = LT._modular_bernstein_coeff!(similar(D),z+h*dz,A)
        minus = LT._modular_bernstein_coeff!(similar(D),z-h*dz,A)
        @test D ≈ (plus-minus)/(2h) rtol=1e-10
    end
end

@testset "Касательная Σ на обеих внешних полосах и в узлах" begin
    q = (;op=(;nz=1,ne=2,nk=1),pad=1,workers=1,max_bytes=2^20)
    x = (;n=fill(.5,1,2,1,2),p=fill(.5,1,2,1,2),nodes=[-.25,.25],degree=3)
    v = (;n=zero(x.n),p=zero(x.p),U=zeros(1))
    v.n[1],v.p[1] = 20.,-2.
    fft = LT._modular_phase_fft(q,x)
    direct(t) = LT._modular_phase_sigma(q,(;x...,n=x.n+t*v.n,p=x.p+t*v.p),fft)
    h = 1/64
    for (a,active) in ((1.,0),(19.,1))
        x.n[1] = a-.5
        (;sigma,delta,limiter) = LT._modular_phase_sigma_tangent(q,x,v,fft)
        @test sigma==direct(0.)
        @test size(delta)==(1,4,1,2)
        @test limiter.intervals==3 && limiter.edges==2 && limiter.active==active
        @test limiter.radius ≈ .5 atol=1e-12
        @test delta ≈ (direct(h)-direct(-h))/(2h) rtol=2e-13 atol=2e-13
        @test imag(delta[1,2,1,1])==-9.
        for i in (1,4)
            @test isreal(delta[1,i,1,1]) && !iszero(delta[1,i,1,1])
        end
    end
    x.n[1] = 9.5
    @test_throws ArgumentError LT._modular_phase_sigma_tangent(q,x,v,fft)
end

@testset "Независимые кольца Γ и её производной на нескольких потоках" begin
    nz,ne,nk,na = 4,769,5,3
    q = (;op=(;nz,ne,nk),pad=3,workers=1,max_bytes=2^27)
    threaded = (;q...,workers=min(8,Threads.nthreads(:default)))
    n = [.1i+.2k+.001a+.002sin(e) for i in 1:nz,e in 1:ne,k in 1:nk,a in 1:na]
    x = (;n,p=.25 .* n,nodes=[(j-.5)/na-.5 for j in 1:na],degree=7)
    v = (;n=-n,p=.125 .* n,U=zeros(nz))
    serial = LT._modular_phase_sigma_tangent(q,x,v,LT._modular_phase_fft(q,x))
    fft = LT._modular_phase_fft(threaded,x)
    @test fft.plan.slots>1 || Threads.nthreads(:default)==1
    band = q.pad+1:q.pad+ne
    for _ in 1:3
        d = LT._modular_phase_sigma_tangent(threaded,x,v,fft)
        @test d.sigma == serial.sigma && d.delta == serial.delta
        @test imag.(d.sigma[:,band,:,:]) == -.5 .* (x.n+x.p)
        @test imag.(d.delta[:,band,:,:]) == -.5 .* (v.n+v.p)
        @test d.limiter == serial.limiter
    end
end

end
