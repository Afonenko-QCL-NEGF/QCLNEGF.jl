module LinkedModularBandPivotTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Шов БДД с плохой промежуточной опорой и невырожденной цепью" begin
    z = zeros(ComplexF64,2,2,3)
    for δ in (0.25,2.0^-52,0.)
        d = [0.,0.,1.,1+δ,1/8,16.]
        B = Matrix(SymTridiagonal(d,ones(5)))
        H = SymTridiagonal(-d,-ones(5))
        ops = LT._ModularBandCoordinates(0.,(;diag=fill(I,3)),H,z,z,z,2,true)
        chosen = LT._modular_band_selected(ops)
        exact = Float64.(inv(Rational{BigInt}.(B)))
        @test chosen.method===(δ==0.25 ? :schur : :pivoted)
        if δ==.25
            @test isnothing(chosen.fallback)
        else
            @test chosen.fallback.index==2
            @test chosen.fallback.reason===(iszero(δ) ? :singular : :growth)
        end
        @test chosen.residual<1e-12
        @test chosen.diag[2].b[2,2]≈exact[4,4] atol=1e-14
        for i in 1:3, j in max(1,i-1):min(3,i+1)
            block = LT._modular_band_get(chosen,i,j)
            @test block.b≈exact[2i-1:2i,2j-1:2j] atol=1e-13
            @test iszero(block.n) && iszero(block.p)
        end
        # Возмущение только по нулевому направлению второго блока не
        # меняет диагональ BG. Соседние строки видят его с обеих сторон.
        if iszero(δ)
            bad = deepcopy(chosen)
            bad.diag[2].b .+= [1 -1;-1 1]./16
            @test LT._modular_band_seams(ops,bad)>1e-4
            @test LT._modular_band_residual(ops,bad)>1e-4
        end
    end
end

@testset "Потеря разрядов в L при малой невязке BG" begin
    d = [0.,0.,1.,1+2.0^-16,1/8,16.]
    H = SymTridiagonal(-d,-ones(5))
    z = zeros(ComplexF64,2,2,3)
    n = copy(z)
    n[2,2,2] = 1.
    # Направление коррекции числа при фиксированной Σ.
    ops = LT._ModularBandCoordinates(0.,(;diag=fill(I,3)),H,z,n,z,2,false)
    raw = LT._modular_band_schur(ops;guard=false)
    exact = inv(Rational{BigInt}.(Matrix(-H)))
    target = Float64(exact[4,4]^2)
    @test LT._modular_band_residual(ops,raw)<1e-8
    @test abs(raw.diag[2].n[2,2]-target)>1e-9
    safe = LT._modular_band_selected(ops)
    @test safe.fallback.reason===:kinetic
    @test safe.diag[2].n[2,2]≈target atol=1e-14
end

function tiny_space(modes)
    geometry = (;diagonal=zeros(2,1),links=[-1.],hop=-1.,left=0.,right=0.,x=[.25,.75])
    plan = (;modes,nz=2,width=2,rank=6,block=2,periods=3,count=3,tails=0,required_bytes=2^15)
    kernel = Matrix{ComplexF64}(I,2,2)
    base = (;geometry,plan,kernel,nz=2,periods=3,offsets=-1:1)
    metric,_ = LT._modular_band_metric(base)
    return (;base...,metric)
end

@testset "Обе ориентации цепи, положительные источники и общая опора" begin
    for rev in (false,true)
        d = [0.,0.,1.,1.,1/8,16.]
        rev && reverse!(d)
        n = zeros(ComplexF64,2,2,3)
        n[1,1,rev ? 1 : 3] = .125
        p = 2n
        sigma = -.5im*(n+p)
        for j in 1:3, i in 1:2
            sigma[i,i,j] -= d[2j-2+i]
        end
        plain = tiny_space(0)
        direct = (;plain...,W=Matrix{ComplexF64}(I,6,6))
        args = (1,0.,zeros(2),0.,sigma,n,p)
        opts = (;centres=-1:1,balance=true)
        ref = LT.linked_modular_resolvent(direct,args...;opts...)
        for space in (plain,tiny_space(2))
            actual = LT.linked_modular_band_resolvent(space,args...;opts...)
            @test first(actual).band_method===(rev ? :schur : :pivoted)
            @test isnothing(first(actual).amplitude_fallback)==iszero(space.plan.modes)
            for (a,b) in zip(actual,ref)
                @test a.residual<1e-12
                @test norm(a.balance.residual)<1e-12
                for key in (:G,:L,:P,:current)
                    @test a[key]≈b[key] rtol=2e-12 atol=1e-14
                end
            end
        end
    end
end

@testset "Краткая блочная подготовка и скалярная БДД на шве" begin
    d = [0.,0.,1.,1+2.0^-52,1/8,16.]
    H = SymTridiagonal(-d,-ones(5))
    line = (;M=1,N=1,nk=1,nz=2,slots=1,h=1,shift=0,counts=[1],margin=0,
        spaces=[tiny_space(0)],voltage=0.,z=[0.])
    n = reshape(Matrix{ComplexF64}(I,2,2),2,2,1,1)
    p = 2n
    sigma = zero(n)
    L,P = similar(n),similar(n)
    ws = LT._modular_block_workspace(line)
    s = only(line.spaces)
    @test !LT._modular_block_sweep!(L,P,ws,s,H,0.,1,1,line,sigma,n,p,0)
    q = (;line,pad=0,max_bytes=2^20)
    LT._modular_block_pivoted!(L,P,q,s,H,0.,1,1,sigma,n,p)
    G = inv(Matrix(-H))
    ref = G[3:4,:]*G[3:4,:]'
    @test L[:,:,1,1]≈ref && P[:,:,1,1]≈2ref
    ws2 = LT._modular_cell_scalar_workspace(2,3)
    out = (;G=similar(n),L,P,face_current=zeros(3,1,1),residual=zeros(1,1),
        collision=zeros(2,1,1),excluded=zeros(2,1,1),continuity=zeros(2,1,1))
    x = (;n=ones(2,1,1),p=fill(2.,2,1,1))
    LT._modular_cell_scalar_class!(out,ws2,line,H,zeros(ComplexF64,2,1,1),x,0,1,1)
    @test out.residual[1]<1e-12
    @test out.G[:,:,1,1]≈G[3:4,3:4]
    @test L[:,:,1,1]≈ref && P[:,:,1,1]≈2ref
end

# На неполном последнем блоке проверяем обе полосы и строки баланса
# независимо от критерия перехода на прямую факторизацию.
function bands(X)
    rows = (1:2,3:4,5:5)
    diag = [X[i,i] for i in rows]
    upper = [X[rows[i],rows[i+1]] for i in 1:2]
    lower = [X[rows[i+1],rows[i]] for i in 1:2]
    return (;diag,upper,lower)
end

@testset "Прямое полосное LU на комплексных операторах при S≠I" begin
    M(d,t) = Matrix(Hermitian(diagm(0=>fill(ComplexF64(d),5),1=>fill(ComplexF64(t),4))))
    S,H,N,P = M(1.,.04im),M(.5,.2-.1im),M(.12,.03im),M(.25,.02)
    Σ = M(.1,.07im)-.5im*(N+P)
    energy = .9
    G = inv(energy*S-H-Σ)
    L = G*N*G'
    ops = (;energy,S=bands(S),H=bands(H),Σ=bands(Σ),N=bands(N),P=bands(P),balance=true)
    result = LT._modular_band_pivoted(ops)
    @test LT._modular_band_residual(ops,result)<1e-12
    for (key,X) in pairs((;b=G,n=L,p=G*P*G',d=S\(H*L),c=S\(Σ*L+N*G')))
        ref = bands(X)
        for side in (:diag,:upper,:lower)
            for (a,b) in zip(ref[side],result[side])
                @test a≈b[key] rtol=2e-12 atol=1e-14
            end
        end
    end
end

@testset "Две шкалы невязки скачка в единицах 1/E₀" begin
    for scale in (1e-12,2.)
        A = fill(scale,1,1,1,1)
        L,P = zero(A),zero(A)
        result = LT._modular_spectral_jump(A,L,P)
        w = (;centre=1:1,f=[.5],fb=[.5])
        field = LT._field_energy_defect(L,P,w,-.5im .* A)
        @test result.jump==result.jump_relative==1.
        @test result.jump_mixed==field.jump==min(scale,1.)
    end
end
end
