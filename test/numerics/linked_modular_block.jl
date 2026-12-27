module LinkedModularBlockTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture()
    (;phys,s) = joint_grid()
    # Разные ширины у двух торцов. Нулевые граничные добавки здесь
    # изменили бы как обычное поле, так и подготовку в нуле.
    n = NumericalParameters(;N_z=9,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[2,3,4],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,3,6,10]]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[[3,6]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    profiles = build_profiles(phys,n,s,g)
    return (;phys,n,s,g,profiles)
end

function problem(c,shift;id=:M9,backend=:band,dispersion=:causal)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,LT.linked_modular_model(id);
        shift,periods=5,workers=2,max_bytes=2^27,phases=17,dispersion,backend,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function sources(q)
    (;nz,ne,nk) = q.op
    n = zeros(ComplexF64,nz,nz,ne,nk)
    p = similar(n)
    for k in 1:nk,e in 1:ne
        a = [.053cis(.4i+.12*e)+.007k for i in 1:nz]
        b = [.034cis(-.31i+.27*e)-.01im*k for i in 1:nz]
        n[:,:,e,k] .= a*a'+(.017+.0014*e+.002k)*I
        p[:,:,e,k] .= b*b'+(.052-.0011*e+.003k)*I
    end
    U = collect(range(-.023,.019;length=nz))
    sigma = LT.linked_modular_sigma(n,p;pad=q.pad,workers=1,max_bytes=q.max_bytes)
    @test !issymmetric(sigma[:,:,1+q.pad,1])
    return (;sigma,n,p,U)
end

function compare(q,sigma,n,p,U)
    saved = deepcopy((sigma,n,p,U))
    ref = LT.linked_modular_green(q.line,U,sigma,n,p)
    answer = LT._modular_block_green(q,sigma,n,p,U)
    @test keys(answer)==(:L,:P)
    @test (sigma,n,p,U)==saved
    for name in (:L,:P)
        X = getproperty(answer,name)
        Y = getproperty(ref,name)
        @test size(X)==size(n) && eltype(X)===ComplexF64
        @test !Base.mightalias(X,n) && !Base.mightalias(X,p)
        # Включены оба крайних узла у каждого остатка и каждое кольцо.
        for k in axes(n,4),e in axes(n,3)
            @test ishermitian(X[:,:,e,k])
            @test X[:,:,e,k] ≈ Y[:,:,e,k] rtol=2e-10 atol=2e-11
        end
    end
    return answer
end

@testset "Полные M9 и M10 при общих торцах и одной Σ" begin
    c = fixture()
    for (id,shift,dispersion) in ((:M9,-4,:causal),(:M10,4,:causal),
            (:M9,0,:causal),(:M10,0,:causal),(:M10,-4,:truncated),
            (:M9,1,:causal),(:M10,-20,:causal))
        q = problem(c,shift;id,dispersion)
        (;sigma,n,p,U) = sources(q)
        @test LT._modular_block_bytes(q)<q.line.required_bytes
        @test q.op.covariance===:full
        @test first(q.line.spaces).geometry.left!=first(q.line.spaces).geometry.right
        result = compare(q,sigma,n,p,U)
        single = (;q...,line=(;q.line...,slots=1))
        @test LT._modular_block_green(single,sigma,n,p,U)==result
        # Эти источники складываются в p, а не в Γ. Спектральный скачок
        # нельзя использовать вместо второго кинетического отклика.
        F = reshape(1 ./ (1 .+ exp.((q.op.en .- .031)./q.op.kT)),1,1,:,1)
        aux = compare(q,sigma,F.*p,(1 .- F).*p,U)
        @test aux.L+aux.P ≈ result.P rtol=2e-10 atol=2e-11
        @test norm(aux.L+aux.P-result.L-result.P)>1e-5
        if abs(shift)==4 && q.pad>0
            @test q.line.counts==[5,6] && q.pad==8
            @test !iszero(sigma[:,:,1:q.pad,:])
            cut = (;q...,pad=0,dispersion=:truncated)
            short = compare(cut,sigma[:,:,q.pad+1:end-q.pad,:],n,p,U)
            @test !isapprox(short.L,result.L;rtol=1e-10)
        elseif shift==-20
            @test q.line.counts==[1,2]
        end
    end
end

@testset "Одинаковые периоды и полюс отдельной ячейки при нулевом поле" begin
    q = problem(fixture(),0)
    (;sigma,n,p,U) = sources(q)
    (;line) = q
    s = only(line.spaces)
    ws = LT._modular_block_workspace(line)
    k,e = 1,cld(line.M,2)
    H = LT._modular_open_hamiltonian(s,k,U,0.)
    E = line.z[e]
    L,P = similar(n),similar(p)
    @test LT._modular_block_zero!(L,P,ws,s,H,E,e,k,line,sigma,n,p)
    l,f = L[:,:,e,k],P[:,:,e,k]
    LT._modular_block_sweep!(L,P,ws,s,H,E,e,k,line,sigma,n,p,0)
    @test L[:,:,e,k] ≈ l rtol=2e-10 atol=2e-11
    @test P[:,:,e,k] ≈ f rtol=2e-10 atol=2e-11
    # Убираем связи внутри одного периода через Σ. Первая ячейка
    # изолированного периода даёт ровно нулевой ведущий элемент.
    # На открытой цепи его устраняют левая стенка и реальные швы.
    @test !iszero(s.geometry.left) && !iszero(s.geometry.hop)
    nz = s.nz
    base = line.h*nz
    fill!(view(sigma,:,:,e,k),0.)
    for i in 1:nz
        z = i==1 ? 0. : 1+abs(s.geometry.right)+.15im
        sigma[i,i,e,k] = (E-H.dv[base+i])-z
        i==nz && break
        sigma[i,i+1,e,k] = sigma[i+1,i,e,k] = -H.ev[base+i]
    end
    @test !LT._modular_block_zero!(L,P,ws,s,H,E,e,k,line,sigma,n,p)
    compare(q,sigma,n,p,U)
    fill!(ws.B,0.)
    @test_throws SingularException LT._modular_block_inverse!(ws)
end

@testset "Форма, память, поддерживаемая рама и проверка источников" begin
    c = fixture()
    q = problem(c,4)
    (;sigma,n,p,U) = sources(q)
    solve(b) = LT._modular_block_green(b,sigma,n,p,U)
    @test_throws ArgumentError solve(problem(c,4;id=:M1))
    @test_throws ArgumentError solve(problem(c,4;backend=:direct))
    @test_throws ArgumentError solve((;q...,line=(;q.line...,margin=1)))
    @test_throws ArgumentError solve((;q...,max_bytes=Int(LT._modular_block_bytes(q))-1))
    broken = deepcopy(q)
    first(broken.line.spaces).kernel[1,1] = 2.
    @test_throws ArgumentError solve(broken)
    @test_throws DimensionMismatch LT._modular_block_green(q,sigma[:,:,2:end,:],n,p,U)
    @test_throws DimensionMismatch LT._modular_block_green(q,sigma,real.(n),p,U)
    @test_throws DimensionMismatch LT._modular_block_green(q,sigma,n,p,U[1:end-1])
    invalid = copy(sigma)
    invalid[1,1,1,1] -= .01im
    @test_throws ArgumentError LT._modular_block_green(q,invalid,n,p,U)
    invalid = copy(n)
    invalid[1,2,1,1] += .01im
    @test_throws ArgumentError LT._modular_block_green(q,sigma,invalid,p,U)
    p[1,1,1,1] = NaN
    @test_throws ArgumentError solve(q)
end
end
