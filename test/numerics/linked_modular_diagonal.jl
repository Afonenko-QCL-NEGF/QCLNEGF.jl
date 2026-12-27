module LinkedModularDiagonalTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture()
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=9,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[3,3,3],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,4,7,10]]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[[4,7]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    profiles = build_profiles(phys,n,s,g)
    return (;phys,n,s,g,profiles)
end

function problem(c,shift;id=:M3,dispersion=:causal,backend=:band)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,LT.linked_modular_model(id);
        shift,periods=5,workers=2,max_bytes=2^27,phases=17,dispersion,backend,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function lift(X)
    nz,ne,nk = size(X)
    Y = zeros(ComplexF64,nz,nz,ne,nk)
    for k in 1:nk,e in 1:ne,i in 1:nz
        Y[i,i,e,k] = X[i,e,k]
    end
    return Y
end

diagonals(A) = [A[i,i,e,k] for i in axes(A,1),e in axes(A,3),k in axes(A,4)]

function sources(q)
    (;nz,ne,nk) = q.op
    n = [.011+.001i+.0014*e+.002k for i in 1:nz,e in 1:ne,k in 1:nk]
    p = [.052-.001i-.0011*e+.003k for i in 1:nz,e in 1:ne,k in 1:nk]
    U = collect(range(-.023,.019;length=nz))
    S = LT.linked_modular_sigma(lift(n),lift(p);pad=q.pad,workers=1,max_bytes=q.max_bytes)
    sigma = diagonals(S)
    @test S==lift(sigma)
    return (;n,p,U,sigma)
end

function compare(q,sigma,n,p,U)
    saved = deepcopy((sigma,n,p,U))
    ref = LT.linked_modular_green(q.line,U,lift(sigma),lift(n),lift(p))
    result = LT._modular_diagonal_green(q,sigma,n,p,U)
    @test keys(result)==(:L,:P)
    @test (sigma,n,p,U)==saved
    for name in (:L,:P)
        X = getproperty(result,name)
        Y = real.(diagonals(getproperty(ref,name)))
        @test size(X)==size(n) && eltype(X)===Float64
        @test minimum(X)>=0
        # Каждый край и каждый класс проверяются отдельно. Вес края может
        # быть мал по сравнению с резонансной частью общего интеграла.
        for k in axes(X,3),e in axes(X,2)
            @test X[:,e,k] ≈ Y[:,e,k] rtol=2e-10 atol=2e-11
        end
    end
    return result
end

@testset "Полная и вспомогательная пары при одной запаздывающей самоэнергии" begin
    c = fixture()
    # Запас по два периода, при |s|=4 меняется длина класса.
    for (shift,id,dispersion) in ((-4,:M3,:causal),(0,:M3,:causal),
            (4,:M3,:causal),(-4,:M8,:truncated))
        q = problem(c,shift;id,dispersion)
        (;n,p,U,sigma) = sources(q)
        @test LT._modular_diagonal_bytes(q)<q.line.required_bytes
        if !iszero(shift)
            @test q.line.counts==[5,6]
            @test q.pad==(dispersion===:causal ? 8 : 0)
            q.pad>0 && @test !iszero(sigma[:,1:q.pad,:])
        end
        physical = compare(q,sigma,n,p,U)
        # Вспомогательные источники равны f p и (1−f)p. Их сумма
        # отличается от исходной Γ, поэтому P нельзя заменять на A−L.
        F = reshape(1 ./ (1 .+ exp.((q.op.en .- .031)./q.op.kT)),1,:,1)
        auxiliary = compare(q,sigma,F.*p,(1 .- F).*p,U)
        @test auxiliary.L+auxiliary.P ≈ physical.P rtol=2e-10 atol=2e-11
        @test norm(auxiliary.L+auxiliary.P-physical.L-physical.P)>1e-5
        single = (;q...,line=(;q.line...,slots=1))
        @test LT._modular_diagonal_green(single,sigma,n,p,U)==physical
    end
end

@testset "Полюс полуцепи при невырожденной полной матрице" begin
    empty = LT._MODULAR_DIAGONAL_FREE
    t = -.21
    n,p = [.035,.014],[.021,.067]
    for z in (0im,1.e-190im,.031+.023im)
        a = .35+.051im
        G = inv(ComplexF64[z -t;-t a])
        L,P = map(X->real.(diag(G*Diagonal(X)*G')),(n,p))
        left = LT._modular_diagonal_extend(empty,z,0.,n[1],p[1])
        right = LT._modular_diagonal_extend(empty,a,0.,n[2],p[2])
        l1,p1 = LT._modular_diagonal_join(left,right,t^2)
        rest = LT._modular_diagonal_extend(left,a,t^2,n[2],p[2])
        l2,p2 = LT._modular_diagonal_join(rest,empty,0.)
        @test [l1,l2]≈L rtol=2e-13
        @test [p1,p2]≈P rtol=2e-13
        if iszero(z)
            @test_throws ErrorException LT._modular_diagonal_join(left,empty,0.)
        end
    end
end

@testset "Ограничения диагональной подготовки" begin
    c = fixture()
    q = problem(c,4)
    (;n,p,U,sigma) = sources(q)
    solve(b) = LT._modular_diagonal_green(b,sigma,n,p,U)
    @test_throws ArgumentError solve(problem(c,4;id=:M1))
    @test_throws ArgumentError solve(problem(c,4;id=:M9))
    @test_throws ArgumentError solve(problem(c,4;backend=:direct))
    @test_throws ArgumentError solve((;q...,line=(;q.line...,margin=1)))
    @test_throws ArgumentError solve((;q...,max_bytes=Int(LT._modular_diagonal_bytes(q))-1))
    @test_throws DimensionMismatch LT._modular_diagonal_green(q,sigma[:,2:end,:],n,p,U)
    @test_throws DimensionMismatch LT._modular_diagonal_green(q,sigma,complex.(n),p,U)
    @test_throws DimensionMismatch LT._modular_diagonal_green(q,sigma,n,p,U[1:end-1])
    invalid = copy(sigma)
    invalid[1,1,1] -= .01im
    @test_throws ArgumentError LT._modular_diagonal_green(q,invalid,n,p,U)
    p[1,1,1] = NaN
    @test_throws ArgumentError solve(q)
end
end
