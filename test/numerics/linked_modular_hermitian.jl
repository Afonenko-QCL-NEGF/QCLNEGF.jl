module LinkedModularHermitianTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Та же входная матрица K. Целевое округление производится только после
# обоих произведений, с независимой правой расстановкой скобок.
function reference(left,K,right=left)
    setprecision(BigFloat,192) do
        wide(A) = Complex{BigFloat}.(A)
        ComplexF64.(wide(left)*(wide(K)*wide(right)'))
    end
end

@testset "Субнормальный хвост и проверка до симметризации" begin
    u = nextfloat(0.)
    R = reshape(ComplexF64[.375,.625im],2,1)
    K = fill(ComplexF64(2u),1,1)
    # Оба множителя в R*K округляются до единицы последнего разряда.
    # В прежнем порядке это даёт лишний элемент только с одной стороны.
    raw = (R*K)*R'
    op = (;nz=2,ne=1,nk=1)
    check(X) = LT._modular_occupation(op,reshape(X,2,2,1,1))
    @test !ishermitian(raw)
    @test_throws ArgumentError check(raw)
    X = LT._modular_kinetic_return(R,K)
    @test X == reference(R,K)
    @test ishermitian(X) && X[2,2]==u && check(X)===nothing
    @test iszero(LT._modular_kinetic_seam(R[1:1,:],K,R[2:2,:]))

    # Почти погашенная компонента v=(1,3) при фиксированной K=v*v'.
    # Проверяем точность относительно 192 бит, включая малые хвосты.
    R = ComplexF64[3.03001 -1.01; 3.09+3e-5im -1.03]
    for scale in (1.,0x1p-940)
        K = scale .* ComplexF64[1 3; 3 9]
        X = LT._modular_kinetic_return(R,K)
        Y = reference(R,K)
        @test ishermitian(X) && check(X)===nothing
        @test norm(X-Y) <= 8eps(Float64)*norm(R)^2*norm(K)
        @test norm(X-Y) <= 5e-5norm(Y)
    end
    bad = ComplexF64[1 im; im 1]
    @test_throws ArgumentError check(bad)
    @test_throws ArgumentError LT._modular_kinetic_return(R,bad)
    @test_throws ArgumentError LT._modular_kinetic_return(R,ComplexF64[1 0; 0 Inf])
    # Эрмитизация не исправляет отрицательную собственную моду.
    indefinite = ComplexF64[1 im; -im 0]
    @test LT._modular_kinetic_return(Matrix{ComplexF64}(I,2,2),indefinite) == indefinite
end

function fixture()
    p = reference_parameters(;V_period=0u"mV",Tᴸ=140u"K")
    s = ScaleSystem()
    n = NumericalParameters(;N_z=17,N_b=2,P_basis=1,N_k=3,N_E=41,N_φ=8,N_qz=13,
        spatial_layer_cells=[2,4,2,4,2,3],E_min=-0.3u"eV",E_max=0.5u"eV",M_E=0.04u"eV",
        k_max=0.5u"nm^-1",qz_max=4u"nm^-1",η_seed=0.5u"meV")
    g = build_grids(p,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,3,7,9,13,15,18]]-[0.,3.26,11.25,13.15,21.55,24.45,29.61])<=16eps(Float64)*30
    @test maximum(abs,faces[[1,3,7,9]]-ustrip.(u"nm",p.interfaces))<=16eps(Float64)*30
    profiles = LT.linked_sheet_profiles(p,n,s,g,22.7u"nm")
    geo,_ = LT.linked_reference_geometry(p,n,s,g,profiles;
        local_rank=n.N_z,projection_tolerance=1e-12,coordinates=true)
    return LT.linked_bdd_chain(p,n,s,g,profiles,geo;periods=3)
end

@testset "W8, два торца, прямоугольные опоры швов и общий знак тока" begin
    chain = fixture()
    config = (;modes=8,tails=1,periods=4,phases=25)
    space = LT.linked_modular_band_space(chain;config...)
    direct = LT.linked_modular_space(chain;config...)
    (;nz,periods,offsets) = space
    n = zeros(ComplexF64,nz,nz,periods)
    p = similar(n)
    for j in 1:periods
        n[:,:,j] .= Hermitian(diagm(0=>fill(.031+.013j,nz),1=>fill(.004im,nz-1)))
        p[:,:,j] .= 0x1p-930 .* Hermitian(diagm(0=>fill(.087-.007j,nz),1=>fill(.003,nz-1)))
    end
    sigma = -.5im .* (n+p)
    k,E,V,U = 2,.571,-.031,collect(range(-.023,.019;length=nz))
    args = (k,E,U,V,sigma,n,p)
    obs = LT.linked_modular_band_resolvent(space,args...;centres=offsets,balance=true)
    ref = LT.linked_modular_resolvent(direct,args...;centres=offsets,balance=true)
    H = LT._modular_open_hamiltonian(space,k,U,V)
    ops = LT._modular_band_operators(space,E,H,sigma,n,p,nothing,true)
    chosen = LT._modular_band_selected(ops)
    for seq in (obs,ref)
        @test all(x->ishermitian(x.L) && ishermitian(x.P),seq)
        @test !ishermitian(first(seq).G)
        @test iszero(first(seq).current[1]) && iszero(last(seq).current[end])
        for j in 1:periods-1
            @test seq[j].current[end]==seq[j+1].current[1]
            @test seq[j].flow_p[end]==-seq[j+1].flow_p[1]
        end
    end
    for j in 1:periods
        cols,R = LT._modular_band_rows(space,j)
        @test obs[j].current ≈ ref[j].current rtol=2e-10 atol=2e-11
        @test norm(obs[j].balance.residual)<1e-10
        for (key,field,flow) in ((:n,:L,:flow),(:p,:P,:flow_p))
            K = LT._modular_band_kinetic(space,chosen,key,cols,cols)
            X = getproperty(obs[j],field)
            @test X ≈ getproperty(ref[j],field) rtol=2e-10
            @test norm(X-reference(R,K)) <= 16eps(Float64)*size(R,2)*norm(R)^2*norm(K)
            j==periods && continue
            remote,T = LT._modular_band_rows(space,j+1)
            B = LT._modular_band_kinetic(space,chosen,key,cols,remote)
            a,b = R[end:end,:],T[1:1,:]
            value = space.geometry.hop*imag(only(reference(a,B,b)))
            bound = 16eps(Float64)*max(size(B)...)*abs(space.geometry.hop)*norm(a)*norm(B)*norm(b)
            @test abs(getproperty(obs[j],flow)[end]-value) <= bound
        end
    end
    n[1,2,1] += .01im
    @test_throws ArgumentError LT.linked_modular_band_resolvent(space,args...)
    @test_throws ArgumentError LT.linked_modular_resolvent(direct,args...)
end
end
