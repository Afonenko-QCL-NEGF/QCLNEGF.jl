module LinkedAnnularCovariance
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Мера относительного импульса двух колец" begin
    p,s = reference_parameters(),ScaleSystem()
    cells = [3,4,3,4,3,4]
    n = NumericalParameters(;N_z=sum(cells),N_b=2,P_basis=1,N_E=81,N_k=9,
        E_min=-0.7u"eV",E_max=1.1u"eV",spatial_layer_cells=cells,N_φ=16,N_qz=33,M_E=p.ħωᴸᴼ,
        k_max=0.6u"nm^-1",qz_max=10.0u"nm^-1",η_seed=0.5u"meV")
    g = build_grids(p,n,s)
    gl = LT.linked_gauss_radial(g,[0.,1/36,1/9,1/4,1.],[2,2,2,3])
    for grid in (g,gl)
        f = LT._annular_faces(grid)
        @test f[end] ≈ last(g.κ)
        for j in 1:9,i in 1:j
            t = LT._annular_transfer(f,i,j,LT.gauss_rule(24))
            @test all(>(0),t.weight) && all(>(0),t.q)
            @test sum(t.weight) ≈ 1 atol=2e-13
            @test t.moment_error<1e-12
            # Независимый шестой момент |k−k′|² = s+t−2√st cosφ.
            μ(k,p) = sum(f[k]^(2l)*f[k+1]^(2(p-l)) for l=0:p)/(p+1)
            sixth = μ(i,3)+μ(j,3)+9*(μ(i,2)*μ(j,1)+μ(i,1)*μ(j,2))
            @test sum(t.weight .* t.q.^6) ≈ sixth rtol=2e-12
        end
    end
    f = LT._annular_faces(g)
    # Два независимых равномерных диска радиуса R имеют E[q]=128R/(45π).
    t = LT._annular_transfer(f,1,1,LT.gauss_rule(24))
    @test dot(t.q,t.weight) ≈ 128*f[2]/(45π) rtol=1e-12
    @test_throws ArgumentError LT._annular_faces((;g.κ,wᵏ=-g.wᵏ))
    @test_throws ArgumentError LT._annular_faces((;g.wᵏ,κ=g.κ.+1))
    @test_throws ArgumentError LT._annular_faces((;g.wᵏ,κ=reverse(g.κ)))
    @test_throws DimensionMismatch LT._annular_faces((;g.wᵏ,κ=g.κ[1:8]))
    @test_throws BoundsError LT._annular_transfer(f,0,9,LT.gauss_rule(24))
end

@testset "Ковариация II и парный баланс" begin
    p,s = reference_parameters(),ScaleSystem()
    cells = [3,4,3,4,3,4]
    n = NumericalParameters(;N_z=sum(cells),N_b=2,P_basis=1,N_E=81,N_k=3,
        E_min=-0.7u"eV",E_max=1.1u"eV",spatial_layer_cells=cells,N_φ=16,N_qz=33,M_E=p.ħωᴸᴼ,
        k_max=0.6u"nm^-1",qz_max=10.0u"nm^-1",η_seed=0.5u"meV")
    g = build_grids(p,n,s)
    profiles = build_profiles(p,n,s,g)
    frame = Matrix{Float64}(I,n.N_z,n.N_z)
    function build(active=true;kw...)
        scatter = ScatteringOptions(LO=true,acoustic=false,impurity=active,IFR=true,alloy=false)
        LT.linked_reference_kernels(p,s,g,profiles,frame,scatter;kw...).kernel
    end
    old = build()
    @test old.impurity_covariance == build(impurity_radial=:node).impurity_covariance
    new = build(impurity_radial=:cell_pair)
    @test new.lo_covariance == old.lo_covariance
    @test new.interface_pair == old.interface_pair
    @test new.weights_k == old.weights_k == g.wᵏ
    A = new.impurity_covariance
    @test 0 < norm(A[:,:,1,1]) < norm(old.impurity_covariance[:,:,1,1])
    for i=1:n.N_k, j=1:n.N_k
        @test A[:,:,i,j] == A[:,:,j,i]
        @test eigmin(Hermitian(A[:,:,i,j])) >= -1e-13*norm(A[:,:,i,j])
    end
    @test_throws ArgumentError build(impurity_radial=:wrong)
    @test_throws ArgumentError build(false;impurity_radial=:cell_pair)
end
end
