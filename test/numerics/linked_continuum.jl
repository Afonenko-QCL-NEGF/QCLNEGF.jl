module LinkedContinuum
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

@testset "Экран и продольная мера объёмных LO" begin
    # Прямой интеграл cos(q_z d)/(Q²+q_z²) с проверкой остатка за отсечкой.
    B = 240.
    q,qs = 0.6,0.8
    distance = [0.0,0.5,1.0,1.5]
    exact = LT._continuum_lo_covariance(distance,q,qs,1/(2π))
    function integrated(d,n)
        dq = B/n
        f(t) = cos(t*d)/(t^2+q^2+qs^2)
        return dq/π*((f(0.)+f(B))/2 + sum(j->f(j*dq),1:n-1))
    end
    for (d,x) in zip(distance,exact)
        fine,coarse = integrated(d,24000),integrated(d,12000)
        @test abs(fine-coarse) < 1e-8
        @test abs(x-fine) <= 1/(π*B)+1e-8
    end
    @test exact[1] ≈ 0.5 rtol=1e-12
    @test last(exact) < first(exact)/4

    p,s = reference_parameters(),ScaleSystem()
    cells = [3,4,3,4,3,4]
    n = NumericalParameters(;N_z=sum(cells),N_b=2,P_basis=1,N_E=81,N_k=3,
        E_min=-0.7u"eV",E_max=1.1u"eV",spatial_layer_cells=cells,N_φ=16,N_qz=33,M_E=p.ħωᴸᴼ,
        k_max=0.6u"nm^-1",qz_max=10.0u"nm^-1",η_seed=0.5u"meV")
    g = build_grids(p,n,s)
    profiles = build_profiles(p,n,s,g)
    frame = Matrix{Float64}(I,n.N_z,n.N_z)
    scatter = ScatteringOptions(LO=true,acoustic=false,impurity=false,IFR=false,alloy=false)
    build(;kw...) = LT.linked_reference_kernels(p,s,g,profiles,frame,scatter;kw...)
    result = build(lo_longitudinal=:continuum)
    @test isempty(result.longitudinal.axis) && isempty(result.longitudinal.weights)
    @test result.longitudinal.method == :continuum
    covariance = result.kernel.lo_covariance
    @test isreal(covariance) && real(covariance[1,1,1,1]) > 0
    Q = scaled_value(p.qᴸᴼ_s,s,:wavenumber)
    @test covariance[1,end,1,1]/covariance[1,1,1,1] ≈ exp(-Q*(g.x[end]-g.x[1])) rtol=1e-12
    for a in axes(covariance,3), b in axes(covariance,4)
        matrix = covariance[:,:,a,b]
        @test matrix == covariance[:,:,b,a]
        @test ishermitian(matrix) && eigmin(Hermitian(matrix)) >= -1e-12*norm(matrix)
    end
    @test build().kernel.lo_covariance ≈ build(lo_longitudinal=:axis).kernel.lo_covariance
    @test_throws ArgumentError build(lo_longitudinal=:continuum,longitudinal_tolerance=1e-3)
    @test_throws ArgumentError build(lo_longitudinal=:unknown)
    with_angles = build(lo_longitudinal=:continuum,angular_tolerance=1e-5)
    @test maximum(with_angles.angular_relative_errors) <= 1e-5
    @test with_angles.kernel.lo_covariance[:,:,1,1] ≈ covariance[:,:,1,1] rtol=1e-12
end
end
