module LinkedPVWorkspaceTests
using LinearAlgebra, Random, Test
import QCLNEGF.LinkedTransport as LT

@testset "Повторное использование буфера БПФ для невязок" begin
    r,nk,ne = 3,3,129
    energy = collect(range(-2.,10.;length=ne))
    dense = LT.packed_pv(energy)
    pv = LT.packed_pv(energy;fft=true)
    buffer = LT._pv_workspace(pv)
    width = zeros(1,ne)
    for edge in (1,ne)
        fill!(width,0)
        width[1,edge] = 1.
        out = LT.mul_packed_pv!(similar(width),width,pv,buffer)
        @test out ≈ width*dense' rtol=64ne*eps()
    end
    @test_throws DimensionMismatch LT.mul_packed_pv!(similar(width),width,pv,zeros(ComplexF64,1,1))

    rng = MersenneTwister(537)
    p = (;r,nk,ne,weights=rand(rng,ne,nk),const_by_channel=zeros(ComplexF64,r,r,nk,5))
    old = randn(rng,r^2,2,ne,nk,5)
    new = old .+ 1e-10 .* randn(rng,size(old))
    ref = LT.packed_source_residual(old,new,p,dense)
    serial = LT.packed_source_residual(old,new,p,pv)
    @test all(isapprox.(serial,ref;rtol=64ne*eps()))
    @test LT.packed_source_residual(old,new,p,pv;workers=2) == serial
    # После прогрева допускаем место для матриц и служебных данных,
    # но не отдельный буфер на каждое из 2 × 5 × nk преобразований.
    bytes = @allocated LT.packed_source_residual(old,new,p,pv)
    @test bytes < 4 * length(buffer) * sizeof(eltype(buffer))
end
end
