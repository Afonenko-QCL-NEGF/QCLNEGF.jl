module LinkedContourReflectionTests
using LinearAlgebra, Test
import QCLNEGF.LinkedTransport as LT

@testset "Отражение матричной резольвенты на отрицательную частоту" begin
    μ = 0.125
    ω, moment = [0.2,0.6,1.0], [0.4,0.37,0.42]
    z = ComplexF64[0.19,0.03+0.07im,0.22+0.11im]
    G = zeros(ComplexF64,2,2,length(ω),2)
    direct = zeros(ComplexF64,2,2,length(z),2)
    wrong = zero(direct)
    for (k,v) in enumerate((0.08+0.13im,0.08+0im))
        H = [0.3 v; conj(v) -0.15]
        for (j,w) in enumerate(ω)
            plus = inv((μ+im*w)*I-H)
            minus = inv((μ-im*w)*I-H)
            G[:,:,j,k] = plus
            @test maximum(abs,minus-plus') <= 128eps()*max(1.,maximum(abs,minus))
            for (e,x) in enumerate(z)
                a,b = (moment[j]/(2*(x-μ-s*im*w)) for s in (1,-1))
                direct[:,:,e,k] .+= a*plus+b*minus
                wrong[:,:,e,k] .+= a*plus+b*conj.(plus)
            end
        end
    end
    actual = LT._contour_regular(G,μ,ω,moment,z)
    for k in 1:2
        expected = direct[:,:,:,k]
        tol = 128eps()*max(1.,maximum(abs,expected))
        @test maximum(abs,actual[:,:,:,k]-expected) <= tol
        delta = maximum(abs,wrong[:,:,:,k]-expected)
        @test (k==1 ? delta>1e-3 : delta<=tol)
    end
    # На вещественной линии мнимая часть одной связи не равна ширине.
    # Отражение должно исключать ложную ширину даже в пустом хвосте.
    axis = [-23.,real(first(z)),12.]
    h0 = LT._contour_regular(G,μ,ω,moment,axis)
    @test h0[:,:,2,:] ≈ direct[:,:,1,:] rtol=128eps()
    @test abs(imag(h0[1,2,2,1]))>1.e-3
    for k in 1:2,e in eachindex(axis)
        @test ishermitian(h0[:,:,e,k])
        @test iszero(h0[:,:,e,k]-h0[:,:,e,k]')
    end
    @test h0==LT._contour_regular(G,μ,ω,moment,complex.(axis))
    # В нуле с действительной рамой регулярное слагаемое не должно
    # вносить мнимую часть при переходе к пространственным координатам.
    sample(A) = (;G=A,mu=μ,omega=ω,moment)
    noise = copy(G[:,:,:,2:2])
    noise[1,2,1,1] += 1.e-14
    prior = LT._contour_regular(noise,μ,ω,moment,axis)
    @test 0 < maximum(abs,imag.(prior)) < 1.e-12
    clean = LT._field_zero_regular(sample(noise),axis)
    @test clean==real.(prior)
    @test all(isreal,clean)
    @test all(e->issymmetric(clean[:,:,e,1]),eachindex(axis))
    @test_throws ArgumentError LT._field_zero_regular(sample(G),axis)
    @test_throws ArgumentError LT._field_zero_regular(sample(noise),z)
    noise[1,2,1,1] += 8.e-11
    @test_throws ErrorException LT._field_zero_regular(sample(noise),axis)
    @test_throws DimensionMismatch LT._contour_regular(G[:,1:1,:,:],μ,ω,moment,z)
    # Регулярный вклад в обе полевые линии до преобразования дисперсии.
    z0 = fill(0.13+0.07im,size(direct))
    B = ComplexF64[.31,.19+.22im,-.13-.09im]
    v = LT._field_reference((;G,mu=μ,omega=ω,moment),z,B,z0)
    @test v ≈ direct .+ reshape(B,1,1,:,1).*z0 rtol=128eps()
    @test isnothing(LT._contour_triangle_check(view(actual,:,:,:,2:2)))
    @test_throws ArgumentError LT._contour_triangle_check(actual)
    @test_throws DimensionMismatch LT._contour_triangle_check(G[:,1:1,:,:])
    # До сокращения колец. Противоположные нарушения нельзя погасить.
    a = copy(actual)
    a[:,:,:,2] .= permutedims(a[:,:,:,1],(2,1,3))
    @test isnothing(LT._contour_triangle_check(sum(a,dims=4)))
    @test_throws ArgumentError LT._contour_scatter!(similar(a),(;),(;reduced=true),a,true,1)
end
end
