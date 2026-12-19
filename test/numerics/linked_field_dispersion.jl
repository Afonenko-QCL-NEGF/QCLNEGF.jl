module LinkedFieldDispersionTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Прямая сумма по обоим берегам без БПФ, с независимой записью ядра.
function band(z,w)
    iszero(z) ? w/(2π) : (1-exp(-w*z))/(2π*z)
end
@testset "Скачок D и два берега несимметричной матрицы" begin
    n,r,nk = 9,6,2
    X = [cis(i-2j+.4t-.7k)/(1+j) for i in 1:r,j in 1:r,t in 1:n,k in 1:nk]
    D = X+conj.(permutedims(X,(2,1,3,4)))
    height = 2.75
    for phase in (0.,.5), w in (2.31,Float64(π))
        plan = LT._field_dispersion_plan(n,height;phase,cutoff=w)
        out = LT._field_dispersion(plan,X,D,2)
        # У граничной поправки обе верхние линии тождественно нулевые.
        # Проверяем и знаки нулей в выходных массивах.
        @test isequal(out,LT._field_dispersion(plan,X,D,3))
        for source in (D,zero(D))
            direct = LT._field_dispersion(plan,zero(X),source,1)
            @test isequal(direct,LT._field_dispersion(plan,nothing,source,3;zero_upper=true))
        end
        bad = copy(D)
        bad[end] = NaN
        @test_throws ArgumentError LT._field_dispersion(plan,nothing,bad,3;zero_upper=true)
        @test_throws DimensionMismatch LT._field_dispersion(plan,nothing,D,1)
        @test_throws DimensionMismatch LT._field_dispersion(plan,X,D,1;zero_upper=true)
        @test out.jump_error<5e-14
        for (z,actual) in ((complex(phase),out.real_axis),(im*height,out.upper))
            expected = zeros(ComplexF64,r,r,n,nk)
            for k in 1:nk, e in 1:n, t in 1:n
                ξ = e-t+real(z)
                a = band(height-imag(z)+im*ξ,w)
                b = band(height+imag(z)-im*ξ,w)
                c = band(imag(z)-im*(ξ-phase),π)
                expected[:,:,e,k] .-= a*X[:,:,t,k]+b*X[:,:,t,k]'+im*c*D[:,:,t,k]
            end
            @test isapprox(actual,expected;rtol=1e-13)
        end
        @test_throws ArgumentError LT._field_dispersion(plan,X,X,1)
        @test_throws DimensionMismatch LT._field_dispersion(plan,X[:,:,2:end,:],D,1)
    end
    @test_throws ArgumentError LT._field_dispersion_plan(n,0.)
    @test_throws ArgumentError LT._field_dispersion_plan(n,1.;cutoff=4.)
end
end
