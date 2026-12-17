module LinkedMatsubaraTransferTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Скалярные линии единичной массы на обеих сторонах μ. Прямые вероятности
# поглощения и излучения, без общего с переносом вычислительного ядра.
function check_lines(t,kT,shifts)
    ε = kT .* [-.989*t.check.domain,-28.,-sqrt(5.),-.0023,0.,.019,1.52,8.2,.92*t.check.domain]
    append!(ε, [s + kT*δ for s in shifts for δ in (-1e-8,1e-8)])
    f = @. 1 / (1 + exp(ε/kT))
    G = inv.(im .* t.omega .- transpose(ε))
    @test maximum(abs, .5 .+ transpose(real.(G))*t.moment .- f) < 1e-13
    out = im .* t.dest_omega .- transpose(ε)
    for (a,Ω) in pairs(shifts)
        if iszero(Ω)
            expected = inv.(out)
        else
            N = inv(expm1(Ω/kT))
            p = transpose((N .+ f) ./ (2N+1))
            expected = @. p/(out+Ω)+(1-p)/(out-Ω)
            if a == length(shifts)
                wrong = @. p/(out-Ω)+(1-p)/(out+Ω)
                @test kT*maximum(abs,wrong-expected) > 1e-3
            end
        end
        S = complex.(t.realmap[:,:,a]*real.(G),t.imagmap[:,:,a]*imag.(G))
        @test kT*maximum(abs,S-expected) < 1e-12
        @test maximum(abs,t.dest_omega .* (S-expected)) < 1e-11
        @test all(<(0),imag.(S))
    end
end

# Двухуровневая проверка через независимые матричные функции. Суммарная
# спектральная масса равна I, поэтому 1/2 есть только на диагонали.
function check_two_levels(t,kT,Ω)
    H = kT .* [-1.6 1.7; 1.7 .72]
    F = inv(I+exp(H/kT))
    N = inv(expm1(Ω/kT))
    G = reduce(vcat, [transpose(vec(inv(im*ω*I-H))) for ω in t.omega])
    M = .5I + reshape(transpose(real.(G))*t.moment,2,2)
    @test maximum(abs,M-F) < 1e-13
    S = complex.(t.realmap[:,:,end]*real.(G),t.imagmap[:,:,end]*imag.(G))
    direct(ω) = ((N*I+F)/((im*ω+Ω)*I-H) + ((1+N)*I-F)/((im*ω-Ω)*I-H))/(2N+1)
    expected = reduce(vcat,[transpose(vec(direct(ω))) for ω in t.dest_omega])
    @test kT*maximum(abs,S-expected) < 1e-12
end

@testset "Момент и фононная свёртка на частотах Мацубары" begin
    for (grid,kT,n,lastn,domain) in ((:standard,.02154,106,131071,2.0^15),
                                     (:refined,.12064,160,1048575,2.0^17))
        shifts = [0.,1e-11,.0082,.144,.367]
        t = LT._matsubara_transfer(kT,shifts;grid)
        @test length(t.indices) == n && first(t.indices)==0 && last(t.indices)==lastn
        @test t.indices==t.dest_indices && t.omega==t.dest_omega
        @test t.realmap[:,:,1]==t.imagmap[:,:,1]==I
        @test !t.check.control && t.check.domain==domain
        dest = LT._matsubara_control_indices(t.indices)
        @test dest[1:5]==t.indices[[1,3,7,n÷3+1,end]]
        @test length(dest)==33 && allunique(dest) && isdisjoint(dest[6:end],t.indices)
        u = LT._matsubara_transfer(kT,shifts;grid,dest_indices=dest)
        @test u.dest_indices==dest && u.indices==t.indices && u.omega==t.omega
        @test u.check.control && u.check.domain==max(domain,exp2(16.5))
        @test u.check.sample_count==719 && u.check.svd_tolerance==2e-15
        @test u.realmap[1:5,:,1]==u.imagmap[1:5,:,1]==t.realmap[[1,3,7,n÷3+1,end],:,1]
        for op in (t,u)
            @test size(op.realmap)==size(op.imagmap)==(length(op.dest_indices),n,length(shifts))
            @test op.omega ≈ (2 .* op.indices .+ 1) .* (π*kT) rtol=5e-16
            @test op.dest_omega ≈ (2 .* op.dest_indices .+ 1) .* (π*kT) rtol=5e-16
            @test op.check.moment_error<1e-13 && op.check.integral_error<1e-12
            check_lines(op,kT,shifts)
            check_two_levels(op,kT,last(shifts))
        end
    end
end

@testset "Отклонение неверной температуры, групп и сетки" begin
    for kT in (0.,-1.,NaN,Inf,true,floatmax(Float64))
        @test_throws ArgumentError LT._matsubara_transfer(kT,[0.,.1])
    end
    for shifts in (Float64[], [.1], [0.,-.1], [0.,0.], [0.,NaN], [0.,Inf], [false,true])
        @test_throws ArgumentError LT._matsubara_transfer(1.,shifts)
    end
    @test_throws ArgumentError LT._matsubara_transfer(1.,[0.];grid=:other)
    for dest_indices in (Int[],[-1],[0.,1.],[0,0],[true],[2^52])
        @test_throws ArgumentError LT._matsubara_transfer(1.,[0.];dest_indices)
    end
    @test_throws ArgumentError LT._matsubara_control_indices(0:6)
    @test_throws ArgumentError LT._matsubara_control_indices(reverse(0:32))
    @test_throws DimensionMismatch LT._matsubara_response!(zeros(1,2),zeros(2,1),[0.],[π],0.)
    # Сдвиг вне области проверки. Занятость отложенной линии не воспроизводится.
    @test_throws ArgumentError LT._matsubara_transfer(1.,[0.,1e12])
end
end
