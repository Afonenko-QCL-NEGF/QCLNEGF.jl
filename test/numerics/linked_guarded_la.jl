module LinkedGuardedLATests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function problem()
    s = QCLNEGF.ScaleSystem(E₀=1u"meV",L₀=1u"nm")
    p = (; Ξ=8u"eV",ρ_m=5300u"kg/m^3",v_s=5240u"m/s",Tᴸ=140u"K",ħωᴸᴼ=36.7u"meV",
        layers=[(;d=2u"nm"),(;d=2u"nm")],interfaces=[2u"nm"])
    g = (; x=[0.5,1.5,2.5,3.5],wˣ=ones(4),ε=collect(-16:32).*(36.7/16),
        κ=[0.,0.1,0.2],wᵏ=diff([0.,0.05,0.15,0.25].^2)/(4π))
    @test [g.x.-g.wˣ/2;last(g.x)+last(g.wˣ)/2] == 0.:4.
    q = ComplexF64[sqrt(2/5)*sinpi(z*j/5) for z in 1:4,j in 1:3]
    la = LT.linked_inelastic_la(p,s,g,q;workers=2,max_bytes=2^23)
    ne,nk = length(g.ε),length(g.κ)
    weights = fill(la.step/π,ne)*la.weights_k'
    return (;v=(;la),ne,nk,nz=4,r=3,en=la.energy,weights)
end

function spectrum(p)
    # Спектр A находится только в первом слоте. Во втором могут быть данные LO.
    A = fill(NaN,p.r^2,2,p.ne,p.nk)
    for k in 1:p.nk,e in 1:p.ne
        x = [cis(0.7j*k*e) for j in 1:p.r]
        LT.pack_hermitian!(view(A,:,1,e,k),x*x'+(2+sin(e*k))*I)
    end
    return A
end

# Независимая матричная сумма в координатном пространстве.
function reference(A,p,factors)
    la = p.v.la
    q = la.frame
    result = zeros(size(A))
    X = zeros(ComplexF64,p.r,p.r)
    packed = zeros(p.r^2)
    @views for l in 1:p.nk,e in 1:p.ne
        LT.unpack_hermitian!(X,A[:,1,e,l])
        G = q*X*q'
        f,u = factors[e]
        for k in 1:p.nk,t in eachindex(la.emission)
            C = la.covariance[:,:,t,LT._la_pair(l,k)]
            LT.pack_hermitian!(packed,q'*(C.*G)*q)
            em,ab = la.emission[t],la.absorption[t]
            for (dest,a,b) in ((e-t+1,em,ab),(e+t-1,ab,em))
                1≤dest≤p.ne || continue
                result[:,1,dest,k] .+= (la.weights_k[l]*f*a).*packed
                result[:,2,dest,k] .+= (la.weights_k[l]*u*b).*packed
            end
        end
    end
    return result
end

function worst_error(result,expected,p)
    weights = LT.pack_fro_weights(p.r)
    fro(x) = sqrt(sum(weights.*abs2.(x)))
    @views return maximum(fro(result[:,c,e,k]-expected[:,c,e,k])/fro(expected[:,c,e,k])
        for c in 1:2,e in 1:p.ne,k in 1:p.nk)
end

function check_operator(p,A,μ,nfft)
    la = p.v.la
    factors = [LT._thermal_pair(E,μ,la.kT) for E in p.en]
    expected = reference(A,p,factors)
    direct = LT._scatter_la_packed!(similar(A),A,la,2,factors)
    g = LT._guarded_la_plan(p;max_bytes=2^23,nfft,audit_period=3)
    out = fill(NaN,size(A))
    g(out,A,la,2,factors)
    @test out == direct
    @test LT._guarded_la_info(g).last.mode == :audit
    fill!(out,NaN)
    g(out,A,la,2,factors)
    info = LT._guarded_la_info(g)
    @test info.last.mode == :fft && info.repaired==0
    @test 0<info.last.relative≤5e-13 && info.last.unresolved==0
    @test worst_error(out,expected,p) ≤ 2e-12
    g(out,A,la,2,factors)
    info = LT._guarded_la_info(g)
    @test info.calls==3 && info.audits==info.direct==2
    @test info.max_relative≤2e-12 && info.max_kms≤1e-10 && info.max_weighted≤1e-10
    @test !info.shutdown && !info.direct_only
    g(out,A,la,2,factors)
    @test LT._guarded_la_commit!(g,out,A,μ,la.kT)
    @test out == direct
    @test LT._guarded_la_info(g).last.mode == :freeze
    g(out,A,la,2,factors)
    info = LT._guarded_la_info(g)
    @test info.last.mode == :direct && info.direct_only && !info.shutdown
    @test info.direct==4 && info.audits==3 && info.calls==5
    @test !LT._guarded_la_commit!(g,out,A,μ,la.kT)
    @test out == direct
end

function check_resources(p,A)
    la = p.v.la
    M = length(la.emission)-1
    workers = min(la.workers,p.ne)
    size_for(nfft) = LT.la_guard_storage(p.nz,p.r,p.nk,p.ne,M,workers;nfft)
    storage = size_for(28)
    # Здесь пяти блоков хватает лишь для первого разбиения.
    @test storage.width==10 && storage.blocks==6
    @test storage.peak isa BigInt
    @test LT.la_guard_storage(4,3,3,1281,34).nfft==108
    @test LT.la_guard_storage(4,3,3,2561,67).nfft==216
    @test LT.la_guard_storage(4,3,typemax(Int),49,9).peak>typemax(Int)
    @test_throws ArgumentError size_for(2M)
    @test_throws ArgumentError size_for(2M+3)
    @test_throws ArgumentError LT.la_guard_storage(4,1,3,49,9)
    plan(;kwargs...) = LT._guarded_la_plan(p;max_bytes=storage.peak,nfft=28,kwargs...)
    @test_throws ArgumentError plan(max_bytes=storage.peak-1)
    @test_throws ArgumentError plan(audit_period=0)
    @test_throws ArgumentError plan(audit_period=25)
    @test_throws ArgumentError plan(nfft=20000,max_bytes=typemax(Int))
    g = plan()
    @test LT._guarded_la_info(g).peak_bytes==storage.peak
    factors = [LT._thermal_pair(E,7.,la.kT) for E in p.en]
    @test_throws ArgumentError g(A,A,la,2,factors)
    @test_throws ArgumentError g(similar(A),A,la,2,nothing)
    @test_throws DimensionMismatch g(similar(A),A,la,2,factors[2:end])
    @test_throws ArgumentError g(similar(A),fill(NaN,size(A)),la,2,factors)
    bad = deepcopy(p)
    bad.v.la.frame[:,1] .*= im
    @test_throws ArgumentError LT._guarded_la_plan(bad;max_bytes=2^23)
end

function check_repairs(p,A)
    la = p.v.la
    factors = [LT._thermal_pair(E,7.,la.kT) for E in p.en]
    g = LT._guarded_la_plan(p;max_bytes=2^23)
    out = similar(A)
    g(out,A,la,2,factors)
    # При локальном провале спектра в малую компоненту просачивается шум БПФ.
    # Защитный пересчёт должен сохранить её масштаб и обе компоненты.
    weak = copy(A)
    weak[:,1,13:37,:] .*= 1e-18
    g(out,weak,la,2,factors)
    info = LT._guarded_la_info(g)
    @test info.last.mode==:fft && 0<info.suspect≤info.repaired<p.ne*p.nk
    @test worst_error(out,reference(weak,p,factors),p) ≤ 2e-12
    # Для исчезающе малой нормы полный контроль обязан завершиться отказом.
    weak[:,1,:,:] .*= 1e-165
    g(out,weak,la,2,factors)
    info = LT._guarded_la_info(g)
    @test info.shutdown && info.direct_only && info.last.unresolved>0
    @test isnothing(info.last.weighted) && all(isfinite,out)
    @test out == LT._scatter_la_packed!(similar(A),weak,la,2,factors)
end

function check_shutdown(p,A)
    la = p.v.la
    factors = [LT._thermal_pair(E,7.,la.kT) for E in p.en]
    g = LT._guarded_la_plan(p;max_bytes=2^23,audit_period=2)
    out = similar(A)
    g(out,A,la,2,factors)
    # Устаревший кэш одинаково искажает оба разбиения. Ошибка видна
    # только в периодическом сравнении с исходной прямой суммой.
    la.covariance .*= 2
    direct = LT._scatter_la_packed!(similar(A),A,la,2,factors)
    g(out,A,la,2,factors)
    info = LT._guarded_la_info(g)
    @test info.last.mode==:audit && info.last.suspect==0
    @test info.shutdown && info.direct_only && info.max_relative≈0.5
    @test out==direct
    @test !LT._guarded_la_commit!(g,out,A,7.,la.kT)
    g(out,A,la,2,factors)
    @test LT._guarded_la_info(g).last.mode==:direct && out==direct
end

@testset "Защищённая локальная БПФ для неупругой LA" begin
    p = problem()
    la = p.v.la
    A = spectrum(p)
    original = copy(A)
    for (μ,nfft) in ((7.,nothing),(-700.,28),(700.,28))
        check_operator(p,A,μ,nfft)
    end
    check_resources(p,A)
    check_repairs(p,A)
    check_shutdown(deepcopy(p),A)
    @test isequal(A,original)
end

end
