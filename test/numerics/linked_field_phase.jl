module LinkedFieldPhaseTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_chain.jl")
include("../support/field_la_reference.jl")

const TOL = 1e-10
phase(p,src,t;kwargs...) = LT.linked_field_phase(p,src,t;phonon_energy=.2,kT=.1,workers=1,kwargs...)
total(src) = dropdims(sum(src;dims=5);dims=5)

# Тепловой закон известен на всей оси. Задаём его в узлах, а на сдвинутых
# точках вычисляем аналитически. Сдвиг в соседях может попасть на внешнюю
# половину шапки. Постоянная дисперсии действует даже за пределами опоры.
function thermal_chain(v,t)
    p = field_chain(v;transformed=true)
    p.const_by_channel[1,1,1,1] = .013
    E = p.en .+ t/40
    width = .07 .+ .02cos.(4p.en)
    f(q) = 1/(1+exp((q-.04)/.1))
    w(i) = 1≤i≤81 ? width[i] : 0.
    gamma(i) = (1-abs(t))*w(i)+abs(t)*w(i+Int(sign(t)))
    src = zeros(1,2,81,1,5)
    src[1,1,:,1,1] .= width.*f.(p.en)
    src[1,2,:,1,1] .= width.*(1 .- f.(p.en))
    saved = deepcopy((;src,p.en,p.h,p.const_by_channel))
    H = diagm(0=>.131 .- v.*[-1,0,1],1=>fill(-.07,2),-1=>fill(-.07,2))
    applied = zeros(1,2,81,1)
    occ = similar(applied)
    modes = map(1:81) do e
        q = E[e] .+ v.*[-1,0,1]
        Γ = gamma.(e .+ round(Int,40v).*[-1,0,1])
        sn,sp = Γ.*f.(q),Γ.*(1 .- f.(q))
        dispersion = [chain_pv([-1.025;p.en;1.025],[0.;width;0.],x) for x in q]
        R = inv(Diagonal(E[e] .- .013 .- dispersion .+ .5im.*Γ)-H)
        L,U = R*Diagonal(sn)*R',R*Diagonal(sp)*R'
        applied[1,:,e,1] .= (sn[2],sp[2])
        occ[1,:,e,1] .= real.((L[2,2],U[2,2]))
        (;R,L,U,A=im*(R-R'))
    end
    error = fill(Inf,4,81)
    W = p.geo.modes
    function sink(e,k,R,L,U,A)
        for (c,ref) in enumerate(modes[e])
            error[c,e] = norm(W*(R,L,U,A)[c]*W'-ref)/norm(ref)
        end
    end
    x = phase(p,src,t;potential=[.031],mode_sink=sink)
    @test x.status==:ok
    a = x.report
    @test saved==(;src,p.en,p.h,p.const_by_channel)
    @test maximum(error)<TOL
    @test max(a.r_dyson,a.r_identity,a.max_gamma_error)<TOL
    @test minimum(a.min_psd_relative_L_U_A)>-TOL
    @test a.energy ≈ E rtol=TOL
    @test x.applied ≈ applied rtol=TOL
    @test x.occupation ≈ occ rtol=TOL
    channels = chain_scatter((;modes))
    fresh = total(channels)
    @test x.fresh ≈ fresh rtol=TOL
    weight = 2*.1/(40*2π)
    J₀ = p.current_scale
    P₀ = J₀*.1
    J = [.14weight*imag(m.L[i+1,i]) for m in modes, i in 1:2]
    @test maximum(abs,a.seam_bins_A_cm2/J₀-J)<TOL
    @test norm(a.current_A_cm2/J₀-vec(sum(J;dims=1)))<TOL
    @test norm(a.energy_flux_W_cm2/P₀-J'*E)<TOL
    @test a.profile ≈ [weight*sum(occ[1,1,:,1])] rtol=TOL
    power(s) = weight*sum(E.*(s[1,1,:,1].*occ[1,2,:,1]-s[1,2,:,1].*occ[1,1,:,1]))
    @test abs(only(a.used.power_to_electrons_W_cm2)/P₀-power(applied))<TOL
    @test norm(a.fresh.power_to_electrons_W_cm2/P₀-power.(eachslice(channels;dims=5)))<TOL
    @test abs(a.balance.field_plus_fresh_W_cm2/P₀-v*sum(J[:,1])-power(fresh))<TOL
    components(s) = (s[1,1,:,1],s[1,2,:,1],s[1,1,:,1]+s[1,2,:,1])
    for (i,(b,c)) in enumerate(zip(components(applied),components(fresh)))
        @test a.used_trace_n_p_gamma[i] ≈ weight*sum(b) rtol=TOL
        @test a.fresh_trace_n_p_gamma[i] ≈ weight*sum(c) rtol=TOL
        @test a.r_source_n_p_gamma[i] ≈ norm(b-c)/max(norm(b),norm(c)) rtol=TOL
    end
    # Простая интерполяция источников нарушила бы тепловой предел.
    wrong = (1-abs(t))*src[1,1,41,1,1]+abs(t)*src[1,1,41+Int(sign(t)),1,1]
    @test abs(wrong-x.applied[1,1,41,1])>1e-6
end

@testset "Обе четверти ячейки, полярности, тепловой предел и прямое обращение" begin
    for v in (-.05,0.,.05), t in (-.25,.25)
        thermal_chain(v,t)
    end
end

@testset "Некоммутирующие Γ и заполнения с разными собственными векторами" begin
    p = field_chain(.05;sites=2,transformed=true)
    src = zeros(4,2,p.ne,1,5)
    width(i) = ComplexF64[.08+.005sin(.3i) .012im; -.012im .05]
    function fraction(i,E)
        s,c = sincos(.34i)
        U = [c -s; s c]
        μ = [.15cos(i),-.17+.1sin(i)]
        return U*Diagonal(1 ./ (1 .+ exp.((E .- μ)./.1)))*U'
    end
    for (i,E) in enumerate(p.en)
        R = sqrt(Hermitian(width(i)))
        F = fraction(i,E)
        LT.pack_hermitian!(view(src,:,1,i,1,1),R*F*R')
        LT.pack_hermitian!(view(src,:,2,i,1,1),R*(I-F)*R')
    end
    x = phase(p,src,.25)
    @test x.status==:ok
    @test x.report.min_gamma_ratio ≈ minimum(inv(cond(width(i))) for i in 1:81) rtol=TOL
    # Для t=1/4 веса Лагранжа на -1:2 равны (-7,105,35,-5)/128.
    for i in (1,41,80)
        E = p.en[i]+1/160
        G = .75width(i)+.25width(i+1)
        R = sqrt(Hermitian(G))
        linear = .75fraction(i,E)+.25fraction(i+1,E)
        F = if i==41
            v = [fraction(j,E) for j in i-1:i+2]
            avg(f) = sum(a*sqrt(Hermitian(f(b))) for (a,b) in zip((-7,105,35,-5),v))/128
            A,B = avg(identity),avg(b->I-b)
            Y = inv(sqrt(Hermitian(A^2+B^2)))
            Y*A^2*Y'
        else
            linear
        end
        sn,sp = (LT.unpack_hermitian!(zeros(ComplexF64,2,2),x.applied[:,c,i,1]) for c in 1:2)
        @test norm(G*F-F*G)>1e-8
        @test sn ≈ R*F*R' rtol=TOL
        @test sn+sp ≈ G rtol=TOL
        @test min(eigmin(Hermitian(sn)),eigmin(Hermitian(sp)))≥-TOL
        i==41 && @test norm(sn-R*linear*R')>1e-5
    end
end

@testset "Объёмная LA и прямой узловой шаг на двух кольцах" begin
    setup = prepare()
    p = setup.field.problem
    src = packed(setup,injection(setup))
    kT = setup.la.kT
    direct = LT.linked_field_step(p,src;phonon_energy=.2,workers=1)
    x = phase(p,src,0.;kT)
    @test x.status==:ok
    @test x.applied==total(src)
    @test x.occupation ≈ direct.occupation rtol=TOL
    @test x.fresh ≈ total(direct.source) rtol=TOL
    @test x.report.current_A_cm2 ≈ direct.report.current_A_cm2 rtol=TOL
    @test x.report.fresh.power_to_electrons_W_cm2 ≈ direct.report.fresh.power_to_electrons_W_cm2 rtol=TOL
    y = phase(p,src,-.25;kT)
    @test y.status==:ok
    @test !iszero(y.report.fresh.power_to_electrons_W_cm2[2])
    @test y.report.r_dyson<TOL
    @test y.report.r_identity<TOL
    src[:,:,11,2,:] .= 0.
    @test phase(p,src,-.25;kT)==(;status=:unresolved,reason=:singular_gamma,ring=2,index=11)
end

@testset "Перенос пары при насыщении и отказ при потере ранга" begin
    p = field_chain(.05;sites=2)
    src = zeros(4,2,p.ne,1,5)
    for c in 1:2
        fill!(src,0.)
        src[1:2,c,:,1,1] .= 1.
        x = phase(p,src,.25)
        @test x.status==:ok
        @test all(iszero,x.applied[:,3-c,:,:])
        @test all(iszero,x.occupation[:,3-c,:,:])
        @test iszero(x.report.r_source_n_p_gamma[3-c])
        src[1:2,3-c,:,1,1] .= 1e-260
        y = phase(p,src,-.25)
        @test y.status==:ok
        @test minimum(y.applied[1:2,3-c,:,:])>0
        @test all(isfinite,y.report.r_source_n_p_gamma)
    end
    src[2,:,8,1,1] .= 0.
    @test phase(p,src,.25)==(;status=:unresolved,reason=:singular_gamma,ring=1,index=8)
    nodal = phase(p,src,0.)
    @test nodal.status==:ok
    @test iszero(nodal.report.min_gamma_ratio)
    @test nodal.occupation ≈ LT.linked_field_step(p,src;phonon_energy=.2,workers=1).occupation rtol=TOL
    src[2,:,8,1,1] .= (-.1,1.1)
    @test phase(p,src,-.25)==(;status=:unresolved,reason=:invalid_fraction,ring=1,index=8)

    # Когда сдвиг на 3/4 шага равен 45 kT, исходная доля 1−exp(−45)
    # округляется к 1. После переноса ветви 1 и 1/2 уже несовместимы.
    kT = .025/60
    cold = field_chain(;bose=inv(expm1(.2/kT)))
    pair = zeros(1,2,cold.ne,1,5)
    pair[1,1,:,1,1] .= 1.
    pair[1,2,:,1,1] .= exp(-45.)
    @test phase(cold,pair,-.25;kT)==(;status=:unresolved,reason=:invalid_fraction,ring=1,index=2)
end

@testset "Ошибочный вход" begin
    p = field_chain(.05)
    src = field_input(p)
    for t in (true,.5,Inf,NaN)
        @test_throws ArgumentError phase(p,src,t)
    end
    for kT in (0.,NaN,.12)
        @test_throws ArgumentError phase(p,src,.25;kT)
    end
    @test_throws ArgumentError phase(p,src,.25;workers=0)
    @test_throws ArgumentError phase(p,src,.25;phonon_energy=.175)
    @test_throws ArgumentError phase(p,src,-.25;potential=[NaN])
    @test_throws ArgumentError phase(field_chain(;wrong_measure=true),src,.25)
    @test_throws DimensionMismatch phase(p,src[:,:,:,:,1:4],-.25)
    src[1] = NaN
    @test_throws ArgumentError phase(p,src,.25)
end
end
