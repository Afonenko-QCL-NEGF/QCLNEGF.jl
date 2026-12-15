module LinkedInelasticLATests
include("../support/common.jl")
using Random
import QCLNEGF.LinkedTransport as LT
const S = QCLNEGF.ScaleSystem(E₀=1u"meV",L₀=1u"nm")
const P = (; Ξ=8u"eV",ρ_m=5300u"kg/m^3",v_s=5240u"m/s",Tᴸ=140u"K",ħωᴸᴼ=36.7u"meV",
    layers=[(;d=2u"nm"),(;d=2u"nm")],interfaces=[2u"nm"])
const kBT = ustrip(u"meV",QCLNEGF.QCLDomain.CODATA.kᴮ*P.Tᴸ)
const wk = diff([0.,0.05,0.15,0.25].^2)/(4π)
grid(n) = (;x=[0.5,1.5,2.5,3.5],wˣ=ones(4),ε=collect(-n:2n).*(36.7/n),κ=[0.,0.1,0.2],wᵏ=wk)
const frame = Matrix(qr(randn(MersenneTwister(777),ComplexF64,4,2)).Q)
const opts = (;workers=2,max_bytes=2^23)
plan(n;kwargs...) = LT.linked_inelastic_la(P,S,grid(n),frame;opts...,kwargs...)
rel(a,b) = norm(a-b)/norm(b)

function weight_test()
    refs = [(1088.865913328,501.981997051),(1089.831642263,500.233708130)]
    # Core хранит ħ до 10 значащих цифр. Интеграл разности проверяем
    # с тем же ħ, непрерывные ветви независимо по числам SI с h/(2π).
    ω = ustrip(u"J*s",QCLNEGF.QCLDomain.CODATA.ħ)
    v = 5240.
    qmax = ustrip(u"J",19u"meV")/(ω*v)
    factor = ustrip(u"J",P.Ξ)^2*ω/(4π*5300*v) / (ustrip(u"J",1u"meV")*1e-9)^2
    exact(q) = factor*(sqrt(qmax^2-q^2)*qmax+(q==0 ? 0. : q^2*asinh(sqrt(qmax^2-q^2)/q)))
    err = zeros(4,3)
    for (j,n) in pairs((16,32,64))
        la = plan(n;vertex=:point,nangle=8)
        @test all(la.emission.≥la.absorption.>0)
        @test la.emission[1]==la.absorption[1]==0.5
        @test la.emission ./ la.absorption ≈ exp.((0:length(la.emission)-1)*la.step/la.kT)
        for (i,k) in pairs((1,3))
            weights = la.covariance[1,1,:,LT._la_pair(1,k)]
            em,ab = dot(weights,la.emission),dot(weights,la.absorption)
            difference = exact(grid(n).κ[k]*1e9)
            @test em-ab ≈ difference rtol=1e-10
            err[2i-1:2i,j] .= abs.([em,ab]./refs[i].-1)
        end
    end
    @test maximum(err[:,end]) < 1e-3
    @test all(err[:,2:end] .< 0.4*err[:,1:end-1])
end

function refinement(la)
    qz = plan(16;order=24,phase_limit=4.)
    coarse = plan(16;nangle=16)
    finer = plan(16;nangle=64)
    dqz = rel(la.covariance,qz.covariance)
    dangle1 = rel(coarse.covariance,la.covariance)
    dangle2 = rel(la.covariance,finer.covariance)
    @test dqz<1e-4
    @test dangle2<1e-4
    @test all(eigmin(Symmetric(C)) > -1e-10*norm(C) for C in eachslice(la.covariance;dims=(3,4)))
end

function bad_inputs(la)
    @test_throws ArgumentError plan(16;max_bytes=100)
    @test_throws ArgumentError plan(16;vertex=:bad)
    @test_throws ArgumentError plan(16;cutoff=0u"meV")
    @test_throws ArgumentError plan(16;order=1)
    @test_throws ArgumentError LT._check_la_model(la,merge(P,(;Ξ=7u"eV")),S,grid(16))
    @test_throws ArgumentError LT._check_la_model(la,P,S,merge(grid(16),(;κ=[0.,0.15,0.2])))
    @test isnothing(LT._check_la_model(la,P,S,grid(16)))
    g = grid(16)
    bad = merge(g,(;x=g.x .+ 0.01))
    @test_throws ArgumentError LT.linked_inelastic_la(P,S,bad,frame;opts...)
    bad = merge(g,(;ε=g.ε .+ (1:length(g.ε)).^2*1e-6))
    @test_throws ArgumentError LT.linked_inelastic_la(P,S,bad,frame;opts...)
    bad = merge(g,(;ε=1.01g.ε))
    @test_throws ArgumentError LT.linked_inelastic_la(P,S,bad,frame;opts...)
    bad = merge(g,(;κ=[0.,0.,0.2]))
    @test_throws ArgumentError LT.linked_inelastic_la(P,S,bad,frame;opts...)
    bad = merge(P,(;interfaces=[1.25u"nm"]))
    @test_throws ArgumentError LT.linked_inelastic_la(bad,S,g,frame;opts...)
    bad = merge(P,(;Tᴸ=0u"K"))
    @test_throws ArgumentError LT.linked_inelastic_la(bad,S,g,frame;opts...)
    src = zeros(4,2,49,3)
    @test_throws ArgumentError LT.scatter_la_packed!(src,src,la)
    @test_throws DimensionMismatch LT.scatter_la_packed!(similar(src),zeros(2),la)
end

function legacy(la;bose=inv(expm1(36.7/kBT)),elastic=zeros(4))
    t = LT._thermal_transfers(la.energy,36.7)
    return LT.LocalCollisionKernels(frame,wk,elastic,fill(0.01,4),zeros(0,4),zeros(3,3),
        fill(2.0+0im,4,4,3,3),fill(0.001,4,4,3,3),t.plus,t.minus,bose)
end

function make_spectra(la)
    rng = MersenneTwister(144)
    A = zeros(4,length(la.energy),3)
    @views for k in 1:3, e in eachindex(la.energy)
        x = randn(rng,ComplexF64,2,2)
        LT.pack_hermitian!(A[:,e,k],x*x'+I)
    end
    return A
end
function make_occupation(A,la;amplitude=0.)
    # Спектральная мера включает радиальные веса и фактическую ширину.
    ne = length(la.energy)
    measure = vec(sum(A[1:2,:,:];dims=1)[1,:,:]*la.weights_k)*la.step
    base = sum(measure ./ (1 .+ exp.(la.energy/la.kT)))
    E = la.energy .- amplitude*cospi.(2*(0:ne-1)/la.stride)
    μ,total = LT._thermal_number(E,measure,la.kT,base)
    @test total ≈ base rtol=1e-13
    out = zeros(4,2,ne,3)
    @views for i in eachindex(E)
        f,u = LT._thermal_pair(E[i],μ,la.kT)
        out[:,1,i,:] .= f.*A[:,i,:]
        out[:,2,i,:] .= u.*A[:,i,:]
    end
    return out,μ
end

function balance(src,G,la)
    flow = zeros(length(la.energy))
    normflow = 0.
    weights = LT.pack_fro_weights(2)
    @views for e in eachindex(flow), k in eachindex(wk)
        gain = dot(src[:,1,e,k],G[:,2,e,k].*weights)
        loss = dot(src[:,2,e,k],G[:,1,e,k].*weights)
        w = la.step*wk[k]
        flow[e] += w*(gain-loss)
        normflow += w*(gain+loss)
    end
    classes = [sum(flow[j:la.stride:end]) for j in 1:la.stride]
    return (;net=sum(flow)/normflow,classes=sum(abs,classes)/normflow,
        heat=dot(flow,la.energy),scale=normflow*la.kT)
end

function direct(G,la)
    reference = zeros(size(G))
    energy = 0.
    # Независимая свёртка в z на каждой паре энергий и колец.
    ne = length(la.energy)
    n = length(la.emission)
    r = size(la.frame,2)
    A = zeros(ComplexF64,r,r,2,ne,3)
    @views for c in 1:2, e in 1:ne, k in 1:3
        LT.unpack_hermitian!(A[:,:,c,e,k],G[:,c,e,k])
    end
    packed = zeros(r^2)
    for k in 1:3, l in 1:3, j in 1:n
        C = la.covariance[:,:,j,LT._la_pair(k,l)]
        op(X) = la.frame'*(C.*(la.frame*X*la.frame'))*la.frame
        m = j-1
        em,ab = la.emission[j],la.absorption[j]
        for lo in 1:ne-m
            hi = lo+m
            for (c,i,o,b) in ((1,hi,lo,em),(2,lo,hi,em),(1,lo,hi,ab),(2,hi,lo,ab))
                R = op(A[:,:,c,i,l])
                LT.pack_hermitian!(packed,R)
                @views reference[:,c,o,k] .+= (b*wk[l]).*packed
                if c==1
                    gain = real(tr(R*A[:,:,2,o,k]))
                    energy += gain*la.step*wk[l]*wk[k]*b*(la.energy[o]-la.energy[i])
                end
            end
        end
    end
    return reference,energy
end

function check_collision(la)
    v = LT.with_inelastic_la(legacy(la),la)
    @test_throws ArgumentError LT.with_inelastic_la(v,la)
    @test_throws ArgumentError LT.with_inelastic_la(legacy(la;elastic=ones(4)),la)
    @test_throws ArgumentError LT.with_inelastic_la(legacy(la;bose=0.),la)
    @test LT._kernels_with_lo_transfers(v,v.lo_plus,v.lo_minus).la === la
    active = [j-1 for j in eachindex(la.emission) if norm(la.covariance[:,:,j,:])>0]
    @test 1 in active && gcd(la.stride,active...)==1
    A = make_spectra(la)
    for amp in (0.,1.)
        G,μ = make_occupation(A,la;amplitude=amp)
        out = zeros(size(G)...,5)
        LT._thermal_scatter!(out,G,v)
        src = out[:,:,:,:,2]
        single = LT.scatter_la_packed!(similar(src),G,la;workers=1)
        @test single ≈ src rtol=1e-13
        reference,heat = direct(G,la)
        direct_error = rel(src,reference)
        @test direct_error < 1e-10
        LA = balance(src,G,la)
        LO = balance(out[:,:,:,:,1],G,la)
        @test abs(LA.net)<1e-10
        @test abs(LO.net)<1e-10
        @test abs(heat-LA.heat)<1e-10*LA.scale
        @test LO.classes<1e-10
        X = zeros(ComplexF64,2,2)
        minimum_psd = Inf
        @views for k in 1:3, e in eachindex(la.energy), c in 1:2
            LT.unpack_hermitian!(X,src[:,c,e,k])
            minimum_psd = min(minimum_psd,eigmin(Hermitian(X))/norm(X))
        end
        @test minimum_psd ≥ -1e-10
        tail = reshape(exp.((μ .- la.energy)/la.kT),1,:,1)
        kms = rel(src[:,2,:,:].*tail,src[:,1,:,:])
        if amp==0
            @test LA.classes<1e-10
            @test kms < 1e-10
            @test abs(heat) < 1e-10*LA.scale
        else
            @test LA.classes>1e-6
            @test kms > 1e-6
            @test abs(heat-LA.heat)<1e-10*abs(heat)
        end
    end
    # За пределами окна вклад должен теряться, без переноса на другой край.
    δ = zeros(4,2,length(la.energy),3)
    δ[1,1,1,1] = 1.
    result = LT.scatter_la_packed!(similar(δ),δ,la)
    @test any(!iszero,result[:,1,length(la.emission),:])
    @test norm(result[:,1,length(la.emission)+1:end,:]) ≤ 1e-10*norm(result)
    @test all(iszero,result[:,2,:,:])
    fill!(δ,0.)
    δ[1,2,end,end] = 1.
    LT.scatter_la_packed!(result,δ,la)
    @test any(!iszero,result[:,2,end-length(la.emission)+1,:])
    @test norm(result[:,2,1:end-length(la.emission),:]) ≤ 1e-10*norm(result)
    @test all(iszero,result[:,1,:,:])
end

function real_inelastic_check(r)
    q = ComplexF64[sqrt(2/5)*sinpi(z*j/5) for z in 1:4, j in 1:r]
    la = LT.linked_inelastic_la(P,S,grid(16),q;opts...)
    ne,nk = length(la.energy),length(la.weights_k)
    rng = MersenneTwister(190+r)
    source = zeros(r^2,2,ne,nk)
    spectrum = fill(NaN,size(source))
    @views for k in 1:nk, e in 1:ne, c in 1:2
        x = randn(rng,ComplexF64,r,r)
        LT.pack_hermitian!(source[:,c,e,k],x*x'+I)
    end
    spectrum[:,1,:,:] .= source[:,1,:,:]
    # Малый хвост L должен сохраниться, даже когда g округляется к единице.
    factors = [LT._thermal_pair(E,-700.,la.kT) for E in la.energy]
    @test all(p->0 < p[1] < eps() && p[2]==1.,factors)
    thermal = similar(source)
    @views for e in 1:ne, c in 1:2
        thermal[:,c,e,:] .= factors[e][c].*spectrum[:,1,e,:]
    end
    source[:,1,:,:] .*= 1e-28
    initial = copy(source)
    weights = LT.pack_fro_weights(r)
    fro2(x) = sum(weights[i]*abs2(x[i]) for i in eachindex(weights))
    for (X,G,f) in ((source,source,nothing),(spectrum,thermal,factors))
        old = LT._scatter_la_packed!(similar(G),X,la,2,f;split=false)
        expected,_ = direct(G,la)
        first = LT.scatter_la_packed!(fill(NaN,size(G)),G,la;workers=1)
        second = LT._scatter_la_packed!(fill(NaN,size(G)),X,la,2,f)
        for actual in (old,first,second)
            # У всех матриц свой масштаб, включая самые малые.
            worst = 0.
            @views for k in 1:nk, e in 1:ne, c in 1:2
                ref = expected[:,c,e,k]
                worst = max(worst,fro2(actual[:,c,e,k]-ref)/fro2(ref))
            end
            @test sqrt(worst) < 2e-12
        end
    end
    @test source==initial
    impulse = zeros(size(source))
    impulse[1,1,1,1] = 1.
    impulse[r,2,end,end] = 1.
    result = LT.scatter_la_packed!(similar(impulse),impulse,la)
    n = length(la.emission)
    @test any(!iszero,result[:,1,n,:]) && all(iszero,result[:,1,n+1:end,:])
    @test any(!iszero,result[:,2,end-n+1,:]) && all(iszero,result[:,2,1:end-n,:])
    # Даже малая ненулевая фаза оставляет общий комплексный путь.
    q[:,1] .*= cis(1e-9)
    phased = LT.linked_inelastic_la(P,S,grid(16),q;opts...)
    old = LT._scatter_la_packed!(similar(source),source,phased,2,nothing;split=false)
    @test LT.scatter_la_packed!(similar(source),source,phased)==old
end

@testset "Inelastic LA. Normalization, shifts and conservation" begin
    la = plan(16)
    @testset "weights" weight_test()
    @testset "quadrature" refinement(la)
    @testset "input" bad_inputs(la)
    @testset "direct" check_collision(la)
    @testset "Вещественный базис, ранг $r" for r in (2,3)
        real_inelastic_check(r)
    end
    A = make_spectra(la)
    G,μ = make_occupation(A,la)
    direct_result = LT.scatter_la_packed!(similar(G),G,la)
    let kernel=la
        # Согласованная проверка обеих карт, включая ускоренное одевание.
        v = LT.with_inelastic_la(legacy(kernel),kernel)
        p = (;v,ne=length(kernel.energy),nk=3,en=kernel.energy)
        ref = LT._thermal_scatter!(zeros(size(G)...,5),G,v)
        @test ref[:,:,:,:,2] ≈ direct_result rtol=1e-13
        for vertices in (nothing,LT._packed_spatial_kernels(v))
            spectrum = fill(NaN,size(G))
            spectrum[:,1,:,:] .= A
            out = LT._thermal_spectral_scatter!(fill(NaN,size(ref)),spectrum,p,μ,kernel.kT,kernel.stride,vertices)
            @test all(isfinite,out)
            for i in axes(out,5)
                @test out[:,:,:,:,i] ≈ ref[:,:,:,:,i] rtol=1e-12
            end
        end
    end
end
# Синтетическая цепь, единичная мода на период. Контроль вызова полного
# LT и ошибок, без утверждений о реальной структуре.
function chain(n;voltage=0.,wrong_weight=false)
    s = QCLNEGF.ScaleSystem()
    p = (; Ξ=8u"eV",ρ_m=5300u"kg/m^3",v_s=5240u"m/s",Tᴸ=140u"K",ħωᴸᴼ=36.7u"meV",
        layers=[(;d=4u"nm")],interfaces=typeof(1u"nm")[])
    energy = collect(-2n:3n)*(0.367/n)
    pair = LT._thermal_transfers(energy,0.367)
    g = (;x=[0.2],wˣ=[0.4],ε=energy,κ=[1.],wᵏ=[0.1])
    q = ones(ComplexF64,1,1)
    la = LT.linked_inelastic_la(p,s,g,q;max_bytes=2^23)
    kernel = LT.LocalCollisionKernels(q,g.wᵏ,[0.],[0.005],ones(1,1),fill(0.005,1,1),
        fill(0.01+0im,1,1,1,1),fill(0.005,1,1,1,1),pair.plus,pair.minus,inv(expm1(0.367/la.kT)))
    kernel = LT.with_inelastic_la(kernel,la)
    modes = Matrix{ComplexF64}(I,3,3)
    h = reshape(ComplexF64[0.1 -0.07 0.;-0.07 0.1 -0.07;0. -0.07 0.1],3,3,1)
    w = wrong_weight ? 1.1pair.weights : pair.weights
    return LT.LinkedProblem(energy,w,g.wᵏ,modes,1,[-1,0,1],voltage,1,
        h,fill(-0.07,2,1),zeros(ComplexF64,1,1,1,5),kernel; spin_degeneracy=2,
        current_scale=1.,density_scale=1.,target_dimless=0.05)
end
@testset "LA thermal path and genuinely free map" begin
    @test_throws ArgumentError chain(16;voltage=1.)
    @test_throws ArgumentError chain(16;wrong_weight=true)
    p = chain(16)
    @test_throws r"rebuild LA" LT.regrid_linked_energy(p,p.en,0.367)
    @test_throws ArgumentError LT._thermal_stride(p,0.17,0.367)
    args = (;thermal_energy=p.v.la.kT,phonon_energy=0.367)
    out = LT.linked_equilibrium(p;args...,seed_broadening=0.05,tolerance=1e-8,
        max_dress=1,free_steps=2,eta=0.)
    fast = LT.linked_equilibrium(p;args...,seed_broadening=0.05,tolerance=1e-8,
        max_dress=1,free_steps=2,eta=0.,spectral_scatter=true,packed_vertices=true)
    pair = LT.linked_equilibrium(p;args...,seed_broadening=0.05,
        tolerance=1e-8,max_dress=1,free_steps=2,eta=0.,spectral_scatter=true,
        packed_vertices=true,packed_kinetics=true)
    @test getproperty.(pair.free,:collision_method)==[:packed_pair,:coordinate]
    @test pair.occupation ≈ out.occupation rtol=1e-11
    @test pair.source ≈ out.source rtol=1e-11
    @test pair.source == LT.scatter_packed!(similar(pair.source),pair.occupation,p.v)
    @test fast.source ≈ out.source rtol=1e-11
    @test !out.dressed_converged
    @test maximum(out.construction.kms_relative) < 1e-10
    @test norm(out.source[:,:,:,:,2]) > 0
    @test length(out.free)==2
    for report in out.free
        @test report.r_identity < 1e-10
        @test report.r_lesser < 1e-10
        @test maximum(abs,report.current_A_cm2) < 1e-10
        @test maximum(report.fresh.kms_relative) < 1e-10
        @test maximum(report.fresh.collision_relative) < 1e-10
        @test minimum(report.min_psd_relative_L_U_A) ≥ -1e-10
    end
    @test out.free[1].r_number>1e-8
    fresh = LT.linked_free_step(p,out.source;args...,chemical_potential=out.last_dressed.μ)
    @test maximum(fresh.report.fresh.kms_relative) < 1e-10
    direct = LT.scatter_la_packed!(similar(fresh.occupation),fresh.occupation,p.v.la)
    @test direct ≈ fresh.source[:,:,:,:,2] rtol=1e-13
end

end
