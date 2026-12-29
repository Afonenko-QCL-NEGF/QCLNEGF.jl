module LinkedModularImpurityTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const options = (;shift=1,periods=3,phases=9,max_bytes=2^28,workers=1,
    la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.,vertex=:cell))

function grid()
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=4,k_max=.6u"nm^-1",
        N_φ=64,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    grid = build_grids(phys,n,s)
    g = LT.linked_gauss_radial(grid,[0.,1/36,9/36,25/36,1.],ones(Int,4))
    @test [0.;cumsum(g.wˣ)] ≈ [0.,.3,.7,1.] atol=16eps()
    return (;phys,n,s,g,profiles=build_profiles(phys,n,s,g))
end

function build(c,name;kw...)
    (;phys,n,s,g,profiles) = c
    model = LT.linked_modular_model(name;kw...)
    q = LT.linked_modular_problem(phys,n,s,g,profiles,model;options...)
    plan = LT.linked_modular_plan(phys,n,s,g,model;options...)
    @test q.storage.required_bytes<=plan.required_bytes
    @test LT._modular_diagonal_profile(model)
    return q,plan
end

# Контроль на целом диске радиуса K без построения кольцевых пар.
# q=2K sin(θ) обращает пересечение в 2K²(π/2−θ−sin(θ)cos(θ)).
function disk(c)
    (;phys,s,g,profiles) = c
    q_s = LT.N._scaled_physics(phys,s).q_s
    K = sqrt(4π*sum(g.wᵏ))
    e,eps0 = LT.RefOps._electron_charge(),LT.RefOps._epsilon_zero()
    h = e^2/(2eps0*phys.ε_s*s.E₀_J)
    rule = LT.gauss_rule(96)
    value = zeros(length(g.x))
    for (node,w) in zip(rule.nodes,rule.weights)
        θ = π/4*(1+node)
        a,b = sincos(θ)
        q = 2K*a
        weight = 4w*a*b*(π/2-θ-a*b)
        for j in eachindex(g.x)
            charge = profiles.Nᴰ[j]*g.wˣ[j]/s.L₀_m^2
            value .+= weight*charge*(h/(q+q_s))^2 .* exp.(-2q .* abs.(g.x .- g.x[j]))
        end
    end
    return value
end

@testset "S3 на БДД, угол и площадь, затем только пары II" begin
    c = grid()
    for name in (:S1,:S3,:M6,:S3IIAngle)
        @test_throws ArgumentError LT.linked_modular_model(name;impurity_pair_order=24)
    end
    @test_throws ArgumentError LT.linked_modular_model(:S3IIArea;representation=:wannier_5)
    @test_throws ArgumentError LT.linked_modular_model(:S3IIArea;impurity_angular_order=64)
    @test_throws ArgumentError LT.linked_modular_model(:S3IIPairs;impurity_pair_order=15)
    @test_throws ArgumentError LT.linked_modular_model(:S3IIPairs;impurity_pair_order=true)
    one,_ = build(c,:S1)
    old,_ = build(c,:S3)
    angle,_ = build(c,:S3IIAngle)
    area,a = build(c,:S3IIArea)
    fine,_ = build(c,:S3IIArea;impurity_pair_order=48)
    resolved,b = build(c,:S3IIPairs)
    @test b.kernel_bytes-a.kernel_bytes==(9+10)*8*a.nz
    @test old.op.wk/sum(old.op.wk) ≈ [1,8,16,11]/36
    for q in (old,angle,area,fine,resolved)
        @test q.el.profiles.Nᴰ==one.el.profiles.Nᴰ
        for j in 1:2
            t = q.op.terms[j]
            @test t.rings.group==ones(Int,4)
            @test t.covariance==one.op.terms[j].covariance
        end
    end
    coeff(q) = q.op.terms[3].covariance[:,1,1,:]
    @test coeff(old)!=coeff(angle) && coeff(angle)!=coeff(area)
    @test vec(coeff(area)) ≈ disk(c) rtol=2.e-10
    @test coeff(area) ≈ coeff(fine) rtol=2.e-10
    w = resolved.op.wk
    C = coeff(resolved)
    @test size(C)==(3,10) && all(>(0),C)
    @test resolved.op.terms[3].rings.group==1:4
    pair(i,j) = max(i,j)*(max(i,j)-1)÷2+min(i,j)
    avg = sum(w[i]*w[j]*C[:,pair(i,j)] for i in 1:4,j in 1:4)/sum(w)^2
    @test avg ≈ vec(coeff(area)) rtol=1.e-13
    x = LT.linked_modular_seed(resolved;width=.05,mu=.012)
    r = LT.linked_modular_step(resolved,x;check_pairs=true)
    base = LT.linked_modular_step(area,x;check_pairs=true)
    @test r.data==base.data && r.fresh.U==base.fresh.U
    @test r.fresh.n!=base.fresh.n && r.fresh.p!=base.fresh.p
    s = LT.linked_modular_scatter(resolved.op,r.data.L,r.data.P)
    @test s.n==r.fresh.n && s.p==r.fresh.p
    line(A) = [real(A[i,i,e,k]) for i in 1:3,e in 1:21,k in 1:4]
    L,P = line(r.data.L),line(r.data.P)
    z = LT._modular_diagonal_scatter(resolved.op,L,P)
    @test z.n≈line(s.n) && z.p≈line(s.p)
    ii = s.by_channel.impurity
    for (source,X) in ((ii.n,L),(ii.p,P))
        direct = [sum(w[j]*C[i,pair(k,j)]*X[i,e,j] for j in 1:4) for i in 1:3,e in 1:21,k in 1:4]
        @test direct ≈ line(source) rtol=1.e-13
    end
    gain,loss = line(ii.n).*P,line(ii.p).*L
    net = sum(w[k]*(gain[:,:,k]-loss[:,:,k]) for k in 1:4)
    @test norm(net)<=1.e-13*sum(w[k]*norm(gain[:,:,k]) for k in 1:4)
    @test_throws ArgumentError LT._modular_s_sources(area,s)
    @test_throws ArgumentError LT._modular_s_sources((;resolved...,model=area.model),s)
    @test_throws ArgumentError LT._modular_s_sources(resolved,r.fresh)
    s.by_channel.LO.n[1,1,1,2] += 1
    s.n[1,1,1,2] = s.by_channel.LO.n[1,1,1,2]+s.by_channel.acoustic.n[1,1,1,2]+ii.n[1,1,1,2]
    @test_throws ArgumentError LT._modular_s_sources(resolved,s)
end

@testset "M6 на БДД, две группы LO при смене правила примеси" begin
    c = grid()
    base,_ = build(c,:M6)
    angle,angular = build(c,:M6IIAngle)
    area,a = build(c,:M6IIArea)
    resolved,b = build(c,:M6IIPairs)
    @test b.kernel_bytes-a.kernel_bytes==(9+10)*8*a.nz
    @test angle.model.impurity_angular_order==64
    @test area.model.impurity_pair_order==resolved.model.impurity_pair_order==24
    @test area.model.groups==angle.model.groups==base.model.groups==:two_lo_one_elsewhere
    @test resolved.model.groups===:two_lo_impurity_rings
    @test_throws ArgumentError LT.linked_modular_model(:M6IIAngle;impurity_pair_order=24)
    @test_throws ArgumentError LT.linked_modular_model(:M6IIArea;impurity_angular_order=64)
    @test_throws ArgumentError LT.linked_modular_model(:M6IIPairs;impurity_pair_order=15)
    @test_throws ArgumentError LT.linked_modular_model(:M6IIPairs;representation=:wannier_5)
    @test_throws ArgumentError LT._modular_choice((;resolved.model...,groups=:impurity_rings),4)
    @test_throws ArgumentError LT._modular_phase_transfers((;area...,model=resolved.model),1)
    for (q,mp,id) in ((angle,angular,:S3IIAngle),(area,a,:S3IIArea),(resolved,b,:S3IIPairs))
        peer,plan = build(c,id)
        @test mp.kernel_bytes-plan.kernel_bytes==2*8*mp.nz
        @test q.model==LT.linked_modular_model(String(q.model.id))
        @test q.el.profiles.Nᴰ==base.el.profiles.Nᴰ
        @test q.op.channels==(:LO,:acoustic,:impurity)
        @test q.op.lo_groups==2 && q.op.other_groups==1
        lo,la,ii = q.op.terms
        @test lo.rings.group==[1,1,2,2] && la.rings.group==ones(Int,4)
        @test lo.covariance==base.op.terms[1].covariance
        @test la.covariance==base.op.terms[2].covariance
        @test ii.rings.group==peer.op.terms[3].rings.group
        @test ii.covariance==peer.op.terms[3].covariance
        @test q.op.wk==peer.op.wk
        @test LT._modular_phase_transfers(q,1)===nothing
    end
    x = LT.linked_modular_seed(resolved;width=.05,mu=.012)
    r = LT.linked_modular_step(resolved,x;check_pairs=true)
    avg = LT.linked_modular_step(area,x;check_pairs=true)
    @test r.data==avg.data && r.fresh.U==avg.fresh.U
    @test r.fresh.n!=avg.fresh.n && r.fresh.p!=avg.fresh.p
    s = LT.linked_modular_scatter(resolved.op,r.data.L,r.data.P)
    @test s.n==r.fresh.n && s.p==r.fresh.p
    for A in (s.by_channel.LO.n,s.by_channel.LO.p)
        @test A[:,:,:,1]==A[:,:,:,2] && A[:,:,:,3]==A[:,:,:,4]
        @test A[:,:,:,1]!=A[:,:,:,3]
    end
    # Даже согласованную с суммой подмену внутри одной группы LO отвергаем.
    by = s.by_channel
    by.LO.p[1,1,1,4] += 1
    s.p[1,1,1,4] = by.LO.p[1,1,1,4]+by.acoustic.p[1,1,1,4]+by.impurity.p[1,1,1,4]
    @test_throws ArgumentError LT._modular_s_sources(resolved,s)
end
end
