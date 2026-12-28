module LinkedModularPhaseTangentTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const opts = (;cutoff=6.5u"meV",vertex=:cell,nangle=8,order=16,phase_limit=6.)
function problem(id,shift)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=4,k_max=1.6u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[2:3]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    base = LT.linked_modular_problem(phys,n,s,g,build_profiles(phys,n,s,g),
        LT.linked_modular_model(id);shift,periods=3,workers=1,max_bytes=2^28,la_options=opts)
    return LT.linked_modular_resolved_la(LT.linked_modular_offgrid(base,3),phys;la_options=opts),phys
end

function fixture(q,degree)
    nodes,weights = degree==0 ? ([-.34,.19],[.4,.6]) : ([(j-.5)/3-.5 for j in 1:3],fill(1/3,3))
    seed = LT.linked_modular_seed(q;width=.09,mu=.031,potential=[.017,-.003,-.014])
    x = LT.linked_modular_phase_state(q,seed,nodes,weights;degree)
    v = (;n=similar(x.n),p=similar(x.p),U=[.002,-.001,.0005])
    for j in CartesianIndices(x.n)
        i,e,k,a = Tuple(j)
        x.n[j] = .041+.004sin(.35e0*e+.1k+.5a)
        x.p[j] = .055+.006cos(.21e0*e-.1i+.4a)
        v.n[j] = .003sin(.21e0*e+.3i+.2a)
        v.p[j] = .002cos(.09e0*e+.2k-.3a)
    end
    return x,v
end

function direct(q,x,v,h,overlap)
    y = (;x...,n=x.n+h*v.n,p=x.p+h*v.p,U=x.U+h*v.U)
    r = LT.linked_modular_phase_step(q,y;check_pairs=true,overlap)
    return (;r.fresh.n,r.fresh.p,r.fresh.U,r.kinetics.L,r.kinetics.P,
        sigma=LT.linked_modular_phase_sigma(q,y),r.profile,I=r.metrics.I)
end

# Вне корня производная строки умножается на ненулевую невязку.
function verify_balance(q,x,v,F,d,overlap)
    w = reshape(q.op.wk,1,1,:,1)
    moment(a) = vec(sum(a .* w;dims=(1,2,3)))
    left = moment(F.P.*(d.n-v.n)-F.L.*(d.p-v.p))
    right = moment(d.P.*(F.n-x.n)-d.L.*(F.p-x.p))
    scale = norm(moment(abs.(F.P.*v.n)+abs.(F.L.*v.p)+abs.(d.P.*x.n)+abs.(d.L.*x.p)))
    if isnothing(overlap)
        @test norm(left+right)<=2e-10*scale
    else
        @test abs(dot(x.weights,left+right))<=2e-10*scale
    end
    return norm(left+right)/scale
end

function verify(q,x,v,overlap)
    saved = deepcopy((x,v))
    F = direct(q,x,v,0.,overlap)
    parts = LT.linked_modular_phase_directions(q,x,v)
    for k in (:n,:p,:U)
        @test sum(a[k] for a in parts)≈v[k]
    end
    @test parts.filling.n == -parts.filling.p
    @test parts.width.n.*x.p≈parts.width.p.*x.n
    directions = (;parts...,combined=v)
    responses = map(t->LT.linked_modular_phase_tangent(q,x,t;overlap),directions)
    @test iszero(responses.filling.sigma) && iszero(responses.potential.sigma)
    @test norm(responses.filling.L+responses.filling.P)<1e-11*norm(responses.filling.L)
    @test norm(responses.width.sigma)>0
    for k in (:sigma,:L,:P,:n,:p,:U,:profile,:I)
        @test sum(responses[j][k] for j in keys(parts))≈responses.combined[k] rtol=2e-10 atol=1e-13
    end
    for (name,t) in pairs(directions)
        d = responses[name]
        @test d.required_bytes<=q.max_bytes
        @test d.limiter.radius>.001
        @test abs(dot(q.op.widths,d.U))<1e-12*max(1.,norm(d.U))*sum(q.op.widths)
        balance = verify_balance(q,x,t,F,d,overlap)
        errors = Float64[]
        for h in (.001,.0005)
            plus,minus = direct(q,x,t,h,overlap),direct(q,x,t,-h,overlap)
            err = maximum((:sigma,:L,:P,:n,:p,:U,:profile,:I)) do k
                fd = (plus[k]-minus[k])/(2h)
                distance = norm(fd-d[k])
                floor = 200eps()*max(norm(plus[k]),norm(minus[k]))/h
                @test distance <= 5e-7*norm(d[k])+floor
                distance/max(norm(d[k]),1e-12)
            end
            push!(errors,err)
        end
        @info "Производная шага" degree=x.degree overlap=!isnothing(overlap) name errors balance d.I
    end
    @test isequal((x,v),saved)
end

@testset "Полная производная фазового шага" begin
    q,phys = problem(:M6,1)
    x,v = fixture(q,7)
    verify(q,x,v,nothing)
    o = LT.linked_modular_phase_overlap(q,phys,x.nodes,x.weights;la_options=opts)
    verify(q,x,v,o)
    @test_throws ArgumentError LT.linked_modular_phase_tangent(q,x,(;v...,nodes=reverse(x.nodes)))
    @test_throws ArgumentError LT.linked_modular_phase_tangent(q,x,(;v...,U=fill(NaN,3)))
    @test_throws DimensionMismatch LT.linked_modular_phase_tangent(q,x,(;v...,n=v.n[:,:,:,1]))
    need = LT._modular_phase_tangent_budget(q,x,nothing)
    @test_throws ArgumentError LT.linked_modular_phase_tangent((;q...,max_bytes=need-1),x,v)
    empty = deepcopy(x)
    empty.n[1] = empty.p[1] = 0.
    @test_throws ArgumentError LT.linked_modular_phase_directions(q,empty,v)
    backward,_ = problem(:S3,-1)
    y,t = fixture(backward,0)
    verify(backward,y,t,nothing)
end
end
