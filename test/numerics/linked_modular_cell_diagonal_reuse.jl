module LinkedModularCellDiagonalReuseTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture()
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=6,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[2,2,2],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=3,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,3,5,7]]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[[3,5]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    return (;phys,n,s,g)
end

function problem(c,id,shift;workers=2,dispersion=:causal,backend=:band,target=nothing)
    (;phys,n,s,g) = c
    if !isnothing(target)
        donor = target/(phys.f_ion*s.L₀_m^2)*u"m^-2"
        phys = PhysicalParameters((k===:N_dop²ᴰ ? donor : getproperty(phys,k)
            for k in fieldnames(PhysicalParameters))...)
    end
    profiles = build_profiles(phys,n,s,g)
    return LT.linked_modular_problem(phys,n,s,g,profiles,LT.linked_modular_model(id);
        shift,periods=5,workers,max_bytes=2^27,phases=17,dispersion,backend,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function sample(q)
    U = collect(range(-.014,.018;length=q.op.nz))
    x = LT._modular_compact(q,LT.linked_modular_seed(q;width=.075,mu=.031,potential=U))
    for k in 1:q.op.nk,e in 1:q.op.ne,i in 1:q.op.nz
        scale = 1+.08sin(.21*e+.7k+.3i)
        x.n[i,e,k] *= scale
        x.p[i,e,k] *= iszero(q.line.shift) ? scale : 1+.09cos(.16*e-.4k-.7i)
    end
    return x
end

bits(A) = reinterpret(UInt64,vec(A))
function compare(a,b)
    @test typeof(a)===typeof(b)
    for key in (:L,:P)
        @test size(a[key])==size(b[key])
        @test bits(a[key])==bits(b[key])
    end
end

function direction(q,x)
    n,p = zero(x.n),copy(x.p)
    LT._modular_reoccupy!(q.op,n,p,x.mu)
    return (;n,p,x.U,x.mu)
end

@testset "Одна ширина и две пары при обоих знаках поля и в нуле" begin
    c = fixture()
    for (j,id) in enumerate((:M3,:M4,:M5,:M6,:M7,:M8)), shift in (-4,0,4)
        q = problem(c,id,shift;workers=isodd(j) ? 1 : 2)
        x = sample(q)
        aux = direction(q,x)
        saved = deepcopy((x,aux,q.op.en))
        ws = LT._modular_cell_reuse(q,x)
        @test !Base.mightalias(ws.line.z,q.line.z)
        @test size(ws.fft.sigma)==(q.op.nz,q.op.ne+2q.pad,q.op.nk)
        for t in (0.,.317,-.271,prevfloat(.5),-prevfloat(.5),-.271,-0.)
            S = LT._modular_cell_diagonal_sigma(q,x,t)
            ref = LT._modular_cell_diagonal(q,x,t)
            raw = LT._modular_cell_reuse!(ws,t)
            compare(raw,ref)
            @test bits(ws.fft.sigma)==bits(S)
            @test bits(ws.line.z)==bits(LT._modular_cell_problem(q,t).line.z)
            @test all(!Base.mightalias(A,B) for A in raw for B in (x.n,x.p,aux.n,aux.p))
            extra = LT._modular_cell_reuse!(ws,t,aux.n,aux.p)
            @test raw.L===extra.L && raw.P===extra.P && raw.L!==raw.P
            compare(extra,LT._modular_cell_diagonal(q,aux,t;sigma=S))
            @test bits(ws.fft.sigma)==bits(S)
            @test extra.L+extra.P≈ref.P rtol=2e-10 atol=2e-11
        end
        @test isequal(saved,(x,aux,q.line.z)) && q.line.z==q.op.en
    end
    # Новую фазу может первой запросить вспомогательная пара.
    q = problem(c,:M8,-4;dispersion=:truncated)
    x = sample(q)
    ws = LT._modular_cell_reuse(q,x)
    aux = direction(q,x)
    t = .19
    S = LT._modular_cell_diagonal_sigma(q,x,t)
    extra = LT._modular_cell_reuse!(ws,t,aux.n,aux.p)
    compare(extra,LT._modular_cell_diagonal(q,aux,t;sigma=S))
    wrong = LT._modular_cell_diagonal(q,aux,t)
    @test norm(extra.L-wrong.L)>1.e-6*norm(extra.L)
    compare(LT._modular_cell_reuse!(ws,t),LT._modular_cell_diagonal(q,x,t))
end

# Прямой контроль без обращения к компактной рекурсии и без БПФ.
@testset "Срезы полной цепи при прямом интеграле Коши" begin
    c = fixture()
    q = problem(c,:M5,-4)
    d = problem(c,:M5,-4;backend=:direct)
    x = sample(q)
    full = LT._modular_expand(x)
    ws = LT._modular_cell_reuse(q,x)
    (;nz,ne,nk) = q.op
    for t in (-.37,.19)
        W = full.n+full.p
        S = Array{ComplexF64}(undef,nz,nz,ne+2q.pad,nk)
        LT._bdd_cell_segment!(S,W,t-q.pad,0.,1)
        S[:,:,q.pad+1:q.pad+ne,:] .-= .5im .* W
        line = (;d.line...,z=d.op.en .+ t*d.op.step)
        ref = LT.linked_modular_green(line,x.U,S,full.n,full.p)
        value = LT._modular_cell_reuse!(ws,t)
        for name in (:L,:P)
            diag = [real(ref[name][i,i,e,k]) for i in 1:nz,e in 1:ne,k in 1:nk]
            @test value[name]≈diag rtol=2e-10 atol=2e-11
        end
    end
end

function integrate(x,rule,node)
    out = (;L=zero(x.n),P=zero(x.p))
    for (t,w) in zip(rule.nodes,rule.weights)
        LT._modular_cell_add!(out,node(t),w)
    end
    return out
end

@testset "Вложенные и сдвинутые правила, допуск и заряд $kind" for kind in (:fejer2,:edge_cubic)
    c = fixture()
    q = problem(c,:M5,4)
    x = sample(q)
    ws = LT._modular_cell_reuse(q,x)
    centre = map(copy,LT._modular_cell_reuse!(ws,0.))
    rules = (LT._modular_cell_fejer(2,kind),LT._modular_cell_shifted(3,kind),
        LT._modular_cell_fejer(3,kind))
    slow(t) = LT._modular_cell_diagonal(q,x,t)
    fast(t) = iszero(t) ? centre : LT._modular_cell_reuse!(ws,t)
    a = map(r->integrate(x,r,slow),rules)
    b = map(r->integrate(x,r,fast),rules)
    compare(centre,slow(0.))
    for i in eachindex(rules)
        compare(a[i],b[i])
    end
    gap(X,i) = LT._modular_cell_distance(q,(;data=X[3]),(;data=X[i]))
    for i in 1:2
        err,check = gap(a,i),gap(b,i)
        @test isequal(err,check)
        @test LT._modular_cell_agree(err)==LT._modular_cell_agree(check)
    end
    high = last(rules)
    function direct(n,p)
        value(t) = LT._modular_cell_diagonal(q,(;n,p,x.U,x.mu),t;
            sigma=LT._modular_cell_diagonal_sigma(q,x,t))
        return integrate(x,high,value)
    end
    reused(n,p) = integrate(x,high,t->LT._modular_cell_reuse!(ws,t,n,p))
    aux = direction(q,x)
    additional = direct(aux.n,aux.p)
    compare(additional,reused(aux.n,aux.p))
    target = q.units.target_dimless*sum(LT._modular_charge(q,a[3].L+.4 .* additional.L))
    field = problem(c,:M5,4;target)
    before = LT._modular_charge_trial(field,x;extend=true,response=a[3],direction=direct)
    after = LT._modular_charge_trial(field,x;extend=true,response=b[3],direction=reused)
    @test before[2].amount≈-.4 rtol=2e-8 atol=2e-10
    @test isequal(before,after)
end

@testset "Срок жизни снимка, бюджет рабочих массивов и отказ без порчи состояния" begin
    c = fixture()
    q = problem(c,:M8,4)
    x = sample(q)
    extra = LT._modular_cell_reuse_bytes(q)
    limit = q.storage.required_bytes+extra
    @test_throws ArgumentError LT._modular_cell_reuse((;q...,max_bytes=limit-1),x)
    ws = LT._modular_cell_reuse((;q...,max_bytes=limit),x)
    @test ws.required_bytes==limit
    (;fft) = ws
    arrays = (ws.n,ws.p,ws.line.z,ws.L,ws.P,fft.centre,fft.kernel,fft.spectrum,fft.sigma)
    payload = sum(sizeof,arrays)+sum(sizeof,ws.tapes)+sum(sizeof,fft.work)+
        sum(B->sizeof(B.dv)+sizeof(B.ev),ws.H)
    @test payload<=extra
    @test extra<LT.linked_modular_cell_plan(q.op.nz,q.op.ne,q.op.nk,q.pad,q.workers;
        level=2,guard_order=2).extra_bytes
    v = LT._modular_cell_reuse!(ws,.22)
    for t in (-.5,.5,NaN,true,.2im,eps(Float64)^2)
        @test_throws ArgumentError LT._modular_cell_reuse!(ws,t)
    end
    @test_throws ArgumentError LT._modular_cell_reuse!(ws,.22,v.L,x.p)
    @test_throws ArgumentError LT._modular_cell_reuse!(ws,.22,x.n,v.P)
    @test_throws ArgumentError LT._modular_cell_reuse!(ws,.22,x.n,fill(NaN,size(x.p)))
    @test_throws ArgumentError LT._modular_cell_reuse!(ws,.22,x.n[:,2:end,:],x.p)
    @test_throws ArgumentError LT._modular_cell_reuse(q,(;x...,n=-x.n))
    @test_throws ArgumentError LT._modular_cell_reuse(q,(;x...,p=-x.p))
    @test_throws ArgumentError LT._modular_cell_reuse(q,(;x...,U=fill(Inf,q.op.nz)))
    @test_throws DimensionMismatch LT._modular_cell_reuse(q,(;x...,U=x.U[2:end]))
    @test_throws ArgumentError LT._modular_cell_reuse(q,LT._modular_expand(x))
    @test_throws ArgumentError LT._modular_cell_reuse(problem(c,:M9,4),x)
    @test_throws ArgumentError LT._modular_cell_reuse((;q...,workers=0),x)
    @test_throws ArgumentError LT._modular_cell_reuse((;q...,pad=0),x)
    for line in ((;q.line...,slots=0),(;q.line...,counts=reverse(q.line.counts)))
        @test_throws ArgumentError LT._modular_cell_reuse((;q...,line),x)
    end
    compare(LT._modular_cell_reuse!(ws,.22),LT._modular_cell_diagonal(q,x,.22))
    ref = LT._modular_cell_diagonal(q,x,-.36)
    x.n .*= .7
    x.p .*= 1.2
    x.U[1] += .11
    compare(LT._modular_cell_reuse!(ws,-.36),ref)
    changed = LT._modular_cell_reuse!(LT._modular_cell_reuse(q,x),-.36)
    compare(changed,LT._modular_cell_diagonal(q,x,-.36))
    @test !isequal(changed,ref)
end
end
