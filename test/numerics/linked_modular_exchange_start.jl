module LinkedModularExchangeStartTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const exchange = LT.linked_modular_exchange_start
const estimate = LT.linked_modular_exchange_plan

function fixture(id,shift,s,accelerator)
    c = joint_grid()
    (;phys) = c
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=4,k_max=1.6u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,c.s)
    faces = [0.;cumsum(g.wˣ)] .* (1e9*c.s.L₀_m)
    @test faces≈[0.,3.,7.,10.] atol=16eps(Float64)*10
    @test faces[2:3]≈ustrip.(u"nm",phys.interfaces) atol=16eps(Float64)*10
    model = LT.linked_modular_model(id)
    la_options = (;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.,vertex=:cell)
    base = LT.linked_modular_problem(phys,n,c.s,g,build_profiles(phys,n,c.s,g),model;
        shift,la_options,workers=1,periods=3,max_bytes=2^28,history=0)
    inherited = LT.linked_modular_offgrid(base,s)
    q = LT.linked_modular_resolved_la(inherited,phys;la_options)
    x = LT.linked_modular_seed(q;width=.09,mu=.071,potential=[.017,-.003,-.014])
    for k in 1:q.op.nk,e in 1:q.op.ne,i in 1:q.op.nz
        t = 1+.17sin(.27*e+.53i+.21k)
        split = .09cos(.42*e-.2i)
        x.n[i,i,e,k] *= t+split
        x.p[i,i,e,k] *= t-split
    end
    step = (;quadrature=:adaptive,cell_level=2,guard_order=2,check_pairs=true,accelerator)
    return (;base,inherited,q,x,step)
end

function replay(q)
    (;op,units) = q
    return (;op=(;op.nz,op.ne,op.nk,op.wk,op.step),units=(;units.spin,units.target_dimless))
end

# Независимое число по следам на каждой энергии, без готового профиля.
function sheet(q,Y)
    (;op,units) = q
    integral = sum(op.wk[k]*real(tr(view(Y,:,:,e,k))) for k in 1:op.nk,e in 1:op.ne)
    return (units.spin*op.step/(2π*units.target_dimless))*integral
end

function check_input(x,y,r)
    @test y.mu===x.mu && isequal(y.U,x.U)
    @test isequal(y.n+y.p,x.n+x.p)
    @test !Base.mightalias(y.n,y.p)
    @test all(A->all(B->!Base.mightalias(A,B),(x.n,x.p,x.U)),(y.n,y.p,y.U))
    for (old,new,delta) in ((x.n,y.n,r.delta_n),(x.p,y.p,r.delta_p))
        @test delta>128eps(Float64)
        @test delta≈norm(new-old)/max(norm(old),norm(new)) rtol=2.e-12
        @test all(B->isdiag(B) && isreal(B) && minimum(real,diag(B))>=0,
            eachslice(new;dims=(3,4)))
    end
    @test y.n≈(1-r.a)*x.n+r.b*x.p rtol=8eps(Float64)
    @test y.p≈(1-r.b)*x.p+r.a*x.n rtol=8eps(Float64)
end

function check_response(q,before,after,r)
    (;a,b) = r
    @test before.data.G≈after.data.G rtol=2.e-12
    @test after.data.L≈(1-a)*before.data.L+b*before.data.P rtol=2.e-11
    @test after.data.P≈(1-b)*before.data.P+a*before.data.L rtol=2.e-11
    @test after.data.L+after.data.P≈before.data.L+before.data.P rtol=2.e-11
    @test after.metrics.I≈(1-a)*before.metrics.I+b*sheet(q,before.data.P) rtol=2.e-11
    @test sheet(q,after.data.P)≈(1-b)*sheet(q,before.data.P)+a*before.metrics.I rtol=2.e-11
end

function reject_modes(t,L,P,y)
    (;q,x,base,inherited) = t
    plan = estimate(q.op.nz,q.op.ne,q.op.nk)
    need = q.storage.required_bytes+q.la_plan.extra_bytes+plan.extra_bytes
    @test exchange((;q...,max_bytes=need),x,L,P;fraction=.01)==y
    bad(z) = exchange(z,x,L,P;fraction=.01)
    @test_throws ArgumentError bad(base)
    @test_throws ArgumentError bad(inherited)
    @test_throws ArgumentError bad((;q...,max_bytes=need-1))
    @test_throws ArgumentError bad((;q...,la_plan=(;q.la_plan...,extra_bytes=1)))
    @test_throws ArgumentError bad((;q...,la_audit=(;q.la_audit...,fine=q.la_audit.original)))
    @test_throws ArgumentError bad((;q...,model=LT.linked_modular_model(:M4)))
    @test_throws ArgumentError bad((;q...,model=LT.linked_modular_model(:S1;representation=:wannier_5)))
    @test_throws ArgumentError bad((;q...,offgrid=(;q.offgrid...,factor=7)))
    @test_throws ArgumentError bad((;q...,line=(;q.line...,backend=:direct)))
    @test_throws ArgumentError bad((;q...,line=(;q.line...,shift=0)))
    @test_throws ArgumentError bad((;q...,dispersion=:truncated))
    @test_throws ArgumentError bad((;q...,storage=(;q.storage...,history=1)))
    @test_throws ArgumentError bad((;q...,units=(;q.units...,target_dimless=2q.units.target_dimless)))
    geometry = first(q.line.spaces).geometry
    changed = (;geometry...,faces=geometry.faces.+.01)
    spaces = [(;s...,geometry=changed) for s in q.line.spaces]
    @test_throws ArgumentError bad((;q...,line=(;q.line...,spaces)))
end

@testset "Одно поле, одна ширина и лист, разные заполнения" begin
    for args in ((:S1,1,3,:diagonal),(:S3,-1,5,:none))
        t = fixture(args...)
        (;q,x,step) = t
        F = LT.linked_modular_step(q,x;step...)
        (;L,P) = F.data
        saved = deepcopy((;x,L,P))
        y = exchange(q,F.used,L,P;fraction=.01)
        @test isequal(saved,(;x,L,P))
        @test keys(y)==(:state,:report)
        r = y.report
        @test keys(r)==(:fraction,:number,:holes,:a,:b,:delta_n,:delta_p)
        @test r.fraction===.01 && r.number===F.metrics.I
        @test r.number≈sheet(q,L) rtol=2.e-13
        @test r.holes≈sheet(q,P) rtol=2.e-13
        @test r.a===r.fraction*(r.holes/(r.number+r.holes))
        @test r.b===r.fraction*(r.number/(r.number+r.holes))
        check_input(x,y.state,r)
        @test isequal(exchange(replay(q),saved.x,saved.L,saved.P;fraction=.01),y)
        C = LT.linked_modular_step(q,y.state;step...)
        @test isequal(C.cells.info.nodes,F.cells.info.nodes)
        @test isequal(C.cells.info.weights,F.cells.info.weights)
        check_response(q,F,C,r)
        @test C.metrics.I≈F.metrics.I rtol=2.e-11
        @test sum(C.profile)≈r.number rtol=2.e-11
        # Для центров линейность сохраняется. Лист здесь не фиксировали,
        # коэффициенты обмена взяты по средним на адаптивной мере.
        check_response(q,F.cells.direct,C.cells.direct,r)
        if q.model.id===:S1
            reject_modes(t,L,P,y)
        end
    end
end

function small()
    op = (;nz=2,ne=2,nk=2,wk=[.25,.875],step=.125)
    q = (;op,units=(;spin=2.,target_dimless=.25))
    L = zeros(ComplexF64,2,2,2,2)
    n,p,P = zero(L),zero(L),zero(L)
    for k in 1:2,e in 1:2
        n[1,1,e,k] = e-1
        n[2,2,e,k] = e+k
        p[1,1,e,k] = k-1
        p[2,2,e,k] = 2k
        L[:,:,e,k] = [(e+.25) .1im; (-.1im) .25k]
        P[:,:,e,k] = [.5k (-.1); (-.1) (3.0+e+k)]
    end
    n[1,2,1,1] = complex(-0.,-0.)
    p[1,1,1,1] = complex(-0.,-0.)
    return q,(;n,p,U=[-0.,.01],mu=.0),L,P
end

@testset "Две линии, разные масштабы и точное восстановление меньшей" begin
    q,x,L,P = small()
    y = exchange(q,x,L,P;fraction=.125)
    r = y.report
    check_input(x,y.state,r)
    @test r.number≈sheet(q,L) && r.holes≈sheet(q,P)
    @test (1-r.a)*r.number+r.b*r.holes≈r.number
    @test !isapprox(r.number,1.)
    @test isequal(y.state.n[1,2,1,1],x.n[1,2,1,1])
    @test isequal(y.state.p[1,1,1,1],x.p[1,1,1,1])
    # До второго восстановления точная середина округляется вниз к 1.
    g = nextfloat(1.)
    w = (eps(1.)/2)/g
    @test w*g+(g-w*g)!=g
    @test LT._modular_exchange_pair(0.,g,.25,w)==(eps(1.),1.)
    @test LT._modular_exchange_pair(g,0.,w,.25)==(1.,eps(1.))
    # Квадраты исходных значений наивной нормы вышли бы за диапазон Float64.
    for scale in (1.e-240,1.e240)
        z = (;x...,n=scale*x.n,p=scale*x.p)
        u = exchange(q,z,L,P;fraction=.125)
        @test u.report.delta_n≈r.delta_n rtol=1.e-12
        @test u.report.delta_p≈r.delta_p rtol=1.e-12
        @test u.state.n+u.state.p==z.n+z.p
    end
end

@testset "Вырожденная опора, обманчивое равенство ширины, неверные оси и память" begin
    q,x,L,P = small()
    plan = estimate(2,2,2)
    matrix = 16*2^2*2*2
    @test plan==(;version=1,extra_bytes=4matrix+2^20+512*2+32*2,disk_bytes=4matrix+2^16)
    @test_throws ArgumentError estimate(2,0,2)
    @test_throws ArgumentError estimate(typemax(Int),1,1)
    for fraction in (0.,-0.,-.1,1.,1.1,Inf,NaN,.2f0,true,nextfloat(0.))
        @test_throws ArgumentError exchange(q,x,L,P;fraction)
    end
    @test_throws ArgumentError exchange(q,(;x...,n=x.p),L,L;fraction=.5)
    @test_throws ArgumentError exchange(q,x,L,P;fraction=eps(Float64))
    @test_throws ArgumentError exchange(q,x,zero(L),P;fraction=.5)
    @test_throws ArgumentError exchange(q,x,L,-P;fraction=.5)
    @test_throws DimensionMismatch exchange(q,x,L,P[:,:,1:1,:];fraction=.5)
    @test_throws ArgumentError exchange(q,x,real.(L),P;fraction=.5)
    @test_throws ArgumentError exchange(q,x,L,(P.+im);fraction=.5)
    @test_throws ArgumentError exchange(q,x,fill(complex(NaN),size(L)),P;fraction=.5)
    @test_throws ArgumentError exchange(q,(;x...,mu=Inf),L,P;fraction=.5)
    @test_throws ArgumentError exchange(q,(;x...,U=[0.]),L,P;fraction=.5)
    @test_throws ArgumentError exchange(q,(;x...,p=P),L,P;fraction=.5)
    for (i,j,u,v) in ((1,1,.1im,-.1im),(1,2,.1,-.1),(1,1,-1.,2.),
            (1,1,Inf,0.),(1,1,floatmax(Float64),floatmax(Float64)))
        z = deepcopy(x)
        z.n[i,j,1,1],z.p[i,j,1,1] = u,v
        @test_throws ArgumentError exchange(q,z,L,P;fraction=.5)
    end
    @test_throws ArgumentError exchange((;q...,line=(;shift=0)),x,L,P;fraction=.5)
    @test_throws ArgumentError exchange((;q...,op=(;q.op...,wk=[1.,0.])),x,L,P;fraction=.5)
    @test_throws ArgumentError exchange((;q...,op=(;q.op...,step=NaN)),x,L,P;fraction=.5)
    @test_throws ArgumentError exchange((;q...,units=(;q.units...,spin=-1.)),x,L,P;fraction=.5)
end
end
