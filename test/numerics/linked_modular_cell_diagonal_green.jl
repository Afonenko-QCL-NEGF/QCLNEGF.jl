module LinkedModularCellDiagonalGreenTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture()
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=9,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[3,3,3],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,4,7,10]]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[[4,7]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    profiles = build_profiles(phys,n,s,g)
    return (;phys,n,s,g,profiles)
end

function problem(c,shift;id=:M3,dispersion=:causal,backend=:band)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,LT.linked_modular_model(id);
        shift,periods=5,workers=2,max_bytes=2^27,phases=17,dispersion,backend,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end


function sample(q)
    (;nz,ne,nk) = q.op
    U = collect(range(-.014,.018;length=nz))
    x = LT.linked_modular_seed(q;width=.075,mu=.031,potential=U)
    for k in 1:nk,e in 1:ne,i in 1:nz
        x.n[i,i,e,k] *= 1+.08sin(.21*e+.7k+.09i)
        x.p[i,i,e,k] *= 1+.09cos(.16*e-.4k-.31i)
    end
    return x
end

function compare(q,x,phase)
    saved = deepcopy(x)
    compact = LT._modular_compact(q,x)
    fast = LT._modular_cell_diagonal_green(q,x,phase)
    reused = LT._modular_cell_diagonal_green(q,compact,phase)
    ref = LT.linked_modular_cell_phase(q,x,phase;balance=true)
    @test isequal(x,saved) && isequal(compact,LT._modular_compact(q,saved))
    @test isequal(fast,reused) && keys(fast)==keys(ref)
    for key in (:G,:L,:P,:face_current,:collision,:excluded,:continuity)
        @test size(fast[key])==size(ref[key])
        @test fast[key] ≈ ref[key] atol=2e-10 rtol=2e-10
    end
    @test size(fast.residual)==size(ref.residual)
    @test all(>=(0),fast.residual) && max(maximum(fast.residual),maximum(ref.residual))<1e-10
    @test maximum(abs,fast.continuity)<1.e-10
    @test fast.continuity ≈ -diff(fast.face_current;dims=1)+fast.collision-fast.excluded atol=1e-13
    simple = LT._modular_cell_diagonal(q,compact,phase)
    (;nz,ne,nk) = q.op
    (;shift) = q.line
    for k in 1:nk,e in 1:ne
        G,L,P = fast.G[:,:,e,k],fast.L[:,:,e,k],fast.P[:,:,e,k]
        @test issymmetric(G) && ishermitian(L) && ishermitian(P)
        @test real.(diag(L))==simple.L[:,e,k]
        @test real.(diag(P))==simple.P[:,e,k]
        @test im*(G-G') ≈ L+P atol=2e-10 rtol=2e-10
        @test fast.face_current[2:nz,e,k]==2 .* (first(q.line.spaces).geometry.links .* imag.(diag(L,1)))
        if !iszero(shift) && 1<=e+shift<=ne
            @test fast.face_current[end,e,k]==fast.face_current[1,e+shift,k]
            @test fast.residual[e,k]==fast.residual[e+shift,k]
        end
    end
    return fast
end

@testset "Полные физические матрицы при диагональных источниках M3–M8" begin
    c = fixture()
    for (id,shift) in ((:M3,-1),(:M4,1),(:M5,0),(:M6,-4),(:M7,4),(:M8,7))
        q = problem(c,shift;id,dispersion=id===:M8 ? :truncated : :causal)
        x = sample(q)
        for phase in (-.37,0.,.29)
            compare(q,x,phase)
        end
    end
    q = problem(c,-4;id=:M5)
    x = sample(q)
    # Оператор не меняется при переносе ширины между двумя инжекциями.
    # Каждая кинетика отвечает только на собственный источник.
    y = compare(q,(;x...,n=zero(x.n),p=x.p+x.n),.17)
    z = compare(q,(;x...,p=zero(x.p),n=x.p+x.n),.17)
    @test iszero(y.L) && iszero(y.face_current) && iszero(z.P)
    @test y.G==z.G && y.P==z.L
end

@testset "Полюс полуцепи без полюса полного оператора" begin
    # В первой позиции каждого периода E−H−Σ=0. Вся открытая
    # шестимерная цепь обратима. Вторая позиция даёт обе инжекции.
    line = (;M=2,nz=2,shift=0,h=1,counts=[1],spaces=[(;periods=3,offsets=-1:1)],
        voltage=0.,z=[0.,1.])
    H = SymTridiagonal(zeros(6),[-1.,-.8,-1.,-.8,-1.])
    n,p = zeros(2,2,1),zeros(2,2,1)
    n[2,1,1],p[2,1,1] = .12,.07
    sigma = -.5im .* (n+p)
    matrix() = zeros(ComplexF64,2,2,2,1)
    vector() = zeros(2,2,1)
    out = (;G=matrix(),L=matrix(),P=matrix(),face_current=zeros(3,2,1),residual=zeros(2,1),
        collision=vector(),excluded=vector(),continuity=vector())
    ws = LT._modular_cell_scalar_workspace(2,3)
    LT._modular_cell_scalar_class!(out,ws,line,H,sigma,(;n,p),0,1,1)
    @test iszero(ws.left[1].v) && iszero(ws.left[2].u)
    G = inv(-Matrix(H)-Diagonal(repeat(sigma[:,1,1],3)))
    @test out.G[:,:,1,1] ≈ G[3:4,3:4] atol=1e-14
    for (key,A) in ((:L,n),(:P,p))
        ref = G*Diagonal(repeat(A[:,1,1],3))*G'
        @test out[key][:,:,1,1] ≈ ref[3:4,3:4] atol=1e-14
    end
    @test out.residual[1,1]<1e-14
    @test maximum(abs,out.continuity)<1e-14
end

@testset "Отказ при подмене рамы, пары, границы или бюджета" begin
    c = fixture()
    q = problem(c,-4;id=:M5)
    x = sample(q)
    y = LT._modular_compact(q,x)
    green = LT._modular_cell_diagonal_green
    for phase in (-.5,.5,Inf,NaN,true,.17im)
        @test_throws ArgumentError green(q,x,phase)
    end
    for other in (problem(c,-4;id=:M9),problem(c,-4;id=:M1),problem(c,-4;backend=:direct))
        @test_throws ArgumentError green(other,x,.2)
        @test_throws ArgumentError green(other,y,.2)
    end
    @test_throws ArgumentError green(q,(;y...,n=-y.n),0.)
    @test_throws ArgumentError green(q,(;x...,p=-x.p),.1)
    @test_throws ArgumentError green(q,(;x...,mu=Inf),.1)
    @test_throws ArgumentError green(q,(;x...,U=x.U[1:end-1]),.1)
    @test_throws ArgumentError green(q,(;x...,n=x.n[:,:,2:end,:]),.1)
    @test_throws ArgumentError green((;q...,pad=q.pad-1),x,.2)
    @test_throws ArgumentError green((;q...,line=(;q.line...,margin=1)),x,.2)
    @test_throws ArgumentError green((;q...,max_bytes=q.storage.required_bytes+8q.op.ne-1),x,.2)
    a = zero(x.n)
    a[1,2,1,1],a[2,1,1,1] = 1e-23im,-1e-23im
    @test_throws ArgumentError green(q,(;x...,n=x.n+a,p=x.p-a),.1)
    bad = copy(x.n)
    bad[1,1,1,1] += 1e-23im
    @test_throws ArgumentError green(q,(;x...,n=bad),.1)
end
end
