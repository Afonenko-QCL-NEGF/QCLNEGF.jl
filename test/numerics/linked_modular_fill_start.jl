module LinkedModularFillStartTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture()
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=9,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[3,3,3],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    profiles = build_profiles(phys,n,s,g)
    return (;phys,n,s,g,profiles)
end

function problem(c,id,shift)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,LT.linked_modular_model(id);
        shift,periods=5,workers=1,max_bytes=2^27,phases=17,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function sample(q)
    (;nz,ne,nk) = q.op
    U = collect(range(-.014,.018;length=nz))
    U[2] = -0.
    x = LT.linked_modular_seed(q;width=.04,mu=.031,potential=U)
    for k in 1:nk,e in 1:ne
        x.n[:,:,e,k] .*= 1+.08sin(.21*e+.7k)
        x.p[:,:,e,k] .*= 1+.09cos(.16*e-.4k)
        if q.op.covariance===:full
            a = [.013cis(.15*e+.71j*k) for j in 1:nz]
            b = [.009cis(.23*e*j+.41k) for j in 1:nz]
            x.n[:,:,e,k] .+= Hermitian(a*a')
            x.p[:,:,e,k] .+= Hermitian(b*b')
        end
    end
    x.n[1,1,1,1] = complex(real(x.n[1,1,1,1]),-0.)
    x.p[2,2,1,1] = complex(real(x.p[2,2,1,1]),-0.)
    return x
end

@testset "Смена заполнения на физических осях от E0 до M10" begin
    c = fixture()
    for (i,id) in enumerate((:E0,:M1,:M2,:M3,:M4,:M5,:M6,:M7,:M8,:M9,:M10))
        q = problem(c,id,isodd(i) ? 4 : -4)
        x = sample(q)
        saved = deepcopy(x)
        y = LT.linked_modular_fill_start(q,x)
        @test keys(y)==(:n,:p,:U,:mu)
        @test size(y.n)==size(y.p)==(9,9,21,2)
        @test y.n==.5 .* x.n && y.p==x.p .+ .5 .* x.n
        @test y.n+y.p≈x.n+x.p rtol=4eps(Float64)
        @test y.U==x.U && y.mu==x.mu
        @test all(A->all(B->!Base.mightalias(A,B),(x.n,x.p,x.U)),(y.n,y.p,y.U))
        @test !Base.mightalias(y.n,y.p)
        for A in (y.n,y.p), e in 1:q.op.ne, k in 1:q.op.nk
            B = A[:,:,e,k]
            @test ishermitian(B)
            @test eigmin(Hermitian(B))>=-16eps(Float64)*norm(B)
        end
        @test q.op.en==q.line.z==c.g.ε && q.op.wk==c.g.wᵏ && q.op.radii==c.g.κ
        for s in q.line.spaces
            faces = s.geometry.faces .* (1.e9*c.s.L₀_m)
            @test maximum(abs,faces[[1,4,7,10]]-[0.,3.,7.,10.])<=16eps(Float64)*10
            @test maximum(abs,faces[[4,7]]-ustrip.(u"nm",c.phys.interfaces))<=16eps(Float64)*10
        end
        # Прямые обращения в обеих рамах и с двумя знаками поля.
        if id in (:M1,:M5,:M10)
            a = LT.linked_modular_step(q,x;audit=false)
            b = LT.linked_modular_step(q,y;audit=false)
            @test b.data.G≈a.data.G rtol=2e-10
            @test b.data.L≈.5 .* a.data.L rtol=2e-10
            @test b.data.P≈a.data.P .+ .5 .* a.data.L rtol=2e-10
            @test b.profile≈.5 .* a.profile rtol=2e-10
            @test b.metrics.I≈.5*a.metrics.I rtol=2e-10
        end
        z = LT.linked_modular_fill_start(q,x;fraction=1.)
        for key in (:n,:p,:U)
            @test !Base.mightalias(x[key],z[key])
            @test reinterpret(UInt64,vec(x[key]))==reinterpret(UInt64,vec(z[key]))
        end
        @test z.mu===x.mu
        z.U[1] = y.n[1,1,1,1] = 100.
        y.p[1,1,1,1] = -1.
        @test isequal(x,saved)
    end
end

@testset "Выход за диапазон, неверная мера, знак, форма и бюджет памяти" begin
    c = fixture()
    q = problem(c,:M10,-4)
    x = sample(q)
    start = LT.linked_modular_fill_start
    for fraction in (0.,-0.,-.1,nextfloat(1.),NaN,Inf,-Inf)
        @test_throws ArgumentError start(q,x;fraction)
    end
    @test_throws ArgumentError start(problem(c,:M10,0),x)
    @test_throws ArgumentError start(q,(;x...,U=x.U[2:end]))
    @test_throws ArgumentError start(q,(;x...,mu=Inf))
    @test_throws ArgumentError start(q,(;x...,n=x.n[:,:,2:end,:]))
    @test_throws ArgumentError start(q,(;x...,p=permutedims(x.p,(1,2,4,3))))
    @test_throws ArgumentError start(q,(;x...,n=real.(x.n)))
    broken = deepcopy(x)
    broken.n[2,1,1,1] = 2.
    @test_throws ArgumentError start(q,broken)
    broken.n[1,2,1,1] = 2.
    @test_throws ArgumentError start(q,broken;fraction=1.)
    @test_throws ArgumentError start(q,(;x...,p=-x.p))
    @test_throws ArgumentError start(q,(;x...,n=fill(ComplexF64(NaN),size(x.n))))
    for axis in (:x,:widths,:wk,:radii,:en)
        op = deepcopy(q.op)
        getproperty(op,axis)[1] += .001
        @test_throws ArgumentError start((;q...,op),x)
    end
    line = deepcopy(q.line)
    last(line.spaces).geometry.faces[4] += .001
    @test_throws ArgumentError start((;q...,line),x)
    bytes = LT._modular_fill_start_bytes
    (;nz,ne,nk) = q.op
    extra = bytes(nz,ne,nk)
    @test extra==sizeof(x.n)+sizeof(x.p)+sizeof(x.U)
    @test_throws ArgumentError bytes(typemax(Int),ne,nk)
    required = q.storage.required_bytes+extra
    @test_throws ArgumentError start((;q...,max_bytes=required-1),x)
    y = start((;q...,max_bytes=required),x;fraction=.37)
    @test y.n==.37 .* x.n && y.p==x.p .+ (1-.37) .* x.n
    @test y.n+y.p≈x.n+x.p rtol=4eps(Float64)
end
end
