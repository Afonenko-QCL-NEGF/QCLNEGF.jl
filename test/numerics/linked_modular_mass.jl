module LinkedModularMassTests
using Test, LinearAlgebra, Unitful, QCLNEGF
import QCLNEGF.LinkedTransport as LT

function fixture()
    phys = reference_parameters(;V_period=0u"mV",Tᴸ=140u"K",Tᴸᴼ=140u"K")
    s = ScaleSystem()
    n = NumericalParameters(;N_z=17,N_b=2,P_basis=1,N_k=2,N_E=21,N_φ=8,N_qz=13,
        spatial_layer_cells=[2,4,2,4,2,3],E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",
        k_max=.2u"nm^-1",qz_max=4u"nm^-1",η_seed=0.5u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,3,7,9,13,15,18]]-[0.,3.26,11.25,13.15,21.55,24.45,29.61])<=16eps(Float64)*30
    @test maximum(abs,faces[[1,3,7,9]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*30
    profiles = LT.linked_sheet_profiles(phys,n,s,g,22.7u"nm")
    return (;phys,n,s,g,profiles)
end

function problem(c,representation,backend;shift=0)
    model = LT.linked_modular_model(:E0;representation)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,model;
        shift,periods=3,backend,workers=1,max_bytes=2^27,phases=17,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

# Γⱼ(k) умножает единицу во всех физических ячейках и периодах.
# За окном у каждой собственной энергии конечного H ровно два полюса.
# Их отдаляем от краёв выбором масштаба Γ и считаем отдельно по вычетам.
function state(q)
    (;nz,ne,nk) = q.op
    U = collect(range(-.014,.018;length=nz))
    hmax = maximum(k->opnorm(LT._modular_open_hamiltonian(only(q.line.spaces),k,U,0.),Inf),1:nk)
    W = [2π*hmax*(.8+.022eindex+.12k+.1sin(.7eindex+.21k)) for eindex in 1:ne,k in 1:nk]
    x = LT.linked_modular_seed(q;width=1.,potential=U)
    @views for k in 1:nk, j in 1:ne
        x.n[:,:,j,k] .*= W[j,k]
        x.p[:,:,j,k] .*= W[j,k]
    end
    return x,W
end

function residue(level,W,lo,h,a,b)
    Σ(z) = sum(W[j]*log1p(h/(z-lo-j*h)) for j in eachindex(W))/(2π)
    for _ in 1:64
        z = (a+b)/2
        if z-level<Σ(z)
            a = z
        else
            b = z
        end
    end
    z = (a+b)/2
    return inv(1+sum(W[j]*h/((z-lo-j*h)*(z-lo-(j-1)*h)) for j in eachindex(W))/(2π))
end

function exact(q,x,W,k,bound)
    space = only(q.line.spaces)
    H = LT.linked_modular_hamiltonian(space,k,x.U,0.)
    values,V = eigen(Hermitian(H))
    B = space.W[space.nz+1:2space.nz,:]*V
    h = q.op.step
    lo,hi = first(q.op.en)-h/2,last(q.op.en)+h/2
    mass(a,b) = B*Diagonal([residue(v,W[:,k],lo,h,a,b) for v in values])*B'
    return (;projector=B*B',left=mass(-bound,lo),right=mass(hi,bound))
end

@testset "Нулевая цепь и независимые матричные вычеты по обе стороны окна" begin
    c = fixture()
    for rep in (:bdd_coordinates,:wannier_5)
        q = problem(c,rep,:band)
        direct = problem(c,rep,:direct)
        x,W = state(q)
        r = LT.linked_modular_step(q,x)
        rd = LT.linked_modular_step(direct,x)
        a = LT.linked_modular_mass(q,r)
        orders = (;inside=18,outside=20,bound=a.metrics.bound)
        b = LT.linked_modular_mass(q,r;orders...)
        d = LT.linked_modular_mass(direct,rd;orders...)
        @test b.metrics.bound>b.metrics.radius
        @test b.metrics.required_bytes<=q.max_bytes
        @test b.metrics.points>a.metrics.points
        @test b.metrics.mismatch<1e-10
        @test b.metrics.dyson<1e-10
        @test b.metrics.closure<1e-8
        @test b.metrics.minimum_psd>=-1e-10
        @test b.metrics.window ≈ r.metrics.window atol=1e-13
        @test b.metrics.node_inner>1e-9
        @test b.metrics.spectral ≈ b.metrics.node_inner atol=1e-8
        @test b.metrics.window>b.metrics.spectral
        @test size(b.projector)==(q.op.nz,q.op.nz)
        @test length(b.by_ring)==q.op.nk
        for key in (:node,:inner,:left,:right,:projector)
            @test getproperty(b,key) ≈ getproperty(d,key) rtol=2e-10 atol=2e-11
        end
        for k in 1:q.op.nk
            ref = exact(direct,x,W,k,b.metrics.bound)
            @test b.projector ≈ ref.projector atol=2e-11
            @test b.left[:,:,k] ≈ ref.left atol=1e-8
            @test b.right[:,:,k] ≈ ref.right atol=1e-8
            @test b.inner[:,:,k] ≈ ref.projector-ref.left-ref.right atol=1e-8
            @test b.by_ring[k].k==k
            @test b.by_ring[k].left_trace>0 && b.by_ring[k].right_trace>0
            @test b.by_ring[k].node_inner ≈ norm(b.node[:,:,k]-b.inner[:,:,k])/norm(b.projector)
            @test b.by_ring[k].window ≈ r.window.by_ring[k] atol=1e-13
        end
        rep===:wannier_5 && @test norm(b.projector-I)>1
        # Подмена измеренной резольвенты на одном узле меняет только
        # квадратуру по центрам и сверку, все три контура неизменны.
        G = copy(r.data.G)
        G[1,1,1,1] += .2im
        broken = (;r...,data=(;r.data...,G))
        bad = LT.linked_modular_mass(q,broken)
        @test bad.metrics.mismatch>1e-6
        @test !isapprox(bad.node,a.node)
        @test bad.inner ≈ a.inner && bad.left ≈ a.left && bad.right ≈ a.right
        @test_throws ArgumentError LT.linked_modular_mass(q,r;bound=a.metrics.radius)
        @test_throws ArgumentError LT.linked_modular_mass(q,r;bound=Inf)
        @test_throws ArgumentError LT.linked_modular_mass(q,r;inside=1)
        @test_throws ArgumentError LT.linked_modular_mass(q,r;outside=129)
        @test_throws ArgumentError LT.linked_modular_mass((;q...,max_bytes=a.metrics.required_bytes-1),r)
        @test_throws ArgumentError LT.linked_modular_mass(problem(c,rep,:band;shift=-1),r)
        @test_throws ArgumentError LT.linked_modular_mass(q,(;r...,metrics=(;)))
        badn = copy(x.n)
        badn[1,1,1,1] = -1.
        @test_throws ArgumentError LT.linked_modular_mass(q,(;r...,used=(;x...,n=badn)))
        badn[1,2,1,1] = 1im
        @test_throws ArgumentError LT.linked_modular_mass(q,(;r...,used=(;x...,n=badn)))
    end
end

@testset "Коши для комплексной недиагональной ширины" begin
    x = .12+.21im
    op = (;nz=2,ne=3)
    n = reshape(ComplexF64[1 im; -im 2],2,2,1,1) .* reshape([1.,2.,.25],1,1,3,1)
    p = reshape(ComplexF64[2 1; 1 1],2,2,1,1) .* reshape([.1,.4,.7],1,1,3,1)
    model = LT._modular_mass_model(op,(;n,p),1)
    sigma = LT._field_band_sigma(model,[x])
    reference = sum((n[:,:,j,1]+p[:,:,j,1])*log((x-j+1)/(x-j)) for j in 1:3)/(2π)
    @test sigma[:,:,1] ≈ reference rtol=2e-14
end
end
