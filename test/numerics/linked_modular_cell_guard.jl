module LinkedModularCellGuardTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture(cells=[1,1,1])
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=sum(cells),N_b=3,P_basis=1,N_E=21,spatial_layer_cells=cells,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    idx = 1 .+ [0;cumsum(cells)]
    @test maximum(abs,faces[idx]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[idx[2:3]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    profiles = build_profiles(phys,n,s,g)
    return (;phys,n,s,g,profiles)
end

function problem(c,shift;id=:E0,backend=:band,dispersion=:causal,workers=1)
    model = id===:E0 ? LT.linked_modular_model(:E0;representation=:bdd_coordinates) :
        LT.linked_modular_model(id)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,model;
        shift,periods=3,backend,dispersion,workers,max_bytes=2^27,phases=17,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function source(q;full=false)
    (;nz,ne,nk) = q.op
    U = collect(range(-.0137,.0173;length=nz))
    x = LT.linked_modular_seed(q;width=.075,mu=.012,potential=U)
    for k in 1:nk,j in 1:ne
        x.n[:,:,j,k] .*= 1+.08sin(.21j+.7k)
        x.p[:,:,j,k] .*= 1+.09cos(.16j-.4k)
        if full
            v = [.025cis(.31i+.27j)+.01k for i in 1:nz]
            w = [.043cis(-.13i+.08j)+.006im*k for i in 1:nz]
            x.n[:,:,j,k] .+= v*v'
            x.p[:,:,j,k] .+= w*w'
        end
    end
    return x
end

@testset "Комплексный логарифм на обеих дугах и до внешних торцов" begin
    nz,ne,nk = 3,7,2
    n = zeros(ComplexF64,nz,nz,ne,nk)
    p = similar(n)
    for k in 1:nk,j in 1:ne
        u = [cis(.71j)+k,.3im,.6sin(k+j)]
        v = [.17im*j,-.73,cis(.27k)]
        n[:,:,j,k] .= .02I+u*u'
        p[:,:,j,k] .= .07I+v*v'
    end
    for pad in (0,3,11)
        layout = LT._modular_cell_guard_layout(nz,ne,nk,pad,2,8)
        f = LT._modular_cell_guard_fft((;n,p),layout)
        @test !f.diagonal
        a = .13+.067im
        LT._modular_cell_guard_kernel!(f,a)
        for u in (a,1-conj(a))
            u==a || (f.kernel .= .-conj.(f.kernel))
            S = reshape(LT._modular_cell_guard_sigma!(f),nz,nz,ne+2pad,nk)
            for k in 1:nk,e in 1-pad:ne+pad
                exact = sum((log((e-j)+u)-log((e-j-1)+u)) .*
                    (n[:,:,j,k]+p[:,:,j,k]) for j in 1:ne)/(2π)
                @test S[:,:,e+pad,k] ≈ exact atol=2e-12 rtol=2e-12
                @test imag(S[1,1,e+pad,k])<0
            end
        end
    end
end

# Для постоянной ширины Γ=γI одно и то же скалярное продолжение
# действует на все собственные состояния. Интеграл на вещественных
# узлах позволяет воспроизвести согласие двух пропусков узкого пика.
function real_nodes(op,values,modes,γ,e,order)
    (;en,step) = op
    rule = LT.gauss_rule(order)
    lo,hi = first(en)-step/2,last(en)+step/2
    A = zeros(size(modes,1),size(modes,1))
    for (node,weight) in zip(rule.nodes,rule.weights)
        E = en[e]+node*step/2
        R = γ/(2π)*log((E-lo)/(hi-E))
        density = γ ./ ((E-R .- values).^2 .+ (γ/2)^2)
        A .+= (weight*step/(4π)) .* (modes*Diagonal(density)*modes')
    end
    return A
end

@testset "Внутренний полюс при Γ=0 и пропуск узкого пика двумя правилами" begin
    q = problem(fixture(),0)
    (;nz,ne,en,step) = q.op
    H = LT._modular_open_hamiltonian(only(q.line.spaces),1,zeros(nz),0.)
    values,V = eigen(H)
    e = cld(ne,2)
    U = fill(en[e]+.193step-first(values),nz)
    values .+= first(U)
    @test count(t->abs(t-en[e])<step/2,values)==1
    modes = V[nz+1:2nz,:]
    residue = modes[:,1]*modes[:,1]'
    @test norm(residue)>.05
    γ = step*1e-10
    x = LT.linked_modular_seed(q;width=γ,potential=U,mu=.012)
    zero_width = (;x...,n=zero(x.n),p=zero(x.p))
    for trial in (zero_width,x)
        g = LT.linked_modular_cell_guard(q,trial;order=40)
        @test g.mass[:,:,e,1] ≈ residue atol=1e-8
        @test norm(g.mass[:,:,e,1]-g.mass[:,:,e,2])>.01
        @test g.dyson<1e-9
    end
    a,b = (real_nodes(q.op,values,modes,γ,e,n) for n in (4,8))
    @test norm(a-b)<1e-7
    @test max(norm(a),norm(b))<1e-7
    @test norm(b-residue)>.05
end

# Независимое разложение открытой БДД без Γ. Для каждого физического
# центра заново восстанавливаем стенки и положение в цепи. При таком
# выборе начала отсчёта измерение всегда относится к периоду m=0.
function cell_eigenprojector(q,U,e,k)
    (;nz,ne,en,step) = q.op
    (;h,shift,voltage) = q.line
    g = first(q.line.spaces).geometry
    a = b = 0
    if !iszero(shift)
        while 1<=e-(a+1)*shift<=ne
            a += 1
        end
        while 1<=e+(b+1)*shift<=ne
            b += 1
        end
    end
    offsets = -a-h:b+h
    diagonal = [g.diagonal[i,k]+U[i]+voltage*(.5-g.x[i]-r) for r in offsets for i in 1:nz]
    diagonal[1] += g.left
    diagonal[end] += g.right
    links = repeat([g.links;g.hop],length(offsets))
    f = eigen(SymTridiagonal(diagonal,links[1:end-1]))
    selected = findall(t->abs(t-en[e])<step/2,f.values)
    B = f.vectors[(a+h)*nz+1:(a+h+1)*nz,selected]
    return B*B'
end

@testset "Каждый блок БДД по собственным состояниям на реальных общих торцах" begin
    c = fixture()
    for shift in (-4,-1,0,1,4)
        q = problem(c,shift;workers=2)
        x = source(q)
        fill!(x.n,0.)
        fill!(x.p,0.)
        g = LT.linked_modular_cell_guard(q,x;order=72)
        for k in 1:q.op.nk,e in 1:q.op.ne
            ref = cell_eigenprojector(q,x.U,e,k)
            @test g.mass[:,:,e,k] ≈ ref atol=1e-7
        end
    end
end

@testset "Сумма по ячейкам и прежний интеграл на окне при том же входе" begin
    c = fixture()
    for shift in (-4,0,4)
        q = problem(c,shift)
        r = LT.linked_modular_step(q,source(q;full=!iszero(shift)))
        g = LT.linked_modular_cell_guard(q,r.used;order=40)
        ref = iszero(shift) ? LT.linked_modular_mass(q,r;inside=48,outside=20) :
            LT.linked_modular_field_mass(q,r;inside=48,outside=20,continuation=:direct,reference=false)
        (;nz,ne,nk) = q.op
        @test g.mass isa Array{ComplexF64,4} && size(g.mass)==(nz,nz,ne,nk)
        @test all(ishermitian,eachslice(g.mass;dims=(3,4)))
        @test dropdims(sum(g.mass;dims=3);dims=3) ≈ ref.inner atol=2e-7 rtol=2e-7
        @test g.order==40 && g.points==80 && g.dyson<1e-9
        extra = LT._modular_cell_guard_bytes(nz,ne,nk,q.pad,q.workers,g.order)
        @test g.required_bytes==q.storage.required_bytes+extra<=q.max_bytes
    end
end

@testset "Полное обращение и полоса, физические блоки БДД, W5, W8" begin
    c = fixture([3,3,3])
    for (j,id) in enumerate((:E0,:M1,:M2,:M3,:M4,:M5,:M6,:M7,:M8,:M9,:M10))
        shift = (-4,4,0)[mod1(j,3)]
        q = problem(c,shift;id,workers=2)
        direct = problem(c,shift;id,backend=:direct)
        x = source(q;full=(id in (:M1,:M9,:M10)))
        a = LT.linked_modular_cell_guard(q,x;order=3)
        b = LT.linked_modular_cell_guard(direct,x;order=3)
        @test a.mass ≈ b.mass atol=2e-10 rtol=2e-9
        @test max(a.dyson,b.dyson)<1e-9
        @test norm(a.mass[:,:,1:end,1]-a.mass[:,:,1:end,2])>1e-5
    end
end

@testset "Вырожденные и изменённые входы, защита бюджета" begin
    q = problem(fixture(),-4)
    x = source(q)
    guard = LT.linked_modular_cell_guard
    extra = LT._modular_cell_guard_bytes(q.op.nz,q.op.ne,q.op.nk,q.pad,q.workers,8)
    @test_throws ArgumentError guard((;q...,max_bytes=q.storage.required_bytes+extra-1),x)
    @test_throws ArgumentError guard((;q...,pad=q.pad-1),x)
    @test_throws ArgumentError guard((;q...,dispersion=:truncated),x)
    @test_throws ArgumentError guard((;q...,line=(;q.line...,margin=1)),x)
    @test_throws ArgumentError guard((;q...,line=(;q.line...,voltage=-q.line.voltage)),x)
    @test_throws ArgumentError guard(q,x;order=1)
    @test_throws ArgumentError guard(q,x;order=129)
    @test_throws ArgumentError guard(q,(;x...,U=x.U[1:end-1]))
    @test_throws ArgumentError guard(q,(;x...,mu=Inf))
    @test_throws ArgumentError guard(q,(;x...,n=x.n[:,:,2:end,:]))
    @test_throws ArgumentError LT._modular_cell_guard_bytes(typemax(Int),2,2,0,1,8)
    bad = copy(x.n)
    bad[1,1,1,1] = -1.
    @test_throws ArgumentError guard(q,(;x...,n=bad))
    bad[1,1,1,1] = im
    @test_throws ArgumentError guard(q,(;x...,n=bad))
    bad[1,1,1,1] = NaN
    @test_throws ArgumentError guard(q,(;x...,n=bad))
end
end
