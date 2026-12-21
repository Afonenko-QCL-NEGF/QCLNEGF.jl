module LinkedPeriodicImpurity
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function device(;rotated=false,temper=200.,fraction=.8,qs=.2,qlo=.1)
    p = reference_parameters(;V_period=0u"mV",Ω₀=.045u"nm^3",ΔV_alloy=.6u"eV",
        Tᴸ=temper*u"K",f_ion=fraction,q_s=qs*u"nm^-1",qᴸᴼ_s=qlo*u"nm^-1")
    cells = [3,4,3,4,3,4]
    center = 22.65u"nm"
    if rotated
        # Начало периода переносим на вторую физическую грань.
        center -= first(p.layers).d
        cells = circshift(cells,-1)
        change = (;layers=circshift(p.layers,-1),interfaces=[0.,7.99,9.89,26.35].*u"nm")
        p = PhysicalParameters((get(change,k,getproperty(p,k)) for k in fieldnames(PhysicalParameters))...)
    end
    s = ScaleSystem(;L₀=8u"nm",E₀=.08u"eV")
    n = NumericalParameters(;N_z=sum(cells),N_b=2,P_basis=1,N_E=65,N_k=3,
        E_min=-4p.ħωᴸᴼ,E_max=4p.ħωᴸᴼ,spatial_layer_cells=cells,N_φ=16,N_qz=129,
        M_E=p.ħωᴸᴼ,k_max=.12u"nm^-1",qz_max=2u"nm^-1",η_seed=.5u"meV")
    g = build_grids(p,n,s)
    profiles = LT.linked_sheet_profiles(p,n,s,g,center)
    faces = [0.;cumsum(g.wˣ)]
    @test maximum(abs,faces[cumsum(cells).+1]-cumsum([ustrip(u"m",v.d)/s.L₀_m for v in p.layers]))<2e-14
    @test all(z->minimum(abs,faces .- ustrip(u"m",z)/s.L₀_m)<2e-14,p.interfaces)
    return (;p,n,s,g,profiles)
end

const donors = ScatteringOptions(;LO=false,acoustic=false,impurity=true,IFR=false,alloy=false)
const model = :periodic_debye
function kernel(t;channels=donors,kw...)
    (;p,n,s,g,profiles) = t
    return LT.linked_reference_kernels(p,s,g,profiles,Matrix{Float64}(I,n.N_z,n.N_z),channels;kw...).kernel
end

# Прямые размерные потенциалы на 81 периоде до перехода к единицам ядра.
function reference(t)
    (;p,g,s,profiles) = t
    ε = 8.8541878128e-12*p.ε_s
    e = 1.602176634e-19
    kT = 1.380649e-23*ustrip(u"K",p.Tᴸ)
    sheet = p.f_ion*ustrip(u"m^-2",p.N_dop²ᴰ)
    L = sum(ustrip(u"m",layer.d) for layer in p.layers)
    λ = sqrt((sheet/L)*e^2/(ε*kT))
    @test exp(-80λ*L)<1e-24
    positions = g.x .* s.L₀_m
    dose = g.wˣ .* profiles.Nᴰ ./ s.L₀_m^2
    sources = [(positions[i]+j*L,dose[i]) for i in findall(>(0),dose) for j in -40:40]
    function entry(a,b,q)
        x,y = positions[a],positions[b]
        Q = sqrt(λ^2+(q/s.L₀_m)^2)
        V(r) = e^2*exp(-Q*abs(r))/(2ε*Q)
        return sum(d*V(x-z)*V(y-z) for (z,d) in sources)/(s.E₀_J*s.L₀_m)^2
    end
    return λ*1e-9,entry
end

# Исходные переменные интеграла k dk, k′ dk′, dφ. Эта проверка не
# использует ни площади пересечения дисков, ни плотность по q.
function pair_integral(f,g,i,j)
    edges = [0.;(g.κ[1:end-1]+g.κ[2:end])/2;last(g.κ)].^2
    rule = LT.gauss_rule(20)
    square(k,t) = edges[k]+(edges[k+1]-edges[k])*(1+t)/2
    value = 0.
    for (a,wa) in zip(rule.nodes,rule.weights), (b,wb) in zip(rule.nodes,rule.weights)
        u,v = square(i,a),square(j,b)
        for r in 1:128
            q = sqrt(u+v-2sqrt(u*v)*cospi((r-.5)/128))
            value += wa*wb*f(q)/(4*128)
        end
    end
    return value
end

@testset "Сумма независимых доноров и сдвиг начала периода" begin
    t = device()
    u = device(;rotated=true)
    (;g,p) = t
    λ,entry = reference(t)
    @test LT.linked_impurity_debye_nm_inv(p)≈λ rtol=2e-15
    @test LT.linked_impurity_debye_nm_inv(device(;temper=50.).p)≈2λ
    @test LT.linked_impurity_debye_nm_inv(device(;fraction=.2).p)≈λ/2
    old = kernel(t)
    @test old.impurity_model===:single_2d && isnothing(old.impurity_debye_nm_inv)
    @test old.impurity_covariance==kernel(t;impurity_model=:single_2d).impurity_covariance
    moved = kernel(u)
    order = [4:21;1:3]
    a = diag(old.impurity_covariance[order,order,1,1])
    b = diag(moved.impurity_covariance[:,:,1,1])
    @test a≈b rtol=2e-14 # q=0 у исходной модели не различает положения доноров
    a = diag(old.impurity_covariance[order,order,1,3])
    b = diag(moved.impurity_covariance[:,:,1,3])
    @test norm(a-b)>.1norm(a)
    for radial in (:node,:cell_pair)
        build(x;kw...) = kernel(x;impurity_model=model,impurity_radial=radial,kw...)
        v = build(t)
        @test v.impurity_model===model && v.impurity_debye_nm_inv≈λ
        A = v.impurity_covariance
        B = build(u).impurity_covariance
        @test A==build(device(;qlo=.9,qs=.04)).impurity_covariance
        for j in 1:3, i in 1:j
            C = A[:,:,i,j]
            @test C==A[:,:,j,i] && issymmetric(C)
            @test eigmin(Symmetric(C)) >= -1e-13*norm(C)
            # Внутри блоков обе точки смещены на одинаковое число периодов.
            for block in (1:18,19:21)
                @test C[order[block],order[block]]≈B[block,block,i,j] rtol=2e-12
            end
            if radial===:node
                q = sqrt.(g.κ[i]^2+g.κ[j]^2 .- 2g.κ[i]*g.κ[j].*cos.(g.φ))
                direct = [sum(z->entry(x,y,z),q)/length(q) for x in axes(C,1),y in axes(C,2)]
                @test C≈direct rtol=2e-12
            end
        end
        if radial===:cell_pair
            for (x,y,i,j) in ((1,21,1,1),(17,17,1,2),(16,19,3,3))
                direct = pair_integral(q->entry(x,y,q),g,i,j)
                @test A[x,y,i,j]≈direct rtol=2e-10
            end
        end
    end
    off = ScatteringOptions(;LO=true,acoustic=false,impurity=false,IFR=false,alloy=false)
    @test_throws ArgumentError kernel(t;impurity_model=:other)
    @test_throws ArgumentError kernel(t;impurity_model=model,channels=off)
    @test_throws ArgumentError kernel(t;impurity_model=model,impurity_radial=:cell_pair,impurity_angular_order=24)
    @test_throws ArgumentError kernel((;t...,profiles=(;Nᴰ=.9 .* t.profiles.Nᴰ));impurity_model=model)
    @test_throws ArgumentError kernel((;t...,g=(;g.x,g.ε,g.φ,g.κ,g.wᵏ,wˣ=.99 .* g.wˣ));impurity_model=model)
end

@testset "Пять каналов, контрольная сборка и перенос меток" begin
    t = device()
    (;p,n,s,g,profiles) = t
    rank = 8
    geometry,_ = LT.linked_reference_geometry(p,n,s,g,profiles;local_rank=rank,projection_tolerance=.001)
    chain = LT.linked_bdd_chain(p,n,s,g,profiles,geometry;periods=3)
    geo = (;geometry...,local_frame=ComplexF64.(chain.frame))
    base = ScatteringOptions(;LO=true,acoustic=false,impurity=true,IFR=true,alloy=true)
    options = (;nangle=8,order=8,phase_limit=6.,rtol=1.e-4,atol=1.e-12,max_depth=3,cutoff=9u"meV")
    plan(;kw...) = LT.linked_bdd_quadrature_plan(p,s,g,base;rank,options...,kw...)
    assemble(a) = LT.linked_bdd_quadrature(p,s,g,profiles,geo,base,a)
    axis(radial;kw...) = LT.linked_bdd_axes(p,s,g;grid=:standard,options.cutoff,options.order,
        options.nangle,options.phase_limit,vertex=:cell,longitudinal=:axis,impurity=radial,
        periods=3,stride=1,kw...).impurity
    λ = LT.linked_impurity_debye_nm_inv(p)
    legacy = plan()
    @test legacy==plan(impurity_model=:single_2d)
    @test !haskey(legacy.options,:impurity_model) && !haskey(legacy.axes,:impurity_debye_nm_inv)
    @test axis(:node)==(;method=:node,order=nothing)
    @test_throws ArgumentError plan(impurity_model=:other)
    @test_throws ArgumentError axis(:node;impurity_model=:other)
    @test_throws ArgumentError assemble((;legacy...,options=(;legacy.options...,impurity_model=model)))
    raw = kernel(t)
    # Парную меру нужно пересобирать и для одиночного листа.
    # Проверим случай без LA, чтобы не пройти по чужому запрету.
    anchor0 = zeros(ComplexF64,rank,rank,n.N_k,5)
    for radial in (:node,:cell_pair)
        v0 = LT.linked_reference_kernels(p,s,g,profiles,geo.local_frame,donors;
            impurity_radial=radial).kernel
        @test v0.impurity_model===:single_2d && v0.impurity_radial===radial
        current0 = LT.linked_reference_problem(geo,p,s,g,v0,anchor0)
        @test LT.restrict_linked_radial(current0,g.κ,copy(g.κ))===current0
        @test isnothing(LT._check_impurity_transfer(v0,v0))
        ends = g.κ[[1,end]]
        if radial===:node
            sub = LT.restrict_linked_radial(current0,g.κ,ends)
            @test sub.v.impurity_covariance==v0.impurity_covariance[:,:,[1,end],[1,end]]
            @test isnothing(LT._check_impurity_transfer(v0,raw))
        else
            @test_throws ArgumentError LT.restrict_linked_radial(current0,g.κ,ends)
            @test_throws ArgumentError LT._check_impurity_transfer(v0,raw)
            @test_throws ArgumentError LT._check_impurity_transfer(raw,v0)
        end
    end
    for radial in (:node,:cell_pair)
        node = radial===:node
        opts = (;impurity_radial=radial,impurity_model=model,ifr_vertex=:local_product)
        a = plan(;opts...,impurity_order=node ? 4 : 24)
        @test a.options.impurity_model===model && a.axes.impurity_debye_nm_inv==λ
        @test a.required_bytes>plan(impurity_radial=radial,ifr_vertex=:local_product).required_bytes
        @test axis(radial;impurity_model=model).debye_nm_inv==λ
        @test axis(radial;impurity_model=model).model===model
        @test_throws ArgumentError assemble((;a...,axes=(;a.axes...,impurity_debye_nm_inv=nextfloat(λ))))
        out = assemble(a)
        v = out.kernel
        @test out.accepted && out.report.matsubara.passed
        @test out.report.axes.impurity.model===model && out.report.axes.impurity.debye_nm_inv==λ
        @test out.report.matsubara.relative.impurity<1e-12
        @test v===out.thermal.problem.v && !isnothing(v.la) && !isnothing(v.interface_products)
        @test v.impurity_model===model && v.impurity_debye_nm_inv==λ && v.impurity_radial===radial
        order = out.report.applied.impurity
        if node
            @test order>4 && out.report.impurity.alternate.passed
        end
        rule = node ? (;impurity_angular_order=order) : (;impurity_pair_order=order)
        ref = LT.linked_reference_kernels(p,s,g,profiles,geo.local_frame,base;opts...,rule...).kernel
        @test ref.impurity_covariance==v.impurity_covariance
        state = LT._mark_ifr_vertex((;),v)
        @test state==(;ifr_vertex=:local_product,impurity_model=model,impurity_debye_nm_inv=λ)
        @test LT._check_ifr_vertex(state,v)
        @test_throws ArgumentError LT._check_ifr_vertex((;ifr_vertex=:local_product),v)
        @test_throws ArgumentError LT._check_ifr_vertex((;state...,impurity_debye_nm_inv=nextfloat(λ)),v)
        @test_throws ArgumentError LT._check_ifr_vertex((;state...,impurity_model=:single_2d),v)
        @test_throws ArgumentError LT._check_ifr_vertex((;impurity_model=model,impurity_debye_nm_inv=λ),raw)
        @test_throws ArgumentError LT._check_impurity_transfer(v,raw)
        anchor = zeros(ComplexF64,rank,rank,n.N_k,5)
        current = LT.linked_reference_problem(geo,p,s,g,ref,anchor)
        @test_throws ArgumentError LT.linked_reference_problem(geo,device(;temper=50.).p,s,g,ref,anchor)
        subset() = LT.restrict_linked_radial(current,g.κ,g.κ[[1,end]])
        if node
            @test subset().v.impurity_debye_nm_inv==λ
        else
            @test_throws ArgumentError subset()
        end
    end
end
end
