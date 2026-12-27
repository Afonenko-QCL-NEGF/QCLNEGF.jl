module LinkedModularRadialLineTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function fixture()
    (;phys,s) = joint_grid()
    # Поперечные массы зависят от слоя. Одна скалярная поправка к E
    # не может представить сдвиг всей диагонали H(t).
    barrier = Layer(;d=3u"nm",material=:AlGaAs,x_Al=.01,Eᶜ=.011u"eV",
        mᶻᵣ=.067,m_parallelᵣ=.091,εᵣ=12.9)
    layers = [barrier,phys.layers[2],barrier]
    p = PhysicalParameters((k===:layers ? layers : getproperty(phys,k)
        for k in fieldnames(PhysicalParameters))...)
    n = NumericalParameters(;N_z=9,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[3,3,3],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=3,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(p,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,4,7,10]]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[[4,7]]-ustrip.(u"nm",p.interfaces))<=16eps(Float64)*10
    profiles = build_profiles(p,n,s,g)
    geo,_ = LT.linked_reference_geometry(p,n,s,g,profiles;
        local_rank=n.N_z,projection_tolerance=1e-12,coordinates=true)
    chain = LT.linked_bdd_chain(p,n,s,g,profiles,geo;periods=3)
    @test length(unique(chain.radial.slope))==2
    return (;p,n,s,g,profiles,chain)
end

function problem(c,representation,shift,backend)
    model = LT.linked_modular_model(:E0;representation)
    return LT.linked_modular_problem(c.p,c.n,c.s,c.g,c.profiles,model;
        shift,periods=3,workers=1,max_bytes=2^27,phases=17,backend,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function sources(q)
    (;nz,ne,nk) = q.op
    U = collect(range(-.014,.018;length=nz))
    x = LT.linked_modular_seed(q;width=.09,mu=.031,potential=U)
    for k in 1:nk,e in 1:ne
        a = [.013cis(.15*e+.71j*k) for j in 1:nz]
        b = [.009cis(.23*e*j+.41k) for j in 1:nz]
        x.n[:,:,e,k] .+= a*a'
        x.p[:,:,e,k] .+= b*b'
    end
    S = LT.linked_modular_sigma(x.n,x.p;pad=q.pad)
    return (U,S,x.n,x.p)
end

function unchanged(line,source)
    @test keys(line)==keys(source)
    @test all(k->k===:spaces || line[k]===source[k],keys(line))
    diagonal = first(line.spaces).geometry.diagonal
    @test length(line.spaces)==length(source.spaces)
    for (s,r) in zip(line.spaces,source.spaces)
        # Тождественность ссылок проверяет сохранение W либо пары
        # kernel и metric, а также всех связей и торцевых добавок.
        @test all(k->k===:geometry || s[k]===r[k],keys(r))
        @test all(k->k===:diagonal || s.geometry[k]===r.geometry[k],keys(r.geometry))
        @test s.geometry.diagonal===diagonal
        @test !Base.mightalias(diagonal,r.geometry.diagonal)
    end
    return diagonal
end

@testset "Одна новая радиальная диагональ для всех энергетических классов" begin
    c = fixture()
    f = c.chain.radial.faces
    nodes = f[1:end-1] .+ [.21,.66,.42].*diff(f)
    # Независимая пересборка из радиусов √t с теми же физическими
    # связями, новым QR Ванье и прямой инверсией полной матрицы.
    resampled = LT.linked_bdd_resample(c.chain,c.g.κ,c.g.wᵏ;nodes=sqrt.(nodes),faces=f)
    for (rep,modes) in ((:bdd_coordinates,0),(:wannier_5,5),(:wannier_8,8)),
            shift in (-4,0,4)
        band = problem(c,rep,shift,:band)
        direct = problem(c,rep,shift,:direct)
        @test band.radial==direct.radial==c.chain.radial
        @test band.line.counts==(shift==0 ? [1] : [5,6])
        refline = LT.linked_modular_line(resampled,c.g.ε,band.op.step,shift;
            modes,periods=3,phases=17,backend=:direct,max_bytes=band.max_bytes)
        args = sources(band)
        saved = deepcopy((args,nodes))
        ref = LT.linked_modular_green(refline,args...;balance=true)
        for q in (band,direct)
            original = deepcopy((q.radial,q.line,q.op.radii,q.op.wk))
            centre = LT._modular_radial_line(q,q.op.radii.^2)
            @test isequal(centre,q.line)
            unchanged(centre,q.line)
            base = LT.linked_modular_green(q.line,args...;balance=true)
            @test isequal(base,LT.linked_modular_green(centre,args...;balance=true))
            line = LT._modular_radial_line(q,nodes)
            D = unchanged(line,q.line)
            @test D==q.radial.base .+ q.radial.slope .* transpose(nodes)
            @test D ≈ resampled.diagonal rtol=64eps(Float64)
            result = LT.linked_modular_green(line,args...;balance=true)
            @test norm(result.G-base.G)>1e-5
            @test maximum(result.residual)<1e-9
            for key in (:G,:L,:P,:face_current,:collision,:excluded,:continuity)
                @test result[key] ≈ ref[key] atol=2e-10 rtol=2e-9
            end
            @test isequal((q.radial,q.line,q.op.radii,q.op.wk),original)
            @test isequal((args,nodes),saved)
        end
    end
end

@testset "Грани колец, сохранение исходного округления и отрицательные входы" begin
    c = fixture()
    q = problem(c,:bdd_coordinates,-4,:band)
    (;nz,nk,radii,wk) = q.op
    (;faces) = q.radial
    line = LT._modular_radial_line
    diagonal(y) = first(y.spaces).geometry.diagonal
    t = faces[1:end-1] .+ .36 .* diff(faces)
    # Измерения на общей грани с разных сторон сохраняют два
    # независимых столбца источников с тождественным H.
    boundary = [faces[2],faces[2],last(faces)]
    A = diagonal(line(q,boundary))
    @test A[:,1]==A[:,2]
    @test A[:,3] ≈ q.radial.base+last(faces)*q.radial.slope rtol=64eps(Float64)
    previous = LT._field_annular_rule(c.chain,radii,wk,3)
    for (x,block) in zip(previous.nodes,previous.blocks)
        @test diagonal(line(q,x)) ≈ block.diagonal rtol=64eps(Float64)
    end
    # Явная разница в последнем бите моделирует разный порядок
    # умножений в БДД. Сохраняем совпавший столбец и в смешанной фазе.
    clone = deepcopy(q.line)
    canonical = q.radial.base[1]+q.radial.slope[1]*radii[2]^2
    for s in clone.spaces
        s.geometry.diagonal[1,2] = nextfloat(canonical)
    end
    mixed = copy(t)
    mixed[2] = radii[2]^2
    B = diagonal(line((;q...,line=clone),mixed))
    @test B[1,2]===nextfloat(canonical)
    @test B[:,2]==diagonal(clone)[:,2]
    @test B[:,1]!=diagonal(clone)[:,1]

    limit = q.storage.required_bytes+8nz*nk
    @test diagonal(line((;q...,max_bytes=limit),t))==diagonal(line(q,t))
    @test_throws ArgumentError line((;q...,max_bytes=limit-1),t)
    @test_throws DimensionMismatch line(q,t[2:end])
    @test_throws DimensionMismatch line(q,[t;last(t)])
    for val in (-1.,Inf,NaN,nextfloat(faces[2]))
        bad = copy(t)
        bad[1] = val
        @test_throws ArgumentError line(q,bad)
    end
    @test_throws ArgumentError line(q,reverse(t))
    @test_throws ArgumentError line((;q...,line=line(q,t)),t)
    for name in (:base,:slope,:faces,:nodes,:weights)
        r = deepcopy(q.radial)
        r[name][2] += .01
        @test_throws ArgumentError line((;q...,radial=r),t)
    end
    bad = deepcopy(q.line)
    last(bad.spaces).geometry.diagonal[2,1] += .25
    @test_throws ArgumentError line((;q...,line=bad),t)
end
end
