module LinkedModularFieldMassTests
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

function problem(c,shift;backend=:band,representation=:bdd_coordinates,dispersion=:causal)
    model = LT.linked_modular_model(:E0;representation)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,model;
        shift,periods=3,backend,dispersion,workers=1,max_bytes=2^27,phases=9,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function source(q;lossless=false)
    (;nz,ne,nk) = q.op
    U = collect(range(-.0137,.0173;length=nz))
    x = LT.linked_modular_seed(q;width=.075,mu=.012,potential=U)
    if lossless
        fill!(x.n,0.)
        fill!(x.p,0.)
    else
        for k in 1:nk,j in 1:ne
            v = [.025cis(.31i+.27j)+.01k for i in 1:nz]
            w = [.043cis(-.13i+.08j)+.006im*k for i in 1:nz]
            x.n[:,:,j,k] .+= v*v'
            x.p[:,:,j,k] .+= w*w'
        end
    end
    return x
end

# При Γ=0 матричная масса каждого интервала известна по собственным
# векторам открытой цепи. Для независимого контроля начинаем с отдельной
# энергетической ячейки и явно строим её список периодов с обеих сторон.
function independent(q,U,k)
    (;op,line) = q
    (;nz,ne,en,step) = op
    (;shift,voltage,h) = line
    g = first(line.spaces).geometry
    function spectrum(count)
        m = -fld(count,2)-h:cld(count,2)-1+h
        d = [g.diagonal[i,k]+U[i]+voltage*(.5-g.x[i]-r) for r in m for i in 1:nz]
        d[1] += g.left
        d[end] += g.right
        links = repeat([g.links;g.hop],length(m))
        return eigen(SymTridiagonal(d,links[1:end-1]))
    end
    function mass(f,row,lo,hi)
        selected = findall(t->lo<t<hi,f.values)
        B = f.vectors[(row-1)*nz+1:row*nz,selected]
        return B*B'
    end
    full = zeros(Float64,nz,nz)
    for e in 1:ne
        # Влево по координате электронная энергия меняется на −V.
        a = b = 0
        while 1<=e-(a+1)*shift<=ne
            a += 1
        end
        while 1<=e+(b+1)*shift<=ne
            b += 1
        end
        count = a+b+1
        origin = e-(a-fld(count,2))*shift
        f = spectrum(count)
        full .+= mass(f,h+1+a,en[origin]-step/2,en[origin]+step/2)
    end
    fixed = spectrum(1)
    lo,hi = first(en)-step/2,last(en)+step/2
    return (;full,inner=mass(fixed,h+1,lo,hi),left=mass(fixed,h+1,-Inf,lo),
        right=mass(fixed,h+1,hi,Inf))
end

@testset "Подвижные торцы и фиксированная опора по собственным состояниям" begin
    c = fixture()
    for shift in (-4,4)
        q = problem(c,shift)
        x = source(q;lossless=true)
        r = LT.linked_modular_step(q,x)
        a = LT.linked_modular_field_mass(q,r;inside=56,outside=56,continuation=:direct)
        @test !a.metrics.full_sum_rule && a.metrics.reference.enabled
        @test a.metrics.reference.periods==3
        @test a.metrics.reference.bound>a.metrics.reference.radius
        @test isone(a.projector) && isone(a.reference.projector)
        @test [b.count for b in a.bands]==[6,5]
        @test [(b.first,b.last) for b in a.bands]==[(1,1),(2,4)]
        @test [b.periods for b in a.bands]==[8,7]
        @test a.bands[1].origin==(shift>0 ? 13 : 9)
        @test a.bands[2].origin==10
        @test a.metrics.mismatch<1e-10
        @test a.metrics.reference.closure<1e-7
        @test a.metrics.node_inner>1e-3
        @test a.metrics.reference.inner_difference>1e-5
        for k in 1:q.op.nk
            ref = independent(q,x.U,k)
            @test a.inner[:,:,k] ≈ ref.full atol=1e-7
            @test a.reference.inner[:,:,k] ≈ ref.inner atol=1e-7
            @test a.reference.left[:,:,k] ≈ ref.left atol=1e-7
            @test a.reference.right[:,:,k] ≈ ref.right atol=1e-7
            @test a.by_ring[k].reference.inner_difference ≈ norm(ref.full-ref.inner)/sqrt(q.op.nz) atol=1e-7
            @test a.by_ring[k].piece_error+1e-13>=a.by_ring[k].node_inner
        end
    end
end

@testset "Комплексная ширина, знаки сдвига, БДД и W5" begin
    for (c,rep,shift) in ((fixture(),:bdd_coordinates,-4),(fixture(),:bdd_coordinates,4),
            (fixture([3,3,3]),:wannier_5,-7))
        q = problem(c,shift;representation=rep)
        d = problem(c,shift;representation=rep,backend=:direct)
        x = source(q)
        r = LT.linked_modular_step(q,x)
        rd = LT.linked_modular_step(d,x)
        args = (;inside=8,outside=9)
        a = LT.linked_modular_field_mass(q,r;args...,continuation=:fft)
        b = LT.linked_modular_field_mass(d,rd;args...,continuation=:direct)
        @test a.metrics.required_bytes<=q.max_bytes
        @test a.metrics.window ≈ r.metrics.window atol=2e-12
        @test all(s->s.method=="fft",a.bands) && all(s->s.method=="direct",b.bands)
        @test a.metrics.sigma_error<1e-10 && a.metrics.mismatch<1e-9
        @test a.metrics.dyson<1e-10 && a.metrics.reference.dyson<1e-10
        @test a.inner ≈ b.inner rtol=2e-9 atol=2e-11
        @test a.node ≈ b.node rtol=2e-9 atol=2e-11
        @test a.reference.inner ≈ b.reference.inner rtol=2e-9 atol=2e-11
        @test a.reference.left ≈ b.reference.left rtol=2e-9 atol=2e-11
        @test a.reference.right ≈ b.reference.right rtol=2e-9 atol=2e-11
        @test a.reference.projector ≈ b.reference.projector atol=2e-11
        @test sum((s.last-s.first+1)*s.count for s in a.bands)==q.op.ne
        if shift==-7
            @test length(a.bands)==1
            @test a.metrics.variation>0
        end
        onlyinner = LT.linked_modular_field_mass(q,r;args...,reference=false)
        @test onlyinner.reference===nothing && !onlyinner.metrics.reference.enabled
        @test onlyinner.inner ≈ a.inner rtol=2e-9 atol=2e-11
        @test !hasproperty(onlyinner.metrics,:spectral)
        @test !hasproperty(onlyinner.metrics,:closure)
    end
end

@testset "Длинная полоса, крайние лаги и разреженная ширина" begin
    ne,nz = 1793,11
    offsets = -900:900
    op = (;ne,nz)
    n = zeros(ComplexF64,nz,nz,ne,1)
    p = zero(n)
    support = (1,512,897,1793)
    for (i,e) in enumerate(support)
        n[1,1,e,1] = .02i
        n[nz,nz,e,1] = .03i
        n[1,nz,e,1] = .01cis(.24i)
        n[nz,1,e,1] = conj(n[1,nz,e,1])
    end
    width = LT._modular_field_width(op,(;n,p),1)
    @test length(width.ids)==4
    layout = LT._modular_field_convolution(ne,length(offsets),1,:auto)
    @test layout.count==3600 && layout.span==1801
    for s in (-1,1)
        ws = LT._modular_field_workspace(width,offsets,s,layout,LT._modular_field_fft(layout))
        for x in (896.5,896+1e-5im,897+.17im)
            sigma = LT._modular_field_sigma!(ws,x)
            @test all(iszero,view(sigma,2:nz-1,:,:))
            for j in (1,5,901,1797,1801)
                u = complex(x+s*offsets[j])
                exact = sum((log(u-e+1)-log(u-e)).*n[:,:,e,1] for e in support)/(2π)
                @test sigma[:,:,j] ≈ exact atol=2e-13 rtol=2e-11
            end
        end
    end
end

@testset "Защита границы, полной дисперсии и бюджета" begin
    c = fixture()
    q = problem(c,-4)
    r = LT.linked_modular_step(q,source(q))
    a = LT.linked_modular_field_mass(q,r)
    @test_throws ArgumentError LT.linked_modular_field_mass(q,r;inside=1)
    @test_throws ArgumentError LT.linked_modular_field_mass(q,r;outside=200)
    @test_throws ArgumentError LT.linked_modular_field_mass(q,r;bound=a.metrics.reference.radius)
    @test_throws ArgumentError LT.linked_modular_field_mass(q,r;reference=false,bound=10.)
    @test_throws ArgumentError LT.linked_modular_field_mass(q,r;continuation=:truncated)
    @test_throws ArgumentError LT.linked_modular_field_mass((;q...,max_bytes=a.metrics.required_bytes-1),r)
    @test_throws ArgumentError LT.linked_modular_field_mass(problem(c,0),r)
    @test_throws ArgumentError LT.linked_modular_field_mass(problem(c,-4;dispersion=:truncated),r)
    @test_throws ArgumentError LT.linked_modular_field_mass((;q...,line=(;q.line...,margin=1)),r)
    @test_throws ArgumentError LT.linked_modular_field_mass(q,(;r...,metrics=(;kms=0.)))
    bad = copy(r.used.n)
    bad[1,1,1,1] = -1.
    @test_throws ArgumentError LT.linked_modular_field_mass(q,(;r...,used=(;r.used...,n=bad)))
    changed = copy(r.data.G)
    changed[1,1,1,1] += .2im
    check = LT.linked_modular_field_mass(q,(;r...,data=(;r.data...,G=changed)))
    @test check.metrics.mismatch>1e-6
    @test check.inner ≈ a.inner
    @test !isapprox(check.node,a.node)
end
end
