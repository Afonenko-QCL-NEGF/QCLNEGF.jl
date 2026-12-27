module LinkedModularFieldNearTests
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

function problem(c,shift;backend=:band,representation=:bdd_coordinates,periods=3)
    model = LT.linked_modular_model(:E0;representation)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,model;
        shift,periods,backend,dispersion=:causal,workers=1,max_bytes=2^27,phases=9,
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

# Подписываем каждую ячейку своей координатой матрицы. Включая
# неполные классы с одним рабочим периодом, ни одна внешняя ячейка
# не должна потеряться, удвоиться или попасть в другую полосу.
@testset "Покрытие ближнего окна для обоих направлений энергии" begin
    N = 21
    for shift in (-20,-11,-7,-4,-1,1,4,7,11,20), h in 1:2
        d = abs(shift)
        counts = unique([fld(N,d),cld(N,d)])
        spaces = [(;periods=c+2h,offsets=-fld(c,2)-h:cld(c,2)-1+h) for c in counts]
        line = (;N,shift,d,h,counts,spaces,voltage=.25shift)
        strips = LT._modular_field_strips(line)
        layout = LT._modular_field_near_layout(line,strips,0.,.25N)
        pad = h*d
        @test layout==(;lo=-.25pad,hi=.25(N+pad),periods=h,cells=pad)
        n = ceil(Int,sqrt(N+2pad))
        left = zeros(ComplexF64,n,n,1)
        right = zero(left)
        for s in strips
            pieces = zeros(ComplexF64,n,n,s.space.periods)
            for (j,m) in enumerate(s.space.offsets)
                a = s.origin+m*shift+pad
                vec(view(pieces,:,:,j))[a:a+length(s.lanes)-1] .= 1.
            end
            LT._modular_field_near_add!((;left,right),pieces,s,1,line)
        end
        @test vec(left)==[i<=pad for i in 1:n^2]
        @test vec(right)==[N+pad<i<=N+2pad for i in 1:n^2]
    end
end

# При Γ=0 строим оператор независимо для каждой физической ячейки.
# Начало координат и энергии переносим в наблюдаемый период. Стенки
# задают крайние представители ИСХОДНОГО окна с добавлением h периодов.
function local_spectrum(q,U,k,e)
    (;nz,ne) = q.op
    (;h,shift,voltage) = q.line
    g = first(q.line.spaces).geometry
    active = [j for j in -ne-h:ne+h if 1<=e+j*shift<=ne]
    chain = first(active)-h:last(active)+h
    @test 0 in chain
    d = [g.diagonal[i,k]+U[i]+voltage*(.5-g.x[i]-m) for m in chain for i in 1:nz]
    d[1] += g.left
    d[end] += g.right
    links = repeat([g.links;g.hop],length(chain))
    f = eigen(SymTridiagonal(d,links[1:end-1]))
    rows = (1:nz) .- nz*first(chain)
    return f.values,f.vectors[rows,:]
end

function exact_masses(q,U,k)
    (;nz,ne,en,step) = q.op
    left = zeros(nz,nz)
    inner,right = zero(left),zero(left)
    for e in 1-q.pad:ne+q.pad
        energies,B = local_spectrum(q,U,k,e)
        a = first(en)+(e-1.5)*step
        @test all(t->min(abs(t-a),abs(t-a-step))>1e-12step,energies)
        block = B[:,findall(t->a<t<a+step,energies)]
        A = e<1 ? left : e>ne ? right : inner
        A .+= block*block'
    end
    return (;inner,left,right)
end

@testset "Собственные проекторы в трёх раздельных интервалах" begin
    c = fixture()
    for shift in (-4,4)
        q = problem(c,shift)
        x = source(q;lossless=true)
        # Гарантируем наблюдаемый полюс в самой дальней добавленной
        # ячейке с нужной стороны, без попадания на узел или границу.
        e = shift<0 ? 1-q.pad : q.op.ne+q.pad
        energies,B = local_spectrum(q,x.U,1,e)
        j = argmax(vec(sum(abs2,B;dims=1)))
        x.U .+= first(q.op.en)+(e-1.5+.37)*q.op.step-energies[j]
        r = LT.linked_modular_step(q,x)
        a = LT.linked_modular_field_mass(q,r;inside=64,near=true,reference=false,continuation=:direct)
        @test a.reference===nothing && !a.metrics.reference.enabled
        @test !a.metrics.full_sum_rule && !hasproperty(a.metrics.near,:closure)
        @test iszero(a.metrics.near.variation)
        target = shift<0 ? a.near.left : a.near.right
        @test real(tr(target[:,:,1]))>.1
        for k in 1:q.op.nk
            exact = exact_masses(q,x.U,k)
            @test a.inner[:,:,k] ≈ exact.inner atol=1e-7
            @test a.near.left[:,:,k] ≈ exact.left atol=1e-7
            @test a.near.right[:,:,k] ≈ exact.right atol=1e-7
            extended = norm(exact.inner+exact.left+exact.right-I)/sqrt(q.op.nz)
            @test a.by_ring[k].near.extended_window ≈ extended atol=1e-7
        end
    end
end

function check_near(q,a)
    (;lo,hi,near) = a.metrics
    (;h,voltage) = q.line
    @test near.lo==lo-h*abs(voltage) && near.hi==hi+h*abs(voltage)
    @test near.periods==h && near.cells==q.pad
    @test !a.metrics.full_sum_rule && a.metrics.domain=="shared_inner"
    @test size(a.near.left)==size(a.near.right)==size(a.inner)
    @test eltype(a.near.left)==eltype(a.near.right)==ComplexF64
    @test near.minimum_psd==minimum(r->r.near.minimum_psd,a.by_ring)
    for key in (:left_norm,:right_norm,:extended_window)
        @test getproperty(near,key)==maximum(r->getproperty(r.near,key),a.by_ring)
    end
    scale = norm(a.projector)
    for k in 1:q.op.nk
        row = a.by_ring[k].near
        L,R = a.near.left[:,:,k],a.near.right[:,:,k]
        @test ishermitian(L) && ishermitian(R)
        @test row.left_trace ≈ real(tr(L))
        @test row.right_trace ≈ real(tr(R))
        @test row.left_norm ≈ norm(L)/scale
        @test row.right_norm ≈ norm(R)/scale
        @test row.minimum_psd ≈ min(eigmin(Hermitian(L)),eigmin(Hermitian(R))) atol=1e-14
        @test row.extended_window ≈ norm(a.inner[:,:,k]+L+R-a.projector)/scale
    end
end

@testset "Одна и две длины класса, аналитическая дисперсия и опора" begin
    for (c,rep,shift,periods) in ((fixture(),:bdd_coordinates,-4,5),
            (fixture(),:bdd_coordinates,4,3),(fixture([3,3,3]),:wannier_5,-7,3))
        q = problem(c,shift;representation=rep,periods)
        d = problem(c,shift;representation=rep,periods,backend=:direct)
        x = source(q)
        r = LT.linked_modular_step(q,x)
        rd = LT.linked_modular_step(d,x)
        args = (;inside=8,outside=9,continuation=:fft)
        a = LT.linked_modular_field_mass(q,r;args...,near=true)
        b = LT.linked_modular_field_mass(d,rd;inside=8,outside=9,near=true,continuation=:direct)
        old = LT.linked_modular_field_mass(q,r;args...)
        check_near(q,a)
        @test !hasproperty(old,:near) && !hasproperty(old.metrics,:near)
        @test all(row->!hasproperty(row,:near),old.by_ring)
        @test a.bands==old.bands && a.metrics.points==old.metrics.points
        @test a.metrics.variation==old.metrics.variation
        @test a.metrics.piece_error ≈ old.metrics.piece_error
        @test a.node ≈ old.node && a.inner ≈ old.inner
        @test a.reference.left ≈ old.reference.left && a.reference.right ≈ old.reference.right
        @test a.reference.inner ≈ old.reference.inner
        @test a.near.left ≈ b.near.left rtol=2e-9 atol=2e-11
        @test a.near.right ≈ b.near.right rtol=2e-9 atol=2e-11
        @test a.metrics.near.variation ≈ b.metrics.near.variation atol=1e-10
        @test norm(a.near.left-a.reference.left)+norm(a.near.right-a.reference.right)>1e-6
        if rep===:wannier_5
            @test a.metrics.near.variation>0
        end
        bytes = LT.linked_modular_field_near_plan(q.op.nz,q.op.nk,q.line.h,q.workers)
        @test a.metrics.required_bytes==old.metrics.required_bytes+bytes.extra_bytes
        @test bytes.disk_bytes==2*(sizeof(a.near.left)+sizeof(a.near.right))
        small = (;q...,max_bytes=a.metrics.required_bytes-1)
        @test_throws ArgumentError LT.linked_modular_field_mass(small,r;args...,near=true)
    end
end

@testset "Ошибки плана и отказ при сдвиге торцов" begin
    plan = LT.linked_modular_field_near_plan
    @test plan(3,2,1,4)==plan(3,2,1,2)
    @test plan(3,2,1,2)==(;extra_bytes=16*9*(4+4+4)+512*2,disk_bytes=64*9*2)
    @test_throws ArgumentError plan(0,2,1,1)
    @test_throws ArgumentError plan(3,2,0,1)
    @test_throws ArgumentError plan(3,2,1,true)
    @test_throws ArgumentError plan(typemax(Int),2,1,1)
    c = fixture()
    q = problem(c,4)
    r = LT.linked_modular_step(q,source(q))
    @test_throws ArgumentError LT.linked_modular_field_mass(q,r;near=1)
    @test_throws ArgumentError LT.linked_modular_field_mass(problem(c,0),r;near=true)
    @test_throws ArgumentError LT.linked_modular_field_mass((;q...,pad=q.pad+1),r;near=true)
    changed = (;q...,line=(;q.line...,margin=1))
    @test_throws ArgumentError LT.linked_modular_field_mass(changed,r;near=true)
    @test_throws ArgumentError LT.linked_modular_field_mass(q,r;near=true,reference=false,bound=20.)
end
end
