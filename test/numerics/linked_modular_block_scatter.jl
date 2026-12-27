module LinkedModularBlockScatterTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function grid(;ne=81,nk=5)
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=ne,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=nk,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    profiles = build_profiles(phys,n,s,g)
    return (;phys,s,g,profiles)
end

function kernels(c,id;interface=nothing,cutoff=3.5u"meV",kwargs...)
    model = LT.linked_modular_model(id)
    opt = merge(LT._modular_choice(model,length(c.g.κ)).options,(;kwargs...))
    interface = isnothing(interface) ? (opt.ifr ? :local_product : :amplitude) : interface
    return LT.linked_modular_kernels(c.phys,c.s,c.g,c.profiles;opt...,max_bytes=2^24,
        la_options=(;cutoff,nangle=8,order=16,phase_limit=6.),
        reference_options=(;interface,lo_longitudinal=opt.lo ? :continuum : :axis))
end

# Произвольные знаки диагонали и обеих частей внедиагональных элементов.
# Сопряжённые элементы присваиваем явно, не полагаясь на точность BLAS.
function source(op,phase)
    A = zeros(ComplexF64,op.nz,op.nz,op.ne,op.nk)
    for k in 1:op.nk, e in 1:op.ne, j in 1:op.nz, i in 1:j
        a = sin(.31*e+.14i-.63j+.57k+phase)
        b = i==j ? 0. : cos(.13*e-.2i+.7j-.46k-phase)
        A[i,j,e,k] = complex(a,b)
        A[j,i,e,k] = complex(a,-b)
    end
    return A
end

function compare(op,L,P)
    saved = copy(L),copy(P)
    ref = LT.linked_modular_scatter(op,L,P;channels=false)
    one = LT._modular_block_scatter(op,L,P)
    multi = LT._modular_block_scatter(op,L,P;workers=3)
    @test keys(one)==(:n,:p)
    @test all(x->x isa Array{ComplexF64,4} && size(x)==size(L),one)
    @test one==multi
    @test one.n==ref.n && one.p==ref.p
    @test (L,P)==saved
    return one
end

@testset "Полное ядро, разные исходные группы LO, LA и статических каналов" begin
    c = grid()
    for id in (:M9,:M10)
        op = kernels(c,id)
        L,P = source(op,.4),source(op,.91)
        y = compare(op,L,P)
        @test !iszero(y.n) && !iszero(y.p)
        if id===:M9
            @test y.n[:,:,:,1]==y.n[:,:,:,2]
            @test y.p[:,:,:,3]==y.p[:,:,:,5]
        end
        # Зануляем сдвиг только у фактического ядра, сохраняя прежний
        # op.shifts. Ещё один сдвиг исчезает ровно у одной пары групп.
        la = only(filter(t->t.channel===:acoustic,op.terms))
        la.covariance[:,:,2,:] .= 0.
        la.covariance[:,:,3,1] .= 0.
        z = compare(op,L,P)
        @test z!=y
        for t in op.terms
            fill!(t.covariance,0.)
        end
        @test all(iszero,compare(op,L,P))
    end
    # Несовпадающие границы двух и трёх групп.
    mixed = kernels(c,:M9;other_groups=3)
    compare(mixed,source(mixed,.3),source(mixed,.8))
    # В упругом контроле нет запаса по энергиям.
    static = kernels(c,:M9;lo=false,la=:elastic_cutoff)
    compare(static,source(static,.3),source(static,.8))
end

@testset "Окно, границы участков и 34 передачи LA" begin
    c = grid(;ne=545,nk=3)
    op = kernels(c,:M10;cutoff=4.95u"meV")
    @test last(only(filter(t->t.channel===:acoustic,op.terms)).shifts)==34
    @test op.stride==136
    compare(op,source(op,.1),source(op,.7))

    # Первый и последний узлы не смыкаются. Переход через границу
    # 512/513 должен читать исходную матрицу на соседнем участке.
    lo = kernels(c,:M9;la=:off,ifr=false,impurity=false,alloy=false)
    L = zeros(ComplexF64,lo.nz,lo.nz,lo.ne,lo.nk)
    P = zero(L)
    L[1,2,1,1] = L[1,2,390,1] = .2+.7im
    L[2,1,1,1] = L[2,1,390,1] = .2-.7im
    P[3,3,end,end] = .8
    edge = compare(lo,L,P)
    @test findall(e->!iszero(view(edge.n,:,:,e,:)),1:lo.ne)==[137,254,526]
    @test findall(e->!iszero(view(edge.p,:,:,e,:)),1:lo.ne)==[409]
    t = only(lo.terms)
    w = lo.wk[1]*t.absorption[1]*t.covariance[1,2,1,1]
    @test edge.n[1,2,526,1]==w*L[1,2,390,1]
end

@testset "Треугольники при допуске на вход, отказ за допуском и при зондах" begin
    c = grid()
    op = kernels(c,:M9;la=:off,ifr=false,impurity=false,alloy=false)
    L,P = source(op,.2),source(op,.8)
    # Допустимое отличие половин сохраняется, в том числе мнимая
    # диагональ. Сравнение точное с прямым действием на тех же входах.
    near = copy(L)
    near[1,2,41,2] += 2e-12im
    near[3,3,41,2] += 3e-12im
    y = compare(op,near,P)
    @test !isreal(y.n[3,3,21,1])
    @test y.n[1,2,21,1]!=conj(y.n[2,1,21,1])
    # Даже с эрмитовыми входами нужно проверять саму ковариацию.
    only(op.terms).covariance[1,2,1,1] *= .97
    z = compare(op,L,P)
    @test z.n[1,2,21,1]!=conj(z.n[2,1,21,1])

    probes = kernels(c,:M9;interface=:amplitude,lo=false,la=:off,impurity=false,alloy=false)
    @test_throws ArgumentError LT._modular_block_scatter(probes,L,P)
    @test_throws ArgumentError LT._modular_block_scatter(op,L,P;workers=0)
    @test_throws DimensionMismatch LT._modular_block_scatter(op,L,P[:,:,2:end,:])
    near[1,2,41,2] += .1im
    @test_throws ArgumentError LT._modular_block_scatter(op,near,P)
    L[3,3,1,1] = NaN
    @test_throws ArgumentError LT._modular_block_scatter(op,L,P)
end
end
