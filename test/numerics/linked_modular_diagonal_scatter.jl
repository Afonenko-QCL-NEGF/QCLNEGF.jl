module LinkedModularDiagonalScatterTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

function grid()
    (;phys,s) = joint_grid()
    # Нечётное число колец даёт разные размеры двух выходных групп LO.
    n = NumericalParameters(;N_z=3,N_b=3,P_basis=1,N_E=81,spatial_layer_cells=[1,1,1],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=5,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    profiles = build_profiles(phys,n,s,g)
    return (;phys,s,g,profiles)
end

function kernels(c,id;interface=nothing,kwargs...)
    model = id===:E0 ? LT.linked_modular_model(id;representation=:bdd_coordinates) :
        LT.linked_modular_model(id)
    opt = merge(LT._modular_choice(model,length(c.g.κ)).options,(;kwargs...))
    interface = isnothing(interface) ? (opt.ifr ? :local_product : :amplitude) : interface
    return LT.linked_modular_kernels(c.phys,c.s,c.g,c.profiles;opt...,max_bytes=2^24,
        la_options=(;cutoff=3.5u"meV",nangle=8,order=16,phase_limit=6.),
        reference_options=(;interface,lo_longitudinal=opt.lo ? :continuum : :axis))
end

function expanded(X)
    nz,ne,nk = size(X)
    A = zeros(ComplexF64,nz,nz,ne,nk)
    for k in 1:nk, e in 1:ne, z in 1:nz
        A[z,z,e,k] = X[z,e,k]
    end
    return A
end

function compare(op,L,P)
    ref = LT.linked_modular_scatter(op,expanded(L),expanded(P);channels=false)
    one = LT._modular_diagonal_scatter(op,L,P)
    multiple = LT._modular_diagonal_scatter(op,L,P;workers=3)
    @test keys(one)==(:n,:p)
    @test all(x->x isa Array{Float64,3} && size(x)==size(L),one)
    @test one==multiple
    # При совпадающем порядке сложения не нужен численный допуск.
    @test expanded(one.n)==ref.n
    @test expanded(one.p)==ref.p
    return one
end

@testset "Обе диагональные кинетики от упругой LA до пяти механизмов" begin
    c = grid()
    axes3 = (length(c.g.x),length(c.g.ε),length(c.g.κ))
    L = [1.01+sin(.2z+.31e0*e+.57k) for z in 1:axes3[1], e in 1:axes3[2], k in 1:axes3[3]]
    P = [1.19+cos(.1z-.47e0*e+.38k) for z in 1:axes3[1], e in 1:axes3[2], k in 1:axes3[3]]
    originals = (copy(L),copy(P))
    for id in (:E0,:M3,:M4,:M5,:M6,:M7,:M8)
        op = kernels(c,id)
        a = compare(op,L,P)
        @test all(>=(0),a.n) && all(>=(0),a.p)
        @test !iszero(a.n) && !iszero(a.p)
        @test (L,P)==originals
        if id in (:E0,:M3)
            @test a.n[:,:,1]==a.n[:,:,end]
        else
            @test a.n[:,:,1]==a.n[:,:,2] && a.p[:,:,3]==a.p[:,:,5]
        end
    end

    # Пересечение границ трёх групп LA и двух групп LO.
    mixed = kernels(c,:M8;other_groups=3)
    compare(mixed,L.-1.,P.-1.)
    # Сначала обнуляем один переход, затем все. Список активных пар
    # должен отражать фактическое ядро на момент повторного вызова.
    la = only(filter(t->t.channel===:acoustic,mixed.terms))
    la.covariance[:,:,2,LT._la_pair(1,2)] .= 0.
    compare(mixed,L,P)
    for t in mixed.terms
        fill!(t.covariance,0.)
    end
    empty_result = compare(mixed,L,P)
    @test iszero(empty_result.n) && iszero(empty_result.p)

    # Одно кольцо-источник на каждом из двух краёв без замыкания окна.
    lo = kernels(c,:M4;la=:off)
    A,B = zero(L),zero(P)
    A[1,1,1] = .7
    B[2,end,end] = .3
    edge = compare(lo,A,B)
    @test findall(e->!iszero(view(edge.n,:,e,:)),1:lo.ne)==[1+lo.stride]
    @test findall(e->!iszero(view(edge.p,:,e,:)),1:lo.ne)==[lo.ne-lo.stride]

    full = kernels(c,:M9)
    probes = kernels(c,:M9;interface=:amplitude,lo=false,la=:off,impurity=false,alloy=false)
    @test !isnothing(only(probes.terms).probes)
    @test_throws ArgumentError LT._modular_diagonal_scatter(full,L,P)
    @test_throws ArgumentError LT._modular_diagonal_scatter(probes,L,P)
    @test_throws ArgumentError LT._modular_diagonal_scatter(lo,L,P;workers=0)
    @test_throws ArgumentError LT._modular_diagonal_scatter(lo,complex.(L),P)
    @test_throws DimensionMismatch LT._modular_diagonal_scatter(lo,L,P[:,2:end,:])
    L[2,1,1] = NaN
    @test_throws ArgumentError LT._modular_diagonal_scatter(lo,L,P)
end
end
