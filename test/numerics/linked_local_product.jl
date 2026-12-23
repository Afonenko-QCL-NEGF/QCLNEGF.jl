module LinkedLocalProductTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Два зонда с общей центральной ячейкой. Для каждого отдельно заданы
# физические коэффициенты диагональной вершины на неравномерной сетке.
const SITES = [.2 .3 0.;0. .1 .4]
const WIDTHS = [.25,1.,.25]
const D = (Diagonal([.16,.12,0.]),Diagonal([0.,.03,.24]))
const WK = [.07,.2]
const PAIR = [.4 .3;.3 .22]
const Q = [1. 0.;0. .6;0. .8]
const Z = Matrix{Float64}(I,3,3)

function kernel(frame;interface=:local_product,sites=SITES,widths=WIDTHS,projected=false)
    tr = zeros(4,4)
    cov = zeros(3,3,2,2)
    return LT.LocalCollisionKernels(frame,WK,zeros(3),zeros(3),sites,PAIR,
        cov,cov,tr,tr,0.;interface,interface_widths=widths,projected_interface_probes=projected)
end

function operator(frame,interface)
    v = kernel(frame;interface,widths=interface===:amplitude ? nothing : WIDTHS)
    return (;frame,wk=WK,alloy=v.alloy,probes=real.(v.interface_probes),
        interfaces=v.interface_pair,shifts=[0.,.031,.093],covariance=zeros(3,3,4,3),
        v.interface,v.interface_covariance)
end

@testset "Отказ до свёртки и сохранение модели IFR" begin
    @test_throws ArgumentError kernel(Q;interface=:other)
    @test_throws ArgumentError kernel(Q;interface=:amplitude)
    @test_throws ArgumentError kernel(Q;widths=nothing)
    @test_throws ArgumentError kernel(Q;sites=SITES*Q,projected=true)
    @test_throws ArgumentError kernel(Q;widths=[1.,0.,1.])
    @test_throws DimensionMismatch kernel(Q;widths=WIDTHS[1:2])
    v = kernel(Q)
    @test v.interface===:local_product && isempty(v.interface_probes)
    @test v.interface_covariance ≈ sum(diag(d)*diag(d)' for d in D)
    w = LT._kernels_with_lo_transfers(v,v.lo_plus,v.lo_minus)
    @test w.interface===v.interface && w.interface_covariance===v.interface_covariance
end

@testset "Проекция и модель отдельно, исходная координатная карта" begin
    rule = (;pad=3,step=.031,length=8)
    z = collect(-5:8).*rule.step
    plan(op) = LT._field_scatter_plan(op,rule,z,.013,.073)
    op = operator(Q,:amplitude)
    ctx = (;op,scatter=plan(op),chain=(;frame=Q))
    x = ComplexF64[1,im,2+im]
    X = x*x'
    G = repeat(X,1,1,14,2)
    results = Dict()
    for (projection,A) in ((:projected,Q),(:full,Z)), interface in (:amplitude,:local_product)
        old,_ = LT._field_coordinate_plan(ctx,SITES,WIDTHS,projection,interface)
        ref = LT._field_scatter(old,op,G,nothing,:n,1)
        current = operator(A,interface)
        projected = repeat(A'*X*A,1,1,14,2)
        y = LT._field_scatter(plan(current),current,projected,nothing,:n,1)
        for k in 1:2, e in 1:rule.length
            @test A*y[:,:,e,k]*A' ≈ ref[:,:,e,k] rtol=128eps()
        end
        results[projection,interface] = ref
    end
    for kind in (:amplitude,:local_product)
        @test !isapprox(results[:projected,kind],results[:full,kind])
    end
    for basis in (:full,:projected)
        @test !isapprox(results[basis,:amplitude],results[basis,:local_product])
    end
end

@testset "Мацубара, прямые L и P, радиальная вершина и вычитание" begin
    for A in (Q,Z)
        r = size(A,2)
        v,op = kernel(A),operator(A,:local_product)
        Y = ComplexF64[1 im 0;-im 1 1;0 1 3]
        X = cat(A'*Y*A,A'*conj(Y)*A;dims=3)
        direct(M) = sum((A'*d*A)*M*(A'*d*A) for d in D)
        expected(k) = sum(WK[j]*PAIR[j,k]*direct(X[:,:,j]) for j in 1:2)
        w = LT._matsubara_scratch(op,1)
        S = zeros(ComplexF64,r,r,1,2,5)
        LT._matsubara_static!(S,w,op,real.(X),1,1)
        source = zeros(r^2,2,4,2)
        for c in 1:2, e in 1:4, k in 1:2
            LT.pack_hermitian!(view(source,:,c,e,k),c*e*X[:,:,k])
        end
        out = zeros(r^2,2,4,2,5)
        LT.scatter_packed!(out,source,v;workers=1)
        for k in 1:2
            @test S[:,:,1,k,4] ≈ real.(expected(k)) rtol=128eps()
            for c in 1:2, e in 1:4
                block = zeros(ComplexF64,r,r)
                LT.unpack_hermitian!(block,view(out,:,c,e,k,4))
                @test block ≈ c*e*expected(k) rtol=128eps()
            end
        end
        n = repeat(X[:,:,1],1,1,3)
        W = (;n,p=2n,h=im*n,r=3n)
        for sub in (nothing,2)
            delta = PAIR[1,2] - (isnothing(sub) ? 0. : PAIR[sub,2])
            vertex = LT.linked_radial_vertex(op,W,1,2;subtract=sub)
            for key in keys(W)
                @test vertex.IFR[key] ≈ delta*direct(W[key][:,:,1]) rtol=128eps()
            end
        end
    end
end
end
