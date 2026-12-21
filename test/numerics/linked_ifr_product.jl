module LinkedInterfaceProductTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

@testset "Шероховатость на неравномерной сетке, два независимых скачка" begin
    # Центры 0.1, 0.35, 0.75. Две границы в 0 и 0.2.
    δ = [.2,.3,.5]
    Q = [.6 -.8 0.;.8 .6 0.;0. 0. 1.]
    V = [1. 0. 0.;.6 .4 0.] ./ sqrt.(δ)'
    D = [5. 0. 0.;3. 4/3 0.]
    wk = [.07,.2]
    pair = [.4 .3;.3 .22]
    Z = zeros(3,3,2,2)
    raw = LT.LocalCollisionKernels(Q,wk,zeros(3),zeros(3),V,pair,Z,Z,zeros(1,1),zeros(1,1),0.)
    v = LT._local_interface_product(raw,V,δ)
    @test v.interface_products ≈ D atol=1e-14
    @test isempty(v.interface_probes) && isnothing(raw.interface_products)
    @test v.interface_products*δ ≈ ones(2) atol=1e-14
    @test LT._interface_gram(v)[1,2] ≈ 4. atol=1e-14
    @test LT._kernels_with_lo_transfers(v,v.lo_plus,v.lo_minus).interface_products === v.interface_products
    @test_throws ArgumentError LT._local_interface_product(raw,V,[0.,.3,.5])
    @test_throws ArgumentError LT._local_interface_product(raw,2V,δ)
    @test_throws ArgumentError LT._local_interface_product(v,V,δ)
    @test_throws DimensionMismatch LT._local_interface_product(raw,V,δ[1:2])

    op = (;frame=Q,wk,alloy=zeros(3),probes=zeros(0,3),interfaces=pair,
        shifts=[0.,.02],covariance=zeros(3,3,3,3),ifr=LT._interface_gram(v))
    rule = (;length=3,pad=1,step=.02)
    plan(o) = LT._field_scatter_plan(o,rule,collect(-2:2).*.02,.01,.04)
    A = [cis(.71i-.45j+.92*e+.16k)/(e+1.) for i in 1:3,j in 1:3,e in 1:5,k in 1:2]
    X = A+conj.(permutedims(A,(2,1,3,4)))
    direct(B,e,k) = sum(wk[h]*pair[h,k]*(Q'*Diagonal(d)*Q)*B[:,:,e+1,h]*
        (Q'*Diagonal(d)*Q) for d in eachrow(D),h in 1:2)
    Y = LT._field_scatter(plan(op),op,X,nothing,:n,1)
    # Прямой вызов локального столкновения, в том числе при внешней
    # обработке упругой пространственной ковариации примесей.
    occ = zeros(9,1,1,2)
    for k=1:2
        LT.pack_hermitian!(view(occ,:,1,1,k),X[:,:,2,k])
    end
    for spatial in (true,false)
        dest = zeros(9,1,1,2,5)
        LT._scatter_elastic!(dest,occ,v,LT._collision_workspace(v;spatial),1,1;spatial)
        for k=1:2
            expected = zeros(9)
            LT.pack_hermitian!(expected,direct(X,1,k))
            @test dest[:,1,1,k,4] ≈ expected rtol=1e-12
        end
    end
    old = (;op...,ifr=nothing,probes=V*Q)
    @test norm(Y-LT._field_scatter(plan(old),old,X,nothing,:n,1))>1.e-4
    for kind in (:n,:p,:r,:upper)
        B = kind===:upper ? A : X
        H = kind in (:n,:p) ? nothing : zero(B)
        y = LT._field_scatter(plan(op),op,B,H,kind,1)
        for k in 1:2,e in 1:3
            @test y[:,:,e,k] ≈ direct(B,e,k) rtol=1e-12
        end
    end
    ctx = (;op,scatter=plan(op),w=(;centre=2:4,stride=0),chain=(;periods=3))
    for k in 1:2
        inj = LT._annular_injection(ctx,X,k,2,1)
        @test inj.IFR ≈ direct(X,2,k) rtol=1e-12
        @test iszero(inj.impurity)
    end
    # Независимое действие в тепловой карте.
    S = zeros(ComplexF64,3,3,1,2,5)
    LT._matsubara_static!(S,LT._matsubara_scratch(op,1),op,real.(X[:,:,2,:]),1,1)
    for k in 1:2
        @test S[:,:,1,k,4] ≈ real.(direct(X,1,k)) rtol=1e-12
    end
    @test iszero(S[:,:,:,:,[1,2,3,5]])
    @test_throws ArgumentError LT._bdd_replay_operator(op,(;probes=zeros(0,3)))
    @test_throws ArgumentError LT._check_ifr_vertex((;),v)
    @test_throws ArgumentError LT._check_ifr_vertex(LT._mark_ifr_vertex((;),v),raw)
    @test LT._mark_ifr_vertex((;),raw)==(;)
    @test LT._mark_ifr_vertex((;),v).ifr_vertex===:local_product
end
end
