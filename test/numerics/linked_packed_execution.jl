module LinkedPackedExecutionTests
using LinearAlgebra, Random, Test
import QCLNEGF.LinkedTransport as LT

@testset "Compact causal rows and finite-band FFT of the same linear hats" begin
    rng = MersenneTwister(437)
    en = collect(range(-2.41,4.52;length=67))
    width = randn(rng,35,length(en))
    dense = LT.packed_pv(en)
    plan = LT.packed_pv(en;fft=true,batch=4)
    reference = width*dense'
    # Shift rounding and summation order differ at O(n*eps) in the matrix norm.
    @test LT.mul_packed_pv!(similar(width),width,plan) ≈ reference rtol=64length(en)*eps()
    odd = zeros(1,length(en))
    odd[1,end] = 1.
    @test LT.mul_packed_pv!(similar(odd),odd,plan) ≈ odd*dense' rtol=64length(en)*eps()
    taper = LT.tapered_support(en)
    taper[1] -= .01
    @test_throws ArgumentError LT.packed_pv(en,taper;fft=true)
    @test_throws ArgumentError LT.packed_pv([0.,1.,2.01];fft=true)
    @test_throws DimensionMismatch LT.mul_packed_pv!(zeros(1,1),width,plan)
    repeated = LT.CausalRows(en,repeat(en,1,7))
    @test repeated.pv == dense
    @test length(repeated.kinetic.nzval)==length(en)
    @test repeated.rows == repeat(1:length(en),1,7)
    packed = randn(rng,9,2,length(en))
    all = LT.sample_packed_ring(repeated,packed,zeros(3,3))
    compact = LT.sample_packed_ring(repeated,packed,zeros(3,3);compact=true)
    @test size(compact)==(3,3,3,length(en))
    @test all == repeat(compact,1,1,1,1,7)
end

@testset "Finite Toeplitz corners and shared FFT plans" begin
    rng = MersenneTwister(713)
    for n in (2,3,7,17,33,66,67,129)
        energy = collect(range(-2.,10.;length=n))
        dense = LT.packed_pv(energy)
        width = randn(rng,17,n)
        width[1:2,:] .= 0
        width[1,end] = width[2,1] = 1.
        reference = width*dense'
        for batch in (1,8,11)
            plan = LT.packed_pv(energy;fft=true,batch)
            @test 2n-2 ≤ length(plan.kernel) ≤ nextpow(2,2n-1)
            @test (length(plan.kernel)==2n-2) == !iszero(plan.corner)
            # Impulses isolate the only two lags sharing one circulant bin.
            got = LT.mul_packed_pv!(similar(width),width,plan)
            @test got ≈ reference rtol=64n*eps()
            @test got[1:2,:] ≈ reference[1:2,:] rtol=64n*eps()
            @test got[1,1] < 0 < got[2,end]
            copies = [copy(width) for _ in 1:4]
            Threads.@threads for j in eachindex(copies)
                LT.mul_packed_pv!(copies[j],copies[j],plan)
            end
            @test all(==(got),copies)
        end
    end
end

function fixture()
    rng = MersenneTwister(197)
    en = [-2.,-.8,0.,.5,1.8,3.]
    wk = [.2,.7]
    n,nb,nz,r,nk = 5,2,4,2,length(wk)
    q = Matrix(qr(randn(rng,ComplexF64,nz,r)).Q)
    W = kron(Matrix{ComplexF64}(I,n,n),q)*Matrix(qr(randn(rng,ComplexF64,r*n,n*nb)).Q)
    h = cat((Hermitian(randn(rng,ComplexF64,nb*n,nb*n)./sqrt(nb*n)) for _ in wk)...;dims=3)
    trf = LT.linked_energy_transfers(en,.367)
    cov = fill(.01,nz,nz,nk,nk)
    v = LT.LocalCollisionKernels(q,wk,fill(.01,nz),fill(.002,nz),Matrix(I,nz,nz)[1:2,:],
        fill(.01,nk,nk),complex.(cov),cov,trf.plus,trf.minus,.05)
    anchor = zeros(ComplexF64,r,r,nk,5)
    p = LT.LinkedProblem(en,trf.weights,wk,W,nb,-2:2,.13,n-1,h,ones(nz+1,nk),anchor,v;
        spin_degeneracy=2,current_scale=1.,density_scale=1.,target_dimless=.2)
    seed = zeros(r^2,2,length(en),nk,5)
    seed[1:r,1,:,:,1] .= .08
    seed[1:r,2,:,:,1] .= .15
    return p,seed
end

@testset "Energy workers, selected rows, and sparse shifts preserve a complex map" begin
    p,seed = fixture()
    opts = (;projector=LT.project_linked_uniform,order=6)
    serial = LT.linked_fresh_map(p,seed;opts...,workers=1)
    threaded = LT.linked_fresh_map(p,seed;opts...,workers=2)
    selected = LT.linked_fresh_map(p,seed;opts...,selected_rows=true,workers=2)
    @test serial.source == threaded.source
    @test serial.fresh == threaded.fresh
    @test serial.projected == threaded.projected
    for quantity in ("weighted_rK","weighted_rSigma_channels_RLG","weighted_rSigma_boundaries_RLG")
        @test serial.summary[quantity] == threaded.summary[quantity]
    end
    for (a,b) in ((selected.source,serial.source),
            (selected.projected.retarded,serial.projected.retarded),
            (selected.projected.occupation,serial.projected.occupation),
            (selected.projected.seam_lesser,serial.projected.seam_lesser))
        @test a ≈ b rtol=2e-10 atol=1e-12
    end
    for stage in ("projected_input","projected_fresh"), key in
            ("raw_profile_A_cm2","raw_greater_profile_A_cm2","raw_sheet_cm2","raw_holes_cm2")
        @test selected.summary[stage][key] ≈ serial.summary[stage][key] rtol=2e-10 atol=1e-12
    end
    b = p.v.bose
    plus,minus = Matrix(p.v.lo_plus),Matrix(p.v.lo_minus)
    custom = ((1+b)*plus+b*minus,(1+b)*minus+b*plus)
    out,a = similar(seed),similar(seed)
    green = serial.projected.occupation
    LT.scatter_packed!(out,green,p.v;tile=3,workers=2)
    events = NamedTuple[]
    LT.scatter_packed!(a,green,p.v;tile=2,workers=2,lo_occupation_transfer=custom,
        observe=event->push!(events,event))
    @test a ≈ out rtol=2e-14
    @test events == [(occupation=c,last_energy=e) for c in 1:2 for e in 2:2:p.ne]
    @test_throws ArgumentError LT.scatter_packed!(a,green,p.v;workers=0)
end

@testset "Accepted adaptive samples are projected exactly once" begin
    p,seed = fixture()
    blank = zeros(ComplexF64,p.ne,1,p.r,p.r)
    geometry = LT.CausalGeometry(p.en,p.support,zeros(ComplexF64,p.r,p.r),p.geo.voltage,2)
    ring = LT.CausalRing(geometry,LT.SelfEnergyFamily(blank,blank,blank))
    h = 10.0*Matrix(I,size(p.h,1),size(p.h,1))
    seen = Ref(0)
    function sampler(_,_,points,_,_,_,_)
        seen[] += length(points)
        field = reshape(im .* (1 .+ .2sin.(points)),:,1,1).*reshape(Matrix(I,p.r,p.r),1,p.r,p.r)
        return (;gr=field,gl=field,gg=-field,seams=zeros(3,2,length(points)),seam_lesser=zeros(2,length(points)))
    end
    quadrature = LT.LinkedEnergyQuadrature(relative_tolerance=1e-6,
        kinetic_atol=1e-8,seam_atol=1e-8,max_depth=8)
    order = 3
    projection = LT.project_linked(ring,p.geo,h,p.hops[:,1],p.wk[1];order,quadrature,sampler)
    rule = projection.rule
    leaves = div(length(rule.points),2order)
    @test seen[] == 3order*(leaves+rule.estimator.splits)
    # Independent second pass uses only accepted nodes and all moment weights.
    control = LT.integrate_linked(ring,p.geo,h,p.hops[:,1],rule,p.wk[1];project=true,sampler)
    @test projection.result == control
end
end
