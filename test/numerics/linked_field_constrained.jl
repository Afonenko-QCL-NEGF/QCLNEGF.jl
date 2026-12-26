module LinkedFieldConstrainedTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_shared.jl")
include("../support/bdd_joint.jl")

function prepared(sign,number;average=true)
    init,Y = fixture(sign)
    (;p,chain,rule,op) = init
    (;profiles,g,s) = joint_grid()
    el = (;profiles,grids=g,scales=s)
    X = (;Y...,U=Y.U.-dot(g.wˣ,Y.U))
    radial = average ? init.radial : nothing
    thermal = (;mu=.086,omega=[.75,2.1],potential=zeros(3),
        moment=[.1,.4],G=zeros(ComplexF64,2,2,2,2))
    ctx = LT._field_context(p,chain,thermal,op,rule,.055,sign,LT._field_full_sigma(X),X.h,1)
    ctx = (;ctx...,drive_boundary=:shared_paired)
    pair = average ? LT._field_ring_pair(ctx,radial,X) : LT._field_map_lines(ctx,X)
    charge = LT._field_density(p,ctx.w,pair.lo,pair.hi)
    sheet = charge.direct_number*p.target_dimless/number
    profiles.Nᴰ .*= sheet/dot(g.wˣ,profiles.Nᴰ)
    ctx = (;ctx...,p=(;p...,target_dimless=sheet,energy_scale_eV=.1))
    return (;ctx,el,X,radial)
end

@testset "Прямое число на двухконтурной опоре" begin
    for (sign,number,average) in ((2,1.005,true),(-2,.995,false))
        (;ctx,el,X,radial) = prepared(sign,number;average)
        old = deepcopy(X)
        control = LT._field_map(ctx,X,el;fit=false,radial,audit=false)
        (;raw,after,info) = LT._field_constrained_probe(ctx,X,el;radial)
        @test X==old
        @test raw.charge.direct_number≈number atol=1e-13
        @test info.before≈number-1. atol=1e-13
        @test info.key===(number>1. ? :vacancy : :thermal)
        @test info.alpha*info.response≈info.before atol=1e-14
        @test after.charge.direct_number≈1. atol=1e-12
        @test raw.charge.number-raw.charge.direct_number≈after.charge.number-1. atol=1e-12
        @test after.used.n+after.used.p≈X.n+X.p
        @test after.used.h===X.h && after.used.r===X.r && after.used.U===X.U
        @test info.width_change<=1.e-12
        @test info.rhs>1.e-8 && abs(info.lambda)<=1.e-12
        @test abs(info.gap)<=1.e-12
        @test raw.complement.U≈control.fresh.U
        @test raw.currents.current≈control.currents.current
        @test raw.fresh.n≈control.fresh.n && raw.fresh.p≈control.fresh.p
        U,_ = LT._field_poisson(el,X.U,ctx.p.target_dimless,after.profile)
        @test U≈after.fresh.U
        @test norm(U-after.complement.U)>1.e-10
        free = LT._field_direct_map(ctx,after.used,el;radial)
        @test free.fresh==after.fresh
        @test free.currents==after.currents
        @test LT._field_direct_map(ctx,X,el;radial).charge.direct_number≈number
        @test_throws ArgumentError LT._field_constrained_probe(
            (;ctx...,drive_boundary=:window_paired),X,el;radial)
        @test_throws ArgumentError LT._field_constrained_probe(
            (;ctx...,drive_boundary=:shared),X,el;radial)
    end
end
end
