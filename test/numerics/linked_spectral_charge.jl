module LinkedSpectralChargeTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Три пространственные ячейки, два кольца и две собственные энергии
# на ячейку. Чистые полюса на вещественной оси, без искусственной η.
function poles(a,offset=0.)
    h = .125
    low = (;first=-448,length=896,step=h,y=a[1],phase=.0,cut=-16.,tau=.5)
    high = (;low...,y=a[2],phase=.5,cut=-15.)
    μ,kT = .213,1.3
    wt = [.071,.283]
    e = [-16.41 -14.97; .25 .317; 1.99 1.4] .+ offset
    f(x) = inv(1+exp((x-μ)/kT))*inv(1+exp((high.cut-x)/high.tau))
    exact = (.25 .* f.(e) .+ .75 .* f.(e.+1.04)) .* transpose(wt)
    function line(rule)
        z = [(j+rule.phase+im*rule.y)*h for j in rule.first:rule.first+rule.length-1]
        ρ(v,x) = -imag(.25/(v-x)+.75/(v-x-1.04))
        spectrum = [ρ(v,e[i,k]) for i in 1:3,v in z,k in 1:2]
        return (;rule,spectrum)
    end
    return line(low),line(high),μ,kT,wt,exact
end

@testset "Тепловая доля заряда только из двух спектральных плотностей" begin
    for a in ((5.25,5.75),(5.,6.),(6.,8.)), off in (0.,.0625,.09)
        lo,hi,μ,t,w,ref = poles(a,off)
        q = LT.linked_two_height_charge(lo,hi,μ,t,w)
        @test norm(q.by_ring-ref,1)<1e-10
        @test abs(q.number-sum(ref))<1e-10
        @test q.physical_validation===:pending && q.method===:two_height
        @test q.profile==vec(sum(q.by_ring;dims=2))
        # Сдвиг только одной линии нарушает общность меры.
        bad = (;lo...,spectrum=circshift(lo.spectrum,(0,1,0)))
        @test norm(LT.linked_two_height_charge(bad,hi,μ,t,w).by_ring-ref,1)>1.e-4
        # Занятость и скачок разделены, физический остаток не исчезает.
        FA = fill(.03,3,2)
        change = [.01 -.01; .02 -.02; .03 -.03]
        c = LT._spectral_kinetic(q,FA+change,FA)
        @test norm(c.by_ring-(ref+change),1)<1e-10
        @test c.direct_number≈sum(FA)
        @test c.remainder_L1≈.12
        @test c.raw_L1>1e-4
    end
    lo,hi,μ,t,w,_ = poles((5.25,5.75))
    estimate(l=lo,h=hi;temp=t,weights=w) = LT.linked_two_height_charge(l,h,μ,temp,weights)
    @test_throws ArgumentError estimate(hi,lo)
    @test_throws ArgumentError estimate(hi,hi)
    @test_throws ArgumentError estimate(;temp=0.)
    @test_throws ArgumentError estimate(;temp=NaN)
    @test_throws ArgumentError estimate(;temp=.1)
    @test_throws ArgumentError estimate(;weights=[.1,-.1])
    @test_throws DimensionMismatch estimate(;weights=[1.])
    @test_throws DimensionMismatch estimate((;lo...,spectrum=lo.spectrum[:,2:end,:]))
    @test_throws ArgumentError estimate((;lo...,rule=(;lo.rule...,step=.13)))
    @test_throws ArgumentError estimate((;lo...,rule=(;lo.rule...,phase=1.)))
    @test_throws ArgumentError estimate((;lo...,rule=(;lo.rule...,y=5.13)))
    @test_throws ArgumentError estimate((;lo...,spectrum=-lo.spectrum))
    @test_throws ArgumentError estimate((;lo...,spectrum=NaN .* lo.spectrum))
end
end
