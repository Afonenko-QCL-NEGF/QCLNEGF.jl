module LinkedAnnularSlicesTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/linked_annular_contacts.jl")

# Малое полное решение без проекций плеч и интеграла через вычеты.
# В первом кольце t лежит в [0,1/4], в цепи пять периодов по два узла.
function rectangle_point(ctx,X,j,E,t)
    (;chain,w,p) = ctx
    H = diagm(1=>repeat([-.047,-.065],5)[1:9])
    H += H'
    H[1,1] += chain.left
    H[end,end] += chain.right
    N = zeros(ComplexF64,10,10)
    P = zero(N)
    R = zero(N)
    for l in -2:2
        z = (5+2l):(6+2l)
        i = j+l*w.stride
        H[z,z] .+= Diagonal([.1+.75t,.2+.9t]+X.U+w.voltage.*([.25,-.25].-l))
        R[z,z] .= X.r[:,:,i,1]
        N[z,z] .= X.n[:,:,i,1]
        P[z,z] .= X.p[:,:,i,1]
    end
    G = inv(E*I-H-R+.5im*(N+P))
    L = G*N*G'
    B = G*P*G'
    z = 5:6
    s = p.spin_degeneracy*w.step/(2π)*(.25/(4π))
    profile = (s/p.target_dimless).*real.(diag(L[z,z]))
    current = (2s*p.current_scale).*[-.065,-.047,-.065].*imag.(diag(L[4:7,4:7],1))
    spectrum = (im*w.step/(2π)).*(G[z,z]-G[z,z]')
    pwr = real(dot(N[z,z],B[z,z])-dot(P[z,z],L[z,z]))
    power = s*p.current_scale*p.energy_scale_eV*(E-w.voltage/2)*pwr
    return (;number=sum(profile),profile,current,spectrum,power)
end

function rectangle_mean(f,rule)
    return mapreduce(LT._resonance_add,eachindex(rule.nodes)) do i
        LT._resonance_scale(f(rule.nodes[i]),.5rule.weights[i])
    end
end

@testset "Ячейка E,κ² при обоих порядках интегрирования" begin
    j = 21
    ctx,X,κ = contact_case(;periods=5,stride=-1)
    for i in axes(X.n,3)
        X.n[:,:,i,:] .*= .25+.04i
        X.p[:,:,i,:] .*= 1.6-.03i
    end
    h = ctx.w.step
    centre = real(ctx.w.lower[j])
    energy(x) = centre+.5h*x
    k2(x) = .125*(1+x)
    re = LT.gauss_rule(12)
    rt = LT.gauss_rule(88)
    direct = rectangle_mean(re) do x
        rectangle_mean(y->rectangle_point(ctx,X,j,energy(x),k2(y)),rt)
    end
    et = rectangle_mean(re) do x
        a = LT.linked_annular_contacts(ctx,X,1,j;κ,at_energy=energy(x))
        @test a.accepted && a.energy==energy(x)
        a.value
    end
    te = rectangle_mean(rt) do y
        LT.linked_annular_reference(ctx,X,1,j;κ,axis=:energy,at_k2=k2(y)).value
    end
    for name in keys(direct), value in (et,te)
        @test norm(value[name]-direct[name])<min(1.e-10,LT._CONTACT_LIMITS[name])
    end
    for axis in (:energy,:k2)
        at = axis===:k2 ? (;at_energy=centre) : (;at_k2=0.)
        a = LT.linked_annular_reference(ctx,X,1,j;κ,axis)
        b = LT.linked_annular_reference(ctx,X,1,j;κ,axis,at...)
        @test a.value==b.value
        @test abs(a.value.number-direct.number)>1.e-9
        for u in (-1.,.55,1.)
            pos = axis===:k2 ? (;at_energy=energy(u)) : (;at_k2=k2(u))
            c = LT.linked_annular_contacts(ctx,X,1,j;κ,axis,pos...)
            r = LT.linked_annular_resolution(ctx,X,1,j;κ,axis,pos...,
                atol=LT._CONTACT_LIMITS,rtol=0.,method=:direct)
            @test c.accepted && r.accepted
            for name in keys(direct)
                @test norm(c.value[name]-r.value[name])<=LT._CONTACT_LIMITS[name]
            end
        end
    end
    for bad in ((;at_k2=.1),(;axis=:energy,at_energy=.2),(;at_energy=NaN),
            (;at_energy=prevfloat(energy(-1.))),(;at_energy=nextfloat(energy(1.))),
            (;axis=:energy,at_k2=-.1),(;axis=:energy,at_k2=nextfloat(.25)),
            (;axis=:energy,at_k2=false),(;at_energy=.2,at_k2=0.))
        @test_throws ArgumentError LT.linked_annular_reference(ctx,X,1,j;κ,bad...)
        @test_throws ArgumentError LT.linked_annular_contacts(ctx,X,1,j;κ,bad...)
        @test_throws ArgumentError LT.linked_annular_resolution(ctx,X,1,j;κ,bad...)
    end
end
end
