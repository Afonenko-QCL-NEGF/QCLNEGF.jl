module LinkedModularScatterTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

const budget = 2^23
const la_opts = (;cutoff=3.5u"meV",order=20,phase_limit=6.,nangle=8,workers=2)
const tol = 2e-11 # Запас на проекции, свёртки и суммирование по двум кольцам и 81 энергии.

function build(c;g=c.g,lo=true,ifr=true,interface=:local_product,kwargs...)
    options = (;lo_longitudinal=lo ? :continuum : :axis,interface=ifr ? interface : :amplitude)
    return LT.linked_modular_kernels(c.phys,c.s,g,c.profiles;
        max_bytes=budget,lo,ifr,la_options=la_opts,reference_options=options,kwargs...)
end

# Две независимые положительно определённые линии с комплексной когерентностью.
function occupation(op,phase)
    X = zeros(ComplexF64,op.nz,op.nz,op.ne,op.nk)
    for k in 1:op.nk, e in 1:op.ne
        u = [.4k+sin(.17e0*e+phase),cis(.21e0*e-k),cos(.07e0*e+phase)+.2im]
        X[:,:,e,k] .= u*u'+.1I
    end
    return X
end

# Независимый прежний маршрут с проекцией в раму и упаковкой эрмитовых блоков.
@views function compare_packed(v,L,P,result)
    Q = v.coordinate_frame
    r,ne,nk = size(Q,2),size(L,3),size(L,4)
    packed = zeros(r^2,2,ne,nk)
    for (a,X) in enumerate((L,P)), k in 1:nk, e in 1:ne
        LT.pack_hermitian!(packed[:,a,e,k],Q'*X[:,:,e,k]*Q)
    end
    expected = zeros(r^2,2,ne,nk,5)
    LT.scatter_packed!(expected,packed,v;tile=11,workers=1)
    actual = similar(expected)
    for (c,part) in enumerate(result.by_channel)
        for (a,X) in enumerate((part.n,part.p)), k in 1:nk, e in 1:ne
            LT.pack_hermitian!(actual[:,a,e,k,c],Q'*X[:,:,e,k]*Q)
        end
        for a in 1:2
            @test actual[:,a,:,:,c] ≈ expected[:,a,:,:,c] rtol=tol
        end
    end
end

# Первый момент электрона из событий между нижней и верхней энергиями.
# Меры двух колец входят симметрично. Берём исходные, несгруппированные
# матрицы и вычисляем коэффициенты из температуры, без карты сдвигов Solver.
@views function event_power(v,L,P,channel)
    la = v.la
    optical = channel===:LO
    optical || channel===:acoustic || return 0.
    jumps = optical ? (la.stride:la.stride) : (1:length(la.emission)-1)
    power = 0.
    for m in jumps
        u = m*la.step
        bose = inv(expm1(u/la.kT))
        strength = optical ? 1. : u/(2la.kT)
        for i in eachindex(v.weights_k), j in eachindex(v.weights_k)
            pair = min(i,j)+max(i,j)*(max(i,j)-1)÷2
            C = optical ? v.lo_covariance[:,:,i,j] : la.covariance[:,:,m+1,pair]
            d = u*strength*v.weights_k[i]*v.weights_k[j]
            for low in 1:size(L,3)-m
                high = low+m
                up = real(dot(P[:,:,high,j],C.*L[:,:,low,i]))
                down = real(dot(P[:,:,low,i],C.*L[:,:,high,j]))
                power += d*(bose*up-(1+bose)*down)
            end
        end
    end
    return power
end

@views function balance(op,L,P,part)
    number = power = scale = 0.
    for k in 1:op.nk, e in 1:op.ne
        gain = op.wk[k]*real(dot(part.n[:,:,e,k],P[:,:,e,k]))
        loss = op.wk[k]*real(dot(part.p[:,:,e,k],L[:,:,e,k]))
        number += gain-loss
        power += op.en[e]*(gain-loss)
        scale += abs(gain)+abs(loss)
    end
    @test abs(number)<=tol*scale
    return power,tol*maximum(abs,op.en)*scale
end

function check_thermal(op,L)
    f = reshape([inv(1+exp((E-.02)/op.kT)) for E in op.en],1,1,:,1)
    b = 1 .- f
    y = LT.linked_modular_scatter(op,f.*L,b.*L)
    for part in y.by_channel
        @test b.*part.n ≈ f.*part.p rtol=tol
        for X in (part.n,part.p)
            @test all(eachslice(X;dims=(3,4))) do A
                norm(A-A')<=tol*norm(A) && eigmin(Hermitian(A))>=-tol*norm(A)
            end
        end
    end
end

@views function disk_reference(op,v,L,P)
    w = op.wk
    a = w./sum(w)
    C = sum(a[i]*a[j]*v.lo_covariance[:,:,i,j] for i in 1:op.nk,j in 1:op.nk)
    input(X,e) = sum(w[i]*X[:,:,e,i] for i in 1:op.nk)
    n,p = zeros(ComplexF64,size(L)),zeros(ComplexF64,size(L))
    N = inv(expm1(op.stride*op.step/op.kT))
    for k in 1:op.nk, low in 1:op.ne-op.stride
        high = low+op.stride
        n[:,:,low,k] .+= (1+N).*C.*input(L,high)
        n[:,:,high,k] .+= N.*C.*input(L,low)
        p[:,:,low,k] .+= N.*C.*input(P,high)
        p[:,:,high,k] .+= (1+N).*C.*input(P,low)
    end
    return (;n,p)
end

@testset "Модульная свёртка в исходных координатах" begin
    c = joint_problem(;interface=:local_product)
    v = c.p.v
    op = build(c)
    @test op.channels==LT.COLLISION_CHANNELS
    @test op.step≈v.la.step && op.stride==v.la.stride && op.kT≈c.args.thermal_energy
    @test op.wk==v.weights_k && op.en==c.g.ε && op.widths==c.g.wˣ
    @test op.shifts==[0,1,2,3,4,20] && all(iszero,op.la_opened_pairs)
    L,P = occupation(op,.1),occupation(op,1.3)
    y = LT.linked_modular_scatter(op,L,P;workers=2)
    @test keys(y.by_channel)==op.channels
    compare_packed(v,L,P,y)
    check_thermal(op,L)
    for (channel,part) in pairs(y.by_channel)
        @test !iszero(part.n) && !iszero(part.p)
        power,limit = balance(op,L,P,part)
        @test abs(power-event_power(v,L,P,channel))<=limit
    end
    @test y.n≈sum(part.n for part in y.by_channel) rtol=tol
    @test y.p≈sum(part.p for part in y.by_channel) rtol=tol

    # Повторный вход через готовые, ещё не сгруппированные ядра.
    cached(;kw...) = LT.linked_modular_kernels(v;max_bytes=budget,kw...)
    direct = LT.linked_modular_scatter(cached(),L,P;channels=false)
    @test isnothing(direct.by_channel)
    @test direct.n≈y.n rtol=tol
    @test direct.p≈y.p rtol=tol
    amplitude = joint_problem(;interface=:amplitude)
    u = build(amplitude;interface=:amplitude)
    compare_packed(amplitude.p.v,L,P,LT.linked_modular_scatter(u,L,P))

    @testset "Средние по кольцам и диагональ до проекции" begin
        disk = cached(;la=:off,impurity=false,alloy=false,ifr=false,lo_groups=1)
        z = LT.linked_modular_scatter(disk,L,P)
        @test keys(z.by_channel)==(:LO,) && disk.shifts==[20]
        ref = disk_reference(disk,v,L,P)
        @test z.n≈ref.n rtol=tol
        @test z.p≈ref.p rtol=tol
        one = cached(;lo_groups=1,other_groups=1)
        grouped = LT.linked_modular_scatter(one,L,P)
        compare_packed(LT.group_radial_kernels!(deepcopy(v),1),L,P,grouped)
        split = cached(;lo_groups=2,other_groups=1)
        mixed = LT.linked_modular_scatter(split,L,P)
        check_thermal(split,L)
        diagonal = cached(;lo_groups=2,other_groups=1,covariance=:diagonal)
        d = LT.linked_modular_scatter(diagonal,L,P)
        check_thermal(diagonal,L)
        for (name,part) in pairs(mixed.by_channel)
            source = name===:LO ? y.by_channel.LO : grouped.by_channel[name]
            @test part.n≈source.n rtol=tol
            @test part.p≈source.p rtol=tol
            balance(split,L,P,part)
            for tag in (:n,:p)
                X,Y = part[tag],d.by_channel[name][tag]
                @test all(issubset_diag -> isdiag(issubset_diag),eachslice(Y;dims=(3,4)))
                @test all(isapprox(diag(A),diag(B);rtol=tol) for (A,B) in
                    zip(eachslice(X;dims=(3,4)),eachslice(Y;dims=(3,4))))
            end
        end
        @test d.by_channel.alloy.n≈mixed.by_channel.alloy.n rtol=tol
        Q = [1. 1.;1. -1.;0. 1.]
        Q = Matrix(qr(Q).Q)[:,1:2]
        @test !isdiag(Q'*d.n[:,:,40,1]*Q)
    end

    @testset "Упругая LA с той же конечной отсечкой" begin
        mask = (;lo=false,la=:elastic_cutoff,impurity=false,alloy=false,ifr=false,
            lo_groups=1,other_groups=1,covariance=:diagonal)
        E0 = build(c;mask...)
        @test E0.channels==(:acoustic,) && E0.shifts==[0] && E0.stride==0
        @test length(E0.terms)==1 && size(only(E0.terms).covariance)==(3,1,1,1)
        elastic = LT.linked_modular_scatter(E0,L,P)
        power,limit = balance(E0,L,P,elastic)
        @test abs(power)<=limit
        w = E0.wk
        expected = zeros(op.nz)
        for i in 1:op.nk, j in 1:op.nk
            pair = min(i,j)+max(i,j)*(max(i,j)-1)÷2
            A = dropdims(sum(v.la.covariance[:,:,:,pair];dims=3);dims=3)
            expected .+= w[i]*w[j]/sum(w)^2 .* diag(A)
        end
        for (X,Y) in ((L,elastic.n),(P,elastic.p)), e in (1,39,81)
            input = sum(w[k]*diag(X[:,:,e,k]) for k in eachindex(w))
            @test Y[:,:,e,1]≈Diagonal(expected.*input) rtol=tol
            @test Y[:,:,e,1]==Y[:,:,e,2]
        end
        # Ни нецелая LO на этом окне, ни отсутствие профилей выключенных
        # каналов не должны мешать чистой LA.
        g = deepcopy(c.g)
        g.ε .= 1.07 .* g.ε .+ .331
        shifted = LT.linked_modular_kernels(c.phys,c.s,g,nothing;
            mask...,max_bytes=budget,la_options=la_opts)
        @test shifted.step≈1.07*E0.step && shifted.en==g.ε
        @test_throws ArgumentError build(c;g)
    end

    @testset "Отрицательные контроли" begin
        @test_throws ArgumentError cached(;la=:elastic)
        @test_throws ArgumentError cached(;covariance=:basis)
        @test_throws ArgumentError cached(;lo_groups=3)
        @test_throws ArgumentError cached(;other_groups=0)
        @test_throws ArgumentError cached(;lo=false,la=:off,impurity=false,alloy=false,ifr=false)
        @test_throws ArgumentError LT.linked_modular_kernels(v;max_bytes=1)
        @test_throws ArgumentError LT.linked_modular_kernels(amplitude.p.v;max_bytes=budget,covariance=:diagonal)
        @test_throws ArgumentError LT.linked_modular_kernels(
            LT.group_radial_kernels!(deepcopy(v),1);max_bytes=budget)
        @test_throws DimensionMismatch LT.linked_modular_scatter(op,L[:,:,2:end,:],P)
        @test_throws ArgumentError LT.linked_modular_scatter(op,L,P;workers=0)
        bad = copy(P)
        bad[1,2,1,1] += .2im
        @test_throws ArgumentError LT.linked_modular_scatter(op,L,bad)
        bad[1,2,1,1] = NaN
        @test_throws ArgumentError LT.linked_modular_scatter(op,L,bad)
        for key in (:x,:ε,:wᵏ)
            g = deepcopy(c.g)
            a = getproperty(g,key)
            a[1] = key===:wᵏ ? 0. : a[1]+.0001
            @test_throws ArgumentError build(c;g)
        end
        broken = deepcopy(v)
        broken.lo_covariance[1,1,1,2] *= 2
        @test_throws ArgumentError LT.linked_modular_kernels(broken;max_bytes=budget)
        # Не читать специально нарушенную ковариацию выключенного канала.
        @test !(:LO in LT.linked_modular_kernels(broken;max_bytes=budget,lo=false).channels)
        broken = deepcopy(v)
        broken.la.absorption[2] *= 1.01
        @test_throws ArgumentError LT.linked_modular_kernels(broken;max_bytes=budget)
        broken = deepcopy(v)
        broken.impurity_covariance[1,1,1,1] = -1.
        @test_throws ArgumentError LT.linked_modular_kernels(broken;max_bytes=budget)
    end
end
end
