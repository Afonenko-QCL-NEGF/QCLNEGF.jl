module MatsubaraScatteringTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

const KT = .1
const LO = .2

# Искусственная сетка, без материалов или решения слоистой структуры.
# Две неравные меры колец, две независимые пробы границ, три сдвига LA.
function setup(;voltage=0.,phase=0.,groups=3,lo_type=Float64)
    q = ComplexF64[1 1; 1 -1; -1 1; 1 1]/2
    q[:,1] .*= cis(phase)
    wk = [.03,.17]
    en = collect(range(-.5,.5;length=41))
    transfer = LT._thermal_transfers(en,LO)
    h = first(transfer.weights)
    interface = [.4 .6 0. 0.;0. 0. .8 -.2]
    strength = [.03 .01;.01 .02]
    alloy = [.01,.013,.022,.005]
    C = zeros(4,4,groups+1,3)
    lo,imp = zeros(4,4,2,2),zeros(4,4,2,2)
    for (a,(i,j)) in enumerate(((1,1),(1,2),(2,2)))
        for m in 0:groups
            x = [1.,.3cos(a+m),-.6sin(m+2a),.4]
            C[:,:,m+1,a] .= (.002a/(m+1)).*(I+x*x')
        end
        x,y = [.2,.3,-.4a,.7],[.1a,.5,.4,.6]
        lo[:,:,i,j] .= lo[:,:,j,i] .= .027 .*(I+x*x')
        imp[:,:,i,j] .= imp[:,:,j,i] .= .012 .*(I+y*y')
    end
    v = LT.LocalCollisionKernels(q,wk,zeros(4),alloy,interface,strength,
        lo_type.(lo),imp,transfer.plus,transfer.minus,inv(expm1(LO/KT)))
    energies = collect(0:groups).*h
    d = energies[2:end]./KT
    plus = [.5;d./(-2 .* expm1.(-d))]
    minus = [.5;d./(2 .* expm1.(d))]
    E = .1*1.602176634e-19
    physical = (1e-18,5317.,5000.,KT*E/1.380649e-23,E,1e-8,LO*E)
    la = LT.InelasticLA(q,wk,en,[.125,.375,.625,.875],fill(.25,4),[.1,.2],
        physical,8,16,5.,transfer.n,1,KT,h,(groups-.25)*h,:cell,plus,minus,C)
    v = LT.with_inelastic_la(v,la)
    W = kron(Matrix{Float64}(I,3,3),q)
    p = LT._linked_problem(Val(:centers),en,transfer.weights,wk,W,2,[-1,0,1],voltage,1,
        zeros(ComplexF64,6,6,2),ones(5,2),zeros(ComplexF64,2,2,2,5),v;
        spin_degeneracy=2,current_scale=1.,density_scale=1.,target_dimless=.05)
    return (;p,q=real.(q),wk,interface,strength,alloy,C,lo,imp,energies)
end

function lines(k)
    s,c = sincos(.31k)
    basis = [1. 0. c -s;0. 1. s c]
    return [(-.31,[1.,0.]),(0.,[0.,1.]),(.087,basis[:,3]),(.31k,basis[:,4])]
end

function spectral_input(omega)
    G = zeros(ComplexF64,2,2,length(omega),2)
    for k in 1:2, (i,w) in enumerate(omega), (x,u) in lines(k)
        G[:,:,i,k] .+= .5 .*(u*u')./(im*w-x)
    end
    return G
end

# Прямой спектральный расчёт. Используются исходные веса линий, статистика
# Ферми и Бозе, без матриц переноса и без пространственных операций решателя.
function reference(x,omega;fixed=1.,flip=false,omit_static=false)
    S = zeros(ComplexF64,2,2,length(omega),2,5)
    Q = x.q
    for target in 1:2, source in 1:2, (energy,u) in lines(source)
        pair = source==target ? 2source-1 : 2
        f = inv(1+exp(energy/KT))
        v = Q*u
        project(C) = Q'*(C.*(v*v'))*Q
        factor = .5x.wk[source]
        for (i,w) in enumerate(omega)
            z = im*w-energy
            function phonon(shift)
                nb = inv(expm1(shift/KT))
                d = flip ? -shift : shift
                return (nb+f)/(z+d)+(nb+1-f)/(z-d)
            end
            lo = phonon(LO)*project(x.lo[:,:,source,target])
            la = (omit_static ? 0. : fixed/z)*project(x.C[:,:,1,pair])
            for j in 2:length(x.energies)
                shift = x.energies[j]
                la += (shift/(2KT)*phonon(shift))*project(x.C[:,:,j,pair])
            end
            imp = (fixed/z)*project(x.imp[:,:,source,target])
            face = x.interface*Q
            ifr = (fixed/z*x.strength[source,target])*(face'*Diagonal(abs2.(face*u))*face)
            alloy = (fixed/z)*(Q'*Diagonal(x.alloy.*abs2.(v))*Q)
            for (a,value) in enumerate((lo,la,imp,ifr,alloy))
                S[:,:,i,target,a] .+= factor.*value
            end
        end
    end
    return S
end

function deviation(y,z)
    blocks(a) = eachslice(a;dims=(3,4,5))
    return maximum(norm(a-b)/max(1.,norm(a),norm(b)) for (a,b) in zip(blocks(y),blocks(z)))
end

@testset "Пять каналов на независимых спектральных линиях" begin
    x = setup()
    @test LT.COLLISION_CHANNELS==(:LO,:acoustic,:impurity,:IFR,:alloy)
    for (grid,dest) in ((:standard,nothing),(:refined,nothing),(:standard,[0,2,6,36,1594521,9]))
        op = LT._matsubara_scattering(x.p,LO,KT;grid,dest_indices=dest)
        t = op.transfer
        G = spectral_input(t.omega)
        Gdest = isnothing(dest) ? nothing : spectral_input(t.dest_omega)
        saved = deepcopy((G,Gdest))
        S = LT._matsubara_scatter(op,G;Gdest,workers=1)
        @test (G,Gdest)==saved
        @test size(S)==(2,2,length(t.dest_omega),2,5)
        @test all(issymmetric,eachslice(S;dims=(3,4,5)))
        @test minimum(Y->eigmin(Symmetric(-imag.(Y))),eachslice(S;dims=(3,4,5)))>=-1e-14
        exact = reference(x,t.dest_omega)
        @test deviation(S,exact)<1e-12
        for (y,z) in zip(eachslice(S;dims=5),eachslice(exact;dims=5))
            @test norm(y-z)/norm(z)<1e-10
        end
        @test deviation(S,reference(x,t.dest_omega;flip=true))>1e-5
        @test deviation(S,reference(x,t.dest_omega;omit_static=true))>1e-5
        @test deviation(S,2exact)>1e-5
        if !isnothing(dest)
            @test_throws ArgumentError LT._matsubara_scatter(op,G;workers=1)
            @test_throws DimensionMismatch LT._matsubara_scatter(op,G;Gdest=G,workers=1)
            # Упругие члены и LA₀ меняются с независимой Gdest.
            # Положительные сдвиги вычисляются на прежнем G.
            Y = LT._matsubara_scatter(op,G;Gdest=.7Gdest,workers=1)
            @test deviation(Y,reference(x,t.dest_omega;fixed=.7))<1e-12
            @test Y[:,:,:,:,1]==S[:,:,:,:,1]
            @test !isapprox(Y[:,:,:,:,2],S[:,:,:,:,2])
            @test Y[:,:,:,:,3:5] ≈ .7S[:,:,:,:,3:5] rtol=1e-13
        end
    end
end

@testset "Отказ от несовместимого или повреждённого входа" begin
    x = setup()
    build(p=x.p;kw...) = LT._matsubara_scattering(p,LO,KT;kw...)
    @test_throws ArgumentError build(setup(;phase=.1).p)
    @test_throws ArgumentError build(setup(;voltage=.025).p)
    @test_throws ArgumentError LT._matsubara_scattering(x.p,LO,.11)
    @test_throws ArgumentError LT._matsubara_scattering(x.p,LO,0.)
    @test_throws ArgumentError LT._matsubara_scattering(x.p,.19,KT)
    @test_throws ArgumentError build(;grid=:unknown)
    @test_throws ArgumentError build(;dest_indices=[0,0])
    for change in (p->(p.const_by_channel[1]=.1),p->(p.v.acoustic[1]=1.),
            p->(p.v.la.emission[2]*=1.1),p->(p.v.interface_pair[1,2]*=2),
            p->(p.v.lo_covariance[1,1,1,2]*=2),p->(p.v.la.covariance[1]=-1.),
            p->(p.v.impurity_covariance[1]=NaN),p->(p.weights[2,1]*=.9))
        p = deepcopy(x.p)
        change(p)
        @test_throws ArgumentError build(p)
    end
    op = build()
    G = spectral_input(op.transfer.omega)
    @test iszero(LT._matsubara_scatter(op,zero(G);workers=1))
    @test_throws ArgumentError LT._matsubara_scatter(op,G;workers=0)
    @test_throws DimensionMismatch LT._matsubara_scatter(op,G[:,:,:,1:1])
    @test_throws DimensionMismatch LT._matsubara_scatter(op,real.(G))
    # Эрмитово сопряжение влечёт другой знак мнимой внедиагональной части.
    G[1,2,1,1] = conj(G[2,1,1,1])
    @test_throws ArgumentError LT._matsubara_scatter(op,G)
    G[1,2,1,1] = NaN
    @test_throws ArgumentError LT._matsubara_scatter(op,G)
end

@testset "Погрешность симметричной квадратуры продольного импульса LO" begin
    # Парные точки ±qz дают вещественную ковариацию. После сложения
    # комплексных фаз на конечной сетке остаются ошибки округления.
    x = setup(;lo_type=ComplexF64)
    C = x.p.v.lo_covariance
    C[1,2,:,:] .+= 5e-17im
    C[2,1,:,:] .-= 5e-17im
    op = LT._matsubara_scattering(x.p,LO,KT)
    G = spectral_input(op.transfer.omega)
    S = LT._matsubara_scatter(op,G;workers=1)
    @test deviation(S,reference(x,op.transfer.omega))<1e-12
    C[1,2,1,1] += .0004im
    C[2,1,1,1] -= .0004im
    @test_throws ArgumentError LT._matsubara_scattering(x.p,LO,KT)
end

@testset "Сжатие положительных LA проверяется на фактической матрице G" begin
    x = setup(;groups=18)
    for dest in (nothing,[0,2,6,36,1594521,9])
        op = LT._matsubara_scattering(x.p,LO,KT;dest_indices=dest,compress=true)
        t = op.transfer
        G = spectral_input(t.omega)
        Gdest = isnothing(dest) ? nothing : spectral_input(t.dest_omega)
        controls = NamedTuple[]
        observe = event->push!(controls,event)
        D = LT._matsubara_scatter(op,G;Gdest,workers=1,direct=true,observe)
        S = LT._matsubara_scatter(op,G;Gdest,workers=1,observe)
        @test length(controls)==2
        @test controls[1]==(;mode=:direct,bound=0.,groups=18,used_groups=18)
        event = last(controls)
        @test event.mode===:compressed && 0≤event.bound≤1e-14
        @test event.used_groups<event.groups==18
        @test deviation(S,D)<1e-12
        @test deviation(S,reference(x,t.dest_omega))<1e-12
        @test norm(S[:,:,:,:,2]-D[:,:,:,:,2])/norm(D[:,:,:,:,2])<1e-10
        @test S[:,:,:,:,[1,3,4,5]]==D[:,:,:,:,[1,3,4,5]]

        # Локальная ошибка вне семейства гладких спектральных линий.
        perturbed = copy(G)
        column = argmax(abs.(op.compression.errors[1]))[2]
        perturbed[1,1,column,1] += 3.
        actual = LT._matsubara_scatter(op,perturbed;Gdest,workers=1,observe)
        @test last(controls).mode===:fallback && last(controls).bound>1e-14
        @test last(controls).used_groups==18
        @test actual==LT._matsubara_scatter(op,perturbed;Gdest,workers=1,direct=true)
        # Отказ самой оценки также должен включить полный оператор.
        op.compression.errors[1][1] = NaN
        @test LT._matsubara_scatter(op,G;Gdest,workers=1,observe)==D
        @test last(controls)==(;mode=:fallback,bound=nothing,groups=18,used_groups=18)
    end
end

end
