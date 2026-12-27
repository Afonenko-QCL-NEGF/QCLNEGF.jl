module LinkedModularSharedTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# До сравнения фиксируем постановку. На нижней линии M=13 энергий и
# N=9 входных блоков. Вне них исчезают n,p и вся Σ, включая ReΣ.
# Шаг 1/32 и все энергии заданы в E₀ и точно представимы в Float64.
# При |s|=3 классы имеют 5,4,4 центра. В каждом есть ещё два периода
# до физического торца с обеих сторон. Наклон H равен V*(1/2−x−m).
# Крайние периоды не соединены. При s=0 один центр и пять периодов
# используют один и тот же источник. Плотности и токи сравниваются
# до спина, весов колец, интегрирования по энергии и перевода единиц.
const step = 1/32
const margin = 2
const en = collect(.5 .+ (0:8).*step)
const grid = first(en) .+ (-margin:length(en)+margin-1).*step

function fixture()
    layers = [Layer(d=d*u"nm",material=:AlGaAs,x_Al=al,Eᶜ=edge*u"meV",mᶻᵣ=m,
        m_parallelᵣ=mp,εᵣ=12.9,doped=doped) for (d,al,edge,m,mp,doped) in
        ((3.7,.25,210.,.085,.102,false),(5.2,0.,0.,.067,.071,true),(4.1,.1,80.,.075,.084,false))]
    defaults = reference_parameters(;V_period=0u"mV",Tᴸ=140u"K")
    changes = (;layers,z₀=0u"nm",E_ref=10u"meV",interfaces=[0.,3.7,8.9].*u"nm")
    p = PhysicalParameters((get(changes,k,getproperty(defaults,k)) for k in fieldnames(PhysicalParameters))...)
    s = ScaleSystem()
    n = NumericalParameters(;N_z=11,N_b=2,P_basis=1,N_k=3,N_E=41,N_φ=8,N_qz=13,
        spatial_layer_cells=[3,4,4],E_min=-0.3u"eV",E_max=0.5u"eV",M_E=0.04u"eV",
        k_max=0.25u"nm^-1",qz_max=4u"nm^-1",η_seed=0.5u"meV")
    g = build_grids(p,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,4,8,12]]-[0.,3.7,8.9,13.])<=16eps(Float64)*13
    @test maximum(abs,faces[[1,4,8]]-ustrip.(u"nm",p.interfaces))<=16eps(Float64)*13
    profiles = LT.linked_sheet_profiles(p,n,s,g,6.1u"nm")
    geo,_ = LT.linked_reference_geometry(p,n,s,g,profiles;
        local_rank=n.N_z,projection_tolerance=1e-12,coordinates=true)
    chain = LT.linked_bdd_chain(p,n,s,g,profiles,geo;periods=5)
    @test isone(chain.frame) && chain.left!=chain.right
    return chain
end

# Асимметричные положительные источники и дисперсия постоянных ячеек.
# Внешние значения ReΣ определены отдельно, чтобы различать нулевое
# продолжение всей Σ и обнуление одной только ширины Γ.
function sources(c)
    nz,nk = size(c.diagonal)
    n = zeros(ComplexF64,nz,nz,length(en),nk)
    p = similar(n)
    full = zeros(ComplexF64,nz,nz,length(grid),nk)
    for k in 1:nk,q in eachindex(en)
        a = [.033cis(.7i+.13q)+.006k for i in 1:nz]
        b = [.023cis(.2i-.4q)-.004im*k for i in 1:nz]
        n[:,:,q,k] .= a*a'+(.026+.004q+.005k)*I
        p[:,:,q,k] .= b*b'+(.084-.002q+.003k)*I
        Γ = n[:,:,q,k]+p[:,:,q,k]
        for j in eachindex(grid)
            d = j-margin-q
            pv = (log(abs(d+.5))-log(abs(d-.5)))/(2π)
            full[:,:,j,k] .+= complex(pv,iszero(d) ? -.5 : 0.) .* Γ
        end
    end
    sigma = full[:,:,margin+1:end-margin,:]
    return (;n,p,sigma,full)
end

function legacy(c,U,s,sigma,n,p)
    f = fill(.5,size(n,3))
    src = (;n,p,f,fb=1 .- f)
    return LT._field_chain(c,LT._field_frame(c),complex.(grid),sigma,U,step,s,1;
        sources=src,shared_contacts=true)
end

function modular(c,U,s,sigma,n,p,backend)
    extra = (length(grid)-size(n,3))÷2
    energies = collect(grid[1+extra:end-extra])
    line = LT.linked_modular_line(c,energies,step,s;modes=0,periods=c.periods,
        phases=17,tails=0,backend,margin=extra,workers=1)
    @test line.z==grid
    @test sort([space.periods for space in line.spaces]) == (iszero(s) ? [5] : [8,9])
    return LT.linked_modular_green(line,U,sigma,n,p;balance=true)
end

function compare(c,obs,old,n,p,s)
    nz,nk = size(c.diagonal)
    M = length(grid)
    extra = (M-size(n,3))÷2
    @test size(obs.G)==size(obs.L)==size(obs.P)==(nz,nz,M,nk)
    @test size(obs.face_current)==(nz+1,M,nk)
    @test maximum(obs.residual)<1e-10
    @test maximum(abs,obs.excluded)<2e-10
    @test maximum(abs,obs.continuity)<2e-10
    # Допуск учитывает разный порядок исключения почти свободных
    # сторон цепи. При пустых источниках в нуле A,L,P исчезают,
    # и сравнивать относительный скачок на этих узлах нельзя.
    tol = 2e-10
    for k in 1:nk,e in 1:M
        G,L,P = obs.G[:,:,e,k],obs.L[:,:,e,k],obs.P[:,:,e,k]
        faces = obs.face_current[:,e,k]
        @test G ≈ old.green[:,:,e,k] rtol=tol atol=2e-11
        @test diag(G) ≈ old.diagonal[:,e,k] rtol=tol atol=2e-11
        @test diag(G,1)-diag(G,-1) ≈ old.anti[:,e,k] rtol=tol atol=2e-11
        @test im*(G-G') ≈ L+P rtol=tol atol=2e-10
        for (X,Y) in zip((L,P),old.kinetics)
            @test X ≈ Y.green[:,:,e,k] rtol=tol atol=2e-11
            @test real.(diag(X)) ≈ Y.density[:,e,k] rtol=tol atol=2e-11
            @test imag.(diag(X,1)) ≈ Y.flow[2:end-1,e,k] rtol=tol atol=2e-11
        end
        flow = old.kinetics[1].flow[:,e,k]
        ref = 2 .* [-flow[1];c.links .* flow[2:end-1];flow[end]]
        @test faces ≈ ref rtol=tol atol=2e-10
        q = e-extra
        collision = q in axes(n,3) ?
            real(dot(n[:,:,q,k],P)-dot(p[:,:,q,k],L)) : 0.
        @test faces[end]-faces[1] ≈ collision rtol=tol atol=2e-10
        @test sum(obs.collision[:,e,k]) ≈ collision rtol=tol atol=2e-10
        if s!=0 && 1<=e+s<=M
            @test faces[end] ≈ obs.face_current[1,e+s,k] rtol=tol atol=2e-10
        end
    end
end

@testset "Полная кинетика общей цепи на всей нижней линии" begin
    c = fixture()
    U = collect(range(-.023,.019;length=length(c.x)))
    (;n,p,sigma,full) = sources(c)
    outer = [1,2,12,13]
    @test !iszero(full[:,:,outer,:])
    for s in (-3,0,3)
        old = legacy(c,U,s,sigma,n,p)
        for backend in (:direct,:band)
            obs = modular(c,U,s,sigma,n,p,backend)
            compare(c,obs,old,n,p,s)
            # Во внешней полосе нет своей инжекции. При ненулевом
            # сдвиге туда могут приходить обе кинетики от соседей.
            @test iszero(obs.L[:,:,outer,:]) == iszero(s)
            @test iszero(obs.P[:,:,outer,:]) == iszero(s)
        end
    end

    # Если явно добавить два нулевых блока с каждой стороны и снять
    # margin, торцы и решение сохраняются. Продолжение только ReΣ
    # при тех же нулевых инжекциях меняет задачу и проверяется отдельно.
    function extend(X)
        Y = zero(full)
        Y[:,:,margin+1:end-margin,:] .= X
        return Y
    end
    s = -3
    nn,pp = extend(n),extend(p)
    base = modular(c,U,s,sigma,n,p,:band)
    same = modular(c,U,s,extend(sigma),nn,pp,:band)
    for name in (:G,:L,:P,:face_current)
        @test getproperty(base,name) ≈ getproperty(same,name) rtol=2e-11 atol=2e-11
    end
    extended = modular(c,U,s,full,n,p,:band)
    compare(c,extended,legacy(c,U,s,full,nn,pp),nn,pp,s)
    @test norm(extended.G[:,:,outer,:]-base.G[:,:,outer,:])>1e-7
    invalid = copy(full)
    invalid[1,1,1,1] -= .01im
    @test_throws ArgumentError modular(c,U,s,invalid,n,p,:band)

    # Дополнительные |s| центров с каждой стороны заменяют один
    # внешний период того же класса. При h=1 вместо h=2 торцы остаются
    # на месте, а внутренние физические срезы должны сохраниться.
    d = abs(s)
    line = LT.linked_modular_line(c,en,step,s;periods=c.periods-2,margin=margin+d)
    retained = d+1:length(grid)+d
    @test line.z[retained]==grid
    @test sort([space.periods for space in line.spaces])==[8,9]
    moved = LT.linked_modular_green(line,U,sigma,n,p)
    for name in (:G,:L,:P)
        @test getproperty(moved,name)[:,:,retained,:] ≈ getproperty(base,name) rtol=2e-11 atol=2e-11
    end
    @test moved.face_current[:,retained,:] ≈ base.face_current rtol=2e-11 atol=2e-11
end
end
