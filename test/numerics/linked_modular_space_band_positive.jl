module LinkedModularBandPositiveTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function fixture()
    p = reference_parameters(;V_period=0u"mV",Tᴸ=140u"K")
    s = ScaleSystem()
    n = NumericalParameters(;N_z=17,N_b=2,P_basis=1,N_k=3,N_E=41,N_φ=8,N_qz=13,
        spatial_layer_cells=[2,4,2,4,2,3],E_min=-0.3u"eV",E_max=0.5u"eV",M_E=0.04u"eV",
        k_max=0.5u"nm^-1",qz_max=4u"nm^-1",η_seed=0.5u"meV")
    g = build_grids(p,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,3,7,9,13,15,18]]-[0.,3.26,11.25,13.15,21.55,24.45,29.61])<=16eps(Float64)*30
    @test maximum(abs,faces[[1,3,7,9]]-ustrip.(u"nm",p.interfaces))<=16eps(Float64)*30
    profiles = LT.linked_sheet_profiles(p,n,s,g,22.7u"nm")
    geo,_ = LT.linked_reference_geometry(p,n,s,g,profiles;
        local_rank=n.N_z,projection_tolerance=1e-12,coordinates=true)
    return LT.linked_bdd_chain(p,n,s,g,profiles,geo;periods=3)
end

function injections(space)
    (;nz,periods) = space
    n,p,sigma = ntuple(_->zeros(ComplexF64,nz,nz,periods),3)
    for j in 1:periods,i in 1:nz
        n[i,i,j] = .007+.001i+.003j
        p[i,i,j] = .081-.002i+.001j
        sigma[i,i,j] = .007j-.5im*(n[i,i,j]+p[i,i,j])
        i==nz && continue
        sigma[i,i+1,j] = .014cis(.5i-.7j)
        sigma[i+1,i,j] = conj(sigma[i,i+1,j])
    end
    return (;sigma,n,p)
end

function psd(A)
    @test ishermitian(A)
    values = eigvals(Hermitian(A))
    @test first(values)>=-1e-10*max(maximum(abs,values),floatmin(Float64))
end

@testset "W5 и W8, локальные и дальние источники против полного обращения" begin
    c = fixture()
    U = collect(range(-.023,.019;length=17))
    E,k = .571,2
    # Один блок, неполный последний блок, одиночные блоки без хвостов,
    # два размера перекрытия и оба знака поля. Выходы запрошены с конца.
    for (modes,tails,periods,V) in ((5,1,3,0.),(5,0,6,.031),(8,1,14,-.031),(5,2,17,.031))
        config = (;modes,tails,periods,phases=25)
        space = LT.linked_modular_band_space(c;config...)
        direct = LT.linked_modular_space(c;config...)
        (;sigma,n,p) = injections(space)
        @test LT._modular_positive_sources(n,p,nothing)
        @test LT._modular_positive_bytes(space.plan,space.nz)>0
        args = (k,E,U,V,sigma,n,p)
        opts = (;centres=reverse(space.offsets),balance=true)
        ref = LT.linked_modular_resolvent(direct,args...;opts...)
        out = LT.linked_modular_band_resolvent(space,args...;opts...)
        # Достаточно только выбранного Gᴿ, без какого-либо блока кинетики.
        H = LT._modular_open_hamiltonian(space,k,U,V)
        ops = LT._modular_band_operators(space,E,H,sigma,nothing,nothing,nothing,false)
        chosen = LT._modular_band_selected(ops)
        @test keys(first(chosen.diag))==(:b,)
        positive = LT._modular_band_positive(space,ops,chosen,n,p,nothing)
        for i in eachindex(out)
            j = periods+1-i
            x,y = out[i],ref[i]
            @test x.offset==space.offsets[j]
            for key in (:G,:L,:P,:flow,:flow_p,:current,:density,:density_p)
                @test getproperty(x,key) ≈ getproperty(y,key) rtol=2e-10 atol=2e-11
            end
            for key in (:collision,:excluded,:divergence,:residual)
                @test getproperty(x.balance,key) ≈ getproperty(y.balance,key) rtol=2e-10 atol=2e-11
            end
            @test x.jump<1e-10
            for (key,Y,f) in ((:n,x.L,x.flow),(:p,x.P,x.flow_p))
                state = LT._modular_positive_population(positive,key,j)
                @test state.local_block ≈ Y rtol=2e-12
                @test state.flow ≈ f rtol=2e-12 atol=2e-14
                psd(Y)
            end
            if i>1
                @test x.current[end]==out[i-1].current[1]
                @test x.flow_p[end]==-out[i-1].flow_p[1]
            end
        end
        @test iszero(first(out).flow[end]) && iszero(last(out).flow[1])
    end
end

# Для заданной B=ES−H−Σ решаем систему с двумя физическими точечными
# источниками. Здесь нет отбора блоков, дополнений Шура или QR.
function point_response(space,ops,sites,weights)
    (;nz,periods,plan) = space
    B = zeros(ComplexF64,plan.rank,plan.rank)
    R = zeros(ComplexF64,nz*periods,plan.rank)
    for i in 1:plan.count,j in max(1,i-1):min(plan.count,i+1)
        rows = (i-1)*plan.block+1:min(i*plan.block,plan.rank)
        cols = (j-1)*plan.block+1:min(j*plan.block,plan.rank)
        B[rows,cols] .= LT._modular_band_retarded(ops,i,j)
    end
    for j in 1:periods
        cols,block = LT._modular_band_rows(space,j)
        R[(j-1)*nz+1:j*nz,cols] .= block
    end
    return setprecision(BigFloat,192) do
        A = Complex{BigFloat}.(R)
        response = A*(Complex{BigFloat}.(B)\Matrix(A[sites,:]'))
        map(eachindex(sites)) do k
            v = response[:,k]
            ComplexF64.(BigFloat(weights[k]) .* (v*v'))
        end
    end
end

@testset "Хвосты W8 и оба направления передачи через шов против 192 бит" begin
    c = fixture()
    space = LT.linked_modular_band_space(c;modes=8,periods=13,tails=1,phases=25)
    (;nz,periods) = space
    U = collect(range(-.023,.019;length=nz))
    E,k,V = .571,2,-.019
    n,p,sigma = ntuple(_->zeros(ComplexF64,nz,nz,periods),3)
    for j in 1:periods, i in 1:nz
        sigma[i,i,j] = -.057im
    end
    # Обе физические опоры пересекают стык блоков. Левый источник
    # мал, правый уже субнормален. Их нельзя получить через A−L.
    n[2,2,3] = 0x1p-500
    p[nz-1,nz-1,10] = 0x1p-1040
    sites = [2nz+2,10nz-1]
    weights = [real(n[2,2,3]),real(p[nz-1,nz-1,10])]
    H = LT._modular_open_hamiltonian(space,k,U,V)
    ops = LT._modular_band_operators(space,E,H,sigma,nothing,nothing,nothing,false)
    ref = point_response(space,ops,sites,weights)
    out = LT.linked_modular_band_resolvent(space,k,E,U,V,sigma,n,p;centres=space.offsets)
    @test !iszero(out[3].L) && !iszero(out[10].P)
    for j in 1:periods
        rows = (j-1)*nz+1:j*nz
        for (A,flow,B) in ((out[j].L,out[j].flow,ref[1]),(out[j].P,out[j].flow_p,ref[2]))
            psd(A)
            expected = B[rows,rows]
            @test norm(A-expected)<=2e-9*norm(expected)+512nextfloat(0.)
            if j<periods
                i = last(rows)
                seam = space.geometry.hop*imag(B[i,i+1])
                scale = norm(B[first(rows):i+1,first(rows):i+1])
                @test abs(flow[end]-seam)<=abs(space.geometry.hop)*(2e-9*scale+512nextfloat(0.))
            end
        end
    end
end

@testset "Только неотрицательная физическая диагональ без подрезки" begin
    c = fixture()
    space = LT.linked_modular_band_space(c;modes=8,periods=5,tails=1,phases=25)
    (;n,p) = injections(space)
    @test LT._modular_positive_sources(zero(n),zero(p),nothing)
    @test !LT._modular_positive_sources(n,p,c.frame)
    @test !LT._modular_positive_sources(n,nothing,nothing)
    @test !LT._modular_positive_sources(n,p[:,:,2:end],nothing)
    for (i,j,v) in ((1,1,-nextfloat(0.)),(1,2,nextfloat(0.)),(2,2,im*1e-100),(3,3,Inf))
        bad = copy(n)
        bad[i,j,1] = v
        @test !LT._modular_positive_sources(bad,p,nothing)
        @test !LT._modular_positive_sources(p,bad,nothing)
        @test_throws ArgumentError LT._modular_band_positive(space,nothing,nothing,bad,p,nothing)
    end
    coord = LT.linked_modular_band_plan(c)
    @test iszero(LT._modular_positive_bytes(coord,space.nz))
end
end
