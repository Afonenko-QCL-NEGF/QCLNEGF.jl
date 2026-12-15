module LinkedEquilibriumTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function thermal_chain(; temperature=0.1, phonon=0.2, voltage=0., bose=inv(expm1(phonon/temperature)))
    energy = collect(range(-1.,1.;length=81))
    pair = LT._thermal_transfers(energy,phonon)
    q = ones(ComplexF64,1,1)
    wk = [0.1]
    kernel = LT.LocalCollisionKernels(q,wk,[0.02],[0.005],ones(1,1),fill(0.005,1,1),
        fill(0.01+0im,1,1,1,1),fill(0.005,1,1,1,1),pair.plus,pair.minus,bose)
    modes = Matrix{ComplexF64}(I,3,3)
    h = reshape(ComplexF64[0.1 -0.07 0.;-0.07 0.1 -0.07;0. -0.07 0.1],3,3,1)
    return LT.LinkedProblem(energy,pair.weights,wk,modes,1,[-1,0,1],voltage,1,
        h,fill(-0.07,2,1),zeros(ComplexF64,1,1,1,5),kernel; spin_degeneracy=2,
        current_scale=1.,density_scale=1.,target_dimless=0.05)
end

@testset "One-measure FDT and genuinely free map" begin
    p = thermal_chain()
    @test LT._thermal_pair(50.,0.,1.)[1] > 0
    @test LT._thermal_pair(-50.,0.,1.)[2] > 0
    @test_throws ArgumentError LT._thermal_transfers(p.en,0.201)
    @test_throws ArgumentError LT._thermal_transfers([0.,0.1,0.2,0.4],0.2)
    @test_throws ArgumentError LT._thermal_number(p.en,ones(p.ne),0.1,1000.)
    args = (;thermal_energy=0.1,phonon_energy=0.2)
    controls = (;seed_broadening=0.05,tolerance=1e-8,max_dress=1,free_steps=2)
    @test_throws ArgumentError LT.linked_equilibrium(thermal_chain(;voltage=0.1);args...,controls...)
    @test_throws ArgumentError LT.linked_equilibrium(thermal_chain(;bose=0.);args...,controls...)
    recorded = zeros(p.ne,p.nk)
    mode_sink = (e,k,R,L,U,A) -> (recorded[e,k] = real(L[2,2]))
    out = LT.linked_equilibrium(p;args...,controls...,mode_sink)
    @test sum(recorded.*p.weights) ≈ out.free[end].raw_sheet_cm2 rtol=1e-13
    @test !out.dressed_converged
    @test out.last_dressed.number ≈ p.target_dimless rtol=1e-13
    @test maximum(out.construction.kms_relative) < 1e-12
    @test length(out.free)==2
    for report in out.free
        @test report.r_identity < 1e-12
        @test report.jump_backward < 1e-12
        @test report.r_lesser < 1e-12
        @test maximum(abs,report.current_A_cm2) < 1e-12
        @test maximum(abs,report.fresh.power_to_electrons_W_cm2) < 1e-12
        @test minimum(report.min_psd_relative_L_U_A) ≥ -1e-12
        @test report.closure_A_cm2 < 1e-12
    end
    @test out.free[1].r_number > 1e-8 # charge was not manually restored
    fixed = LT.linked_equilibrium(p;args...,controls...,max_dress=100,eta=0.05)
    @test fixed.dressed_converged
    @test maximum(fixed.free[end].r_sigma_R_L_U) < 1e-8
    @test fixed.free[end].r_K < 1e-8
    @test fixed.free[end].r_number < 1e-8
    @test fixed.free[end].r_lesser < 1e-12
    fast = LT.linked_equilibrium(p;args...,controls...,max_dress=100,eta=0.05,spectral_scatter=true)
    packed = LT.linked_equilibrium(p;args...,controls...,max_dress=100,eta=0.05,
        spectral_scatter=true,packed_vertices=true)
    pair = LT.linked_equilibrium(p;args...,controls...,max_dress=100,eta=0.05,
        spectral_scatter=true,packed_vertices=true,packed_kinetics=true)
    @test pair.dressed_converged
    @test getproperty.(pair.free,:collision_method)==[:packed_pair,:coordinate]
    @test pair.source ≈ fixed.source rtol=1e-12
    @test pair.occupation ≈ fixed.occupation rtol=1e-12
    @test_throws ArgumentError LT.linked_equilibrium(p;args...,controls...,packed_kinetics=true)
    @test packed.dressed_converged
    @test packed.source ≈ fixed.source rtol=1e-12
    @test packed.occupation ≈ fixed.occupation rtol=1e-12
    @test_throws ArgumentError LT.linked_equilibrium(p;args...,controls...,packed_vertices=true)
    @test fast.dressed_converged
    @test fast.source ≈ fixed.source rtol=1e-12
    @test fast.occupation ≈ fixed.occupation rtol=1e-12
    @test fast.last_dressed.μ ≈ fixed.last_dressed.μ atol=1e-13
    @test_throws ArgumentError LT.linked_equilibrium(p;args...,controls...,poisson_interval=3)
    src = copy(fixed.source)
    # Transfer a fraction of holes to electrons, leaving Γ and R unchanged.
    @views src[:,1,:,:,1] .+= 0.01.*src[:,2,:,:,1]
    @views src[:,2,:,:,1] .*= 0.99
    bad = LT.linked_free_step(p,src;args...,chemical_potential=fixed.last_dressed.μ,eta=0.05)
    @test bad.report.r_lesser > 1e-4
    @test bad.report.used.kms_relative[1] > 1e-4
    @test maximum(bad.report.used.kms_relative[2:end]) < 1e-10
    @test bad.report.r_identity < 1e-12
    @test bad.report.closure_A_cm2 < 1e-12
end

@testset "Наблюдение входа последнего свободного шага" begin
    p = thermal_chain()
    args = (;thermal_energy=0.1,phonon_energy=0.2,eta=0.05)
    controls = (;seed_broadening=0.05,tolerance=1e-8,max_dress=1,free_steps=2)
    for name in (:pack_hermitian!,:unpack_hermitian!,:mul_packed_pv!)
        @test Base.ispublic(LT,name)
    end
    for fft in (false,true)
        hits = zeros(Int,p.ne,p.nk)
        plain = similar(hits,Float64)
        gamma = similar(plain)
        expected = similar(plain)
        captured = Ref{Any}()
        mode_sink = (e,k,R,L,U,A) -> (plain[e,k] = real(A[2,2]))
        function spectral_sink(e,k,R,L,U,A,Γ)
            hits[e,k] += 1
            expected[e,k] = real(A[2,2])
            gamma[e,k] = real(only(Γ))
        end
        function used_sink(src,pv,density)
            @test all(==(1),hits) && !isassigned(captured)
            shifted = zeros(1,p.ne)
            LT.mul_packed_pv!(shifted,transpose(gamma),pv)
            captured[] = (;input=copy(src),density=copy(density),shifted)
        end
        result = LT.linked_equilibrium(p;args...,controls...,fft,mode_sink,spectral_sink,used_sink)
        (;input,density,shifted) = captured[]
        @test plain == expected
        @test gamma ≈ dropdims(sum(input;dims=(1,2,5));dims=(1,2,5)) rtol=5e-15
        @test shifted ≈ transpose(gamma)*transpose(LT.packed_pv(p.en)) rtol=5e-13
        μ = result.last_dressed.μ
        f = 1 ./ (1 .+ exp.((p.en .- μ) ./ args.thermal_energy))
        @test density[:,:,1]*f ≈ result.last_dressed.profile rtol=1e-13
        first = LT.linked_equilibrium(p;args...,controls...,fft,free_steps=1)
        @test input == first.source && input != result.source
        step = LT.linked_free_step(p,input;args...,chemical_potential=μ)
        @test step.source ≈ result.source rtol=5e-13
        @test step.occupation ≈ result.occupation rtol=5e-13
    end
    @test_throws ErrorException LT.linked_equilibrium(p;args...,controls...,
        used_sink=(src,pv,density)->error("Ошибка обработчика"))
end

@testset "Fermi factors and reciprocal LO translation on complex spectra" begin
    ne,nk,r,nz = 17,3,2,4
    E = collect(-1.:0.125:1.)
    pair = LT._thermal_transfers(E,0.375)
    q = ComplexF64[1 1;1 -1;im im;im -im]/2
    probes = [0.2 0.8 0. 0.;0. 0. 0.25 0.75]
    wk = [0.5,0.1,0.3]
    cov = [cis((i-j)/(a+b)) for i in 1:nz,j in 1:nz,a in 1:nk,b in 1:nk]
    for b in (0.,0.015)
        v = LT.LocalCollisionKernels(q,wk,fill(0.2,nz),fill(0.07,nz),probes,wk*wk',
            cov,real.(cov),pair.plus,pair.minus,b)
        p = (;ne,nk,en=E,v)
        occ = fill(NaN,r^2,2,ne,nk)
        for k in 1:nk, e in 1:ne
            x = [cis(e*k),0.5+im*k]
            LT.pack_hermitian!(view(occ,:,1,e,k),x*x')
        end
        a = fill(NaN,r^2,2,ne,nk,5)
        LT._thermal_spectral_scatter!(a,occ,p,0.125,0.02,pair.n)
        vertices = LT._packed_spatial_kernels(v)
        packed = fill(NaN,size(a))
        LT._thermal_spectral_scatter!(packed,occ,p,0.125,0.02,pair.n,vertices)
        LT._thermal_occupations!(occ,p,0.125,0.02)
        ref = LT._thermal_scatter!(similar(a),occ,v)
        @views for c in 1:5, e in 1:ne, part in 1:2
            @test packed[:,part,e,:,c] ≈ ref[:,part,e,:,c] rtol=2e-14
            @test a[:,part,e,:,c] ≈ ref[:,part,e,:,c] rtol=2e-14
        end
        p = (;p...,r,weights=pair.weights*wk',const_by_channel=zeros(ComplexF64,r,r,nk,5))
        old = copy(ref)
        @views old[:,:,:,:,:] .*= 0.9
        LT._thermal_mix!(old,ref,0.2)
        @test old ≈ 0.92 .* ref
        for pv in (LT.packed_pv(E),LT.packed_pv(E;fft=true))
            @test LT._ring_independent(old,packed,p,2)
            @test LT._ring_independent(old,packed,p,5)
            full = LT._thermal_weighted_residual(old,packed,p,pv)
            shared = LT._thermal_weighted_residual(old,packed,p,pv;collapse_local=true)
            @test full ≈ shared rtol=2e-14
            old[1,2,1,nk,2] += 1
            p.const_by_channel[1,1,2,5] = 2.
            @test !LT._ring_independent(old,packed,p,2)
            @test !LT._ring_independent(old,packed,p,5)
            @test LT._thermal_weighted_residual(old,packed,p,pv) ==
                LT._thermal_weighted_residual(old,packed,p,pv;collapse_local=true)
            p.const_by_channel[1,1,2,5] = 0.
            old[1,2,1,nk,2] = old[1,2,1,1,2]
        end
        # Break FDT differently in every ring. The kinetic path may not
        # reconstruct one occupation from the other or change the input.
        @views for k in 1:nk
            occ[:,1,:,k] .+= (0.03k) .* occ[:,2,:,k]
            occ[:,2,:,k] .*= 1-0.03k
        end
        unmodified = copy(occ)
        LT._thermal_scatter!(ref,occ,v)
        LT._scatter_kinetic_pair!(packed,occ,v,vertices,pair.n)
        @test unmodified == occ
        @views for c in 1:5, e in 1:ne, part in 1:2
            @test packed[:,part,e,:,c] ≈ ref[:,part,e,:,c] rtol=2e-14
        end
        v.impurity_covariance[1,2,1,2] += 1.
        @test_throws ArgumentError LT._packed_spatial_kernels(v)
    end
end

@testset "Фиксация знака вещественного опорного элемента" begin
    initial = ComplexF64[-2 -3 2im; 1 im 1]
    Φ = LT.RefOps._phase_fix!(copy(initial))
    @test Φ[:,1:2] == -initial[:,1:2]
    @test all(isreal,Φ[:,1])
    @test Φ[:,3] ≈ (-im).*initial[:,3] rtol=8eps(Float64)
end

@testset "Вещественные вершины сохраняют мнимую компоненту входа" begin
    for r in (3,4)
        nz,ne,nk = r+1,17,3
        energy = collect(-1.:0.125:1.)
        kT,ω,μ = 0.1,0.375,-0.25
        pair = LT._thermal_transfers(energy,ω)
        wk = [0.1,0.2,0.6]
        q = ComplexF64[sqrt(2/(nz+1))*sin(z*j*π/(nz+1)) for z in 1:nz,j in 1:r]
        C = [exp(-abs(i-j)/(a+b)) for i in 1:nz,j in 1:nz,a in 1:nk,b in 1:nk]
        probes = [sin(i+j) for i in 1:2,j in 1:nz]
        v = LT.LocalCollisionKernels(q,wk,fill(0.2,nz),fill(0.07,nz),probes,wk*wk',
            ComplexF64.(C),2 .* C,pair.plus,pair.minus,inv(expm1(ω/kT)))
        p = (;ne,nk,en=energy,v)
        split = LT._packed_spatial_kernels(v)
        dense = LT._packed_spatial_kernels(v;split=false)
        @test split isa LT._SplitVertices
        @test !(dense isa LT._SplitVertices)
        @test split.lo[1,2].sym === split.lo[2,1].sym
        @test split.impurity[1,2].skew === split.impurity[2,1].skew
        m = r*(r+1)÷2
        @test size(split.lo[1,2].sym) == (m,m)
        @test size(split.lo[1,2].skew) == (r^2-m,r^2-m)
        ref = zeros(r^2,2,ne,nk,5)
        fresh = similar(ref)
        prior = similar(ref)
        X = zeros(r^2,2,ne,nk)
        for k in 1:nk,e in 1:ne,c in 1:2
            y = [cis((j+k)*e/c)+0.01*j*im for j in 1:r]
            LT.pack_hermitian!(view(X,:,c,e,k),y*y')
        end
        X0 = copy(X)
        LT._thermal_scatter!(ref,X,v)
        LT._scatter_kinetic_pair!(fresh,X,v,split,pair.n)
        LT._scatter_kinetic_pair!(prior,X,v,dense,pair.n)
        @test X == X0
        @views for c in 1:5,e in 1:ne,part in 1:2
            @test fresh[:,part,e,:,c] ≈ ref[:,part,e,:,c] rtol=3e-14
            @test fresh[:,part,e,:,c] ≈ prior[:,part,e,:,c] rtol=3e-14
        end
        # Спектральный вход имеет разрежённый по столбцам вид. Регрессия
        # проверяет полную перезапись буфера IFR и обе границы переноса.
        X0[:,2,:,:] .= NaN
        fill!(fresh,NaN)
        LT._thermal_spectral_scatter!(fresh,X0,p,μ,kT,pair.n,split)
        @test X0[:,1,:,:] == X[:,1,:,:]
        LT._thermal_spectral_scatter!(prior,X,p,μ,kT,pair.n,dense)
        LT._thermal_occupations!(X,p,μ,kT)
        LT._thermal_scatter!(ref,X,v)
        @views for c in 1:5,e in 1:ne,part in 1:2
            @test fresh[:,part,e,:,c] ≈ ref[:,part,e,:,c] rtol=3e-14
            @test fresh[:,part,e,:,c] ≈ prior[:,part,e,:,c] rtol=3e-14
        end
        v.coordinate_frame[1,1] += 1e-30im
        @test !(LT._packed_spatial_kernels(v) isa LT._SplitVertices)
        v.coordinate_frame[1,1] -= 1e-30im
        v.lo_covariance[1,2,1,1] += 1e-30im
        v.lo_covariance[2,1,1,1] -= 1e-30im
        @test !(LT._packed_spatial_kernels(v) isa LT._SplitVertices)
    end
end

@testset "A small Poisson increment cannot certify an unfinished spectrum" begin
    # Uniform orbital on each three-site period. The induced profile is
    # uniform even with an unconverged source. A nonuniform donor creates a
    # nonzero trial U whose mean vanishes in this one-mode projection.
    t = thermal_chain()
    q = fill(1/sqrt(3)+0im,3,1)
    k = LT.LocalCollisionKernels(q,t.wk,fill(0.06,3),fill(0.015,3),q',fill(0.005,1,1),
        fill(0.01+0im,3,3,1,1),fill(0.005,3,3,1,1),t.v.lo_plus,t.v.lo_minus,t.v.bose)
    p = LT.LinkedProblem(t.en,t.we,t.wk,kron(Matrix(I,3,3),q),1,[-1,0,1],0.,1,
        t.h,fill(-0.07,4,1),t.const_by_channel,k;spin_degeneracy=2,
        current_scale=1.,density_scale=1.,target_dimless=0.05)
    profiles = QCLNEGF.MaterialProfiles(zeros(3),ones(3),ones(3),fill(12.,3),
        [0.02,0.01,0.02],zeros(3),ones(Int,3))
    grids = QCLNEGF.QCLDomain.ModelGrids([0.5,1.5,2.5],ones(3),p.en,p.we,trues(p.ne),
        [0.1],p.wk,[0.],[1.],[0.])
    controls = (;thermal_energy=0.1,phonon_energy=0.2,seed_broadening=0.05,eta=0.05,
        tolerance=1e-11,max_dress=180,free_steps=3,poisson_steps=8,
        electrostatics=(;profiles,grids,scales=ScaleSystem()),
        poisson_mix=1.,poisson_tolerance=1e-11)
    fast = LT.linked_equilibrium(p;controls...,poisson_interval=1,
        spectral_scatter=true,packed_vertices=true,packed_kinetics=true)
    @test getproperty.(fast.free,:collision_method)==[:packed_pair,:packed_pair,:coordinate]
    @test fast.outer[2].early
    @test fast.outer[2].change ≤ controls.poisson_tolerance
    @test fast.outer[2].r_sigma > controls.tolerance
    @test !last(fast.outer).early
    @test fast.dressed_converged && fast.poisson_converged
    @test all(r->r.cycle==length(fast.outer) && r.r_sigma ≤ controls.tolerance,
        last(fast.history,3))
    @test all(r->LT._thermal_gauss_passed(r.gauss) && r.gauss.change<1e-11,fast.free)
    strict = LT.linked_equilibrium(p;controls...)
    @test strict.poisson_converged && strict.dressed_converged
    @test strict.potential ≈ fast.potential atol=1e-11
    @test strict.source ≈ fast.source rtol=1e-10
end
end
