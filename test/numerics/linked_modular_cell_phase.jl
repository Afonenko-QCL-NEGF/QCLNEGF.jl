module LinkedModularCellPhaseTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/bdd_joint.jl")

# Прямой интеграл Коши по исходным граням. Большая точность позволяет
# различить ближайшую к грани фазу даже после прибавления целого лага.
@views function explicit_sigma(n,p,pad,phase)
    nz,_,ne,nk = size(n)
    S = zeros(ComplexF64,nz,nz,ne+2pad,nk)
    W = n+p
    for row in 1:ne+2pad, j in 1:ne
        E = BigFloat(row-pad)+BigFloat(phase)
        a = log(abs(E-(j-.5)))-log(abs(E-(j+.5)))
        c = complex(Float64(a/(2BigFloat(π))),row-pad==j ? -.5 : 0.)
        S[:,:,row,:] .+= c .* W[:,:,j,:]
    end
    return S
end

@testset "Оба направления лага и края продолжения при неподвижной Γ" begin
    for (ne,pad) in ((1,0),(2,3),(9,2),(8,11))
        n = zeros(ComplexF64,3,3,ne,2)
        p = similar(n)
        for k in 1:2,e in 1:ne
            u = [cis(.71*e)+k,.3im,.6sin(k+e)]
            v = [.17im*e,-.73,cis(.27*k)]
            n[:,:,e,k] .= .02I+u*u'
            p[:,:,e,k] .= .07I+v*v'
        end
        for phase in (-prevfloat(.5),-.317,-.02,.02,.317,prevfloat(.5))
            S = LT._modular_sigma(n,p;pad,phase)
            @test S≈explicit_sigma(n,p,pad,phase) rtol=2e-12
            for k in 1:2,row in 1:ne+2pad
                A = S[:,:,row,k]
                e = row-pad
                if 1<=e<=ne
                    @test im*(A-A')≈n[:,:,e,k]+p[:,:,e,k] rtol=2e-12
                else
                    @test ishermitian(A) && !iszero(A)
                end
            end
        end
    end
end

function fixture()
    (;phys,s) = joint_grid()
    n = NumericalParameters(;N_z=9,N_b=3,P_basis=1,N_E=21,spatial_layer_cells=[3,3,3],
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=2,k_max=.2u"nm^-1",
        N_φ=8,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(phys,n,s)
    faces = [g.x .- g.wˣ/2;last(g.x)+last(g.wˣ)/2] .* (1e9s.L₀_m)
    @test maximum(abs,faces[[1,4,7,10]]-[0.,3.,7.,10.])<=16eps(Float64)*10
    @test maximum(abs,faces[[4,7]]-ustrip.(u"nm",phys.interfaces))<=16eps(Float64)*10
    profiles = build_profiles(phys,n,s,g)
    geo,_ = LT.linked_reference_geometry(phys,n,s,g,profiles;
        local_rank=n.N_z,projection_tolerance=1e-12,coordinates=true)
    chain = LT.linked_bdd_chain(phys,n,s,g,profiles,geo;periods=5)
    return (;phys,n,s,g,profiles,chain)
end

function problem(c,id,shift;dispersion=:causal)
    model = LT.linked_modular_model(id)
    return LT.linked_modular_problem(c.phys,c.n,c.s,c.g,c.profiles,model;
        shift,periods=5,workers=1,max_bytes=2^27,phases=17,dispersion,
        la_options=(;cutoff=6.5u"meV",nangle=8,order=16,phase_limit=6.))
end

function sample(q)
    (;nz,ne,nk) = q.op
    U = collect(range(-.014,.018;length=nz))
    x = LT.linked_modular_seed(q;width=.075,mu=.031,potential=U)
    iszero(q.line.shift) && return x
    for k in 1:nk,e in 1:ne
        x.n[:,:,e,k] .*= 1+.08sin(.21*e+.7k)
        x.p[:,:,e,k] .*= 1+.09cos(.16*e-.4k)
        if q.op.covariance===:full
            u = [.013cis(.15*e+.71j*k) for j in 1:nz]
            v = [.009cis(.23*e*j+.41k) for j in 1:nz]
            x.n[:,:,e,k] .+= Hermitian(u*u')
            x.p[:,:,e,k] .+= Hermitian(v*v')
        end
    end
    return x
end

# Прямое продолжение по таблице коэффициентов и независимая полная
# факторизация с заново построенными торцами и рамами.
function reference(c,q,x,phase)
    (;op,pad) = q
    (;nz,ne,nk) = op
    W = x.n+x.p
    S = Array{ComplexF64}(undef,nz,nz,ne+2pad,nk)
    LT._bdd_cell_segment!(S,W,phase-pad,0.,1)
    S[:,:,pad+1:pad+ne,:] .-= .5im .* W
    en = op.en .+ phase*op.step
    modes = first(q.line.spaces).plan.modes
    line = LT.linked_modular_line(c.chain,en,op.step,q.line.shift;modes,
        periods=5,phases=17,backend=:direct,workers=1,max_bytes=q.max_bytes)
    return LT.linked_modular_green(line,x.U,S,x.n,x.p;balance=true),S
end

diagonal(A) = [A[i,i,e,k] for i in axes(A,1),e in axes(A,3),k in axes(A,4)]

@testset "Единая фаза во всех периодах, откликах и классах" begin
    c = fixture()
    for (j,id) in enumerate((:E0,:M1,:M2,:M3,:M4,:M5,:M6,:M7,:M8,:M9,:M10))
        shift = isodd(j÷2) ? 4 : -4
        phase = isodd(j) ? .27 : -.31
        q = problem(c,id,shift;dispersion=id===:M8 ? :truncated : :causal)
        x = sample(q)
        saved = deepcopy(x)
        centres = copy(q.op.en)
        y = LT.linked_modular_cell_phase(q,x,phase;balance=true)
        ref,S = reference(c,q,x,phase)
        @test keys(y)==keys(ref) && maximum(y.residual)<1.e-10
        for name in (:G,:L,:P,:face_current,:collision,:excluded,:continuity)
            @test y[name]≈ref[name] rtol=2e-10 atol=2e-10
        end
        for k in 1:q.op.nk,e in 1:q.op.ne
            A = y.G[:,:,e,k]
            @test im*(A-A')≈y.L[:,:,e,k]+y.P[:,:,e,k] rtol=2e-10 atol=2e-10
            if 1<=e+shift<=q.op.ne
                @test y.face_current[end,e,k]≈y.face_current[1,e+shift,k] rtol=2e-10 atol=2e-10
            end
        end
        @test isequal(x,saved) && q.line.z==q.op.en==centres
        @test isequal(LT.linked_modular_cell_phase(q,x,0;balance=true),
            LT._modular_response(q,x;balance=true))
        if q.model.representation===:bdd_coordinates && q.op.covariance===:diagonal
            z = LT._modular_compact(q,x)
            T = LT._modular_cell_diagonal_sigma(q,z,phase)
            @test T≈diagonal(S) rtol=2e-12
            f = reshape(1 ./ (1 .+ exp.((q.op.en .- z.mu)./q.op.kT)),1,:,1)
            aux = (;z...,n=f .* z.p,p=(1 .- f) .* z.p)
            physical = LT._modular_cell_diagonal(q,z,phase)
            extra = LT._modular_cell_diagonal(q,aux,phase;sigma=T)
            for key in (:L,:P)
                @test physical[key]≈real.(diagonal(ref[key])) rtol=2e-10 atol=2e-11
            end
            @test extra.L+extra.P≈physical.P rtol=2e-10 atol=2e-11
            centre = LT._modular_prepare_sigma(q,z)
            @test isequal(centre,LT._modular_cell_diagonal_sigma(q,z,0))
            @test isequal(LT._modular_cell_diagonal(q,z,0),
                LT._modular_prepare_green(q,centre,z.n,z.p,z.U))
        end
    end
end

@testset "При нуле KMS относится к центрам ячеек, источники не переносятся" begin
    c = fixture()
    q = problem(c,:M5,0)
    x = sample(q)
    for phase in (-.41,.41)
        y = LT.linked_modular_cell_phase(q,x,phase)
        shifted = LT._modular_cell_problem(q,phase)
        @test isnothing(y.collision) && shifted.line.z===shifted.op.en
        A = y.L+y.P
        f(E) = reshape(1 ./ (1 .+ exp.((E .- x.mu)./q.op.kT)),1,1,:,1)
        @test y.L≈f(q.op.en).*A rtol=2e-10
        @test norm(y.L-f(shifted.op.en).*A)>1.e-6*norm(A)
        transported = LT._modular_offset_state(shifted,x,phase)
        wrong = LT._modular_response(shifted,transported)
        @test norm(y.L-wrong.L)>1.e-6*norm(y.L)
        z = LT._modular_compact(q,x)
        compact = LT._modular_cell_diagonal(q,z,phase)
        @test compact.L≈real.(diagonal(y.L)) rtol=2e-10 atol=2e-11
        @test compact.P≈real.(diagonal(y.P)) rtol=2e-10 atol=2e-11
    end
end

@testset "Запрещены грани, изменённая опора и непроверенная инжекция" begin
    c = fixture()
    q = problem(c,:M5,4)
    x = sample(q)
    z = LT._modular_compact(q,x)
    full = LT.linked_modular_cell_phase
    for phase in (-1.,-.5,.5,1.,NaN,Inf,true,.1im)
        @test_throws ArgumentError full(q,x,phase)
        @test_throws ArgumentError LT._modular_cell_diagonal(q,z,phase)
    end
    @test_throws ArgumentError full(q,(;x...,n=-x.n),.1)
    @test_throws ArgumentError full(q,z,.1)
    @test_throws ArgumentError full((;q...,pad=0),x,.1)
    @test_throws ArgumentError LT._modular_cell_diagonal(q,x,.1)
    @test_throws ArgumentError LT._modular_cell_diagonal_sigma(q,(;z...,p=-z.p),.1)
    @test_throws ArgumentError LT._modular_cell_diagonal(problem(c,:M9,4),z,.1)
    limited = (;q...,max_bytes=q.storage.required_bytes+8q.op.ne-1)
    @test_throws ArgumentError full(limited,x,.1)
    @test_throws ArgumentError LT._modular_cell_diagonal(limited,z,.1)
    @test LT._modular_cell_problem(limited,-0.)===limited
end
end
