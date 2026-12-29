module LinkedSourceGridTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT
include("../support/field_la_reference.jl")

@testset "Сохранение одного случайного потенциала при дроблении ячеек БДД" begin
    src = [0.,1.,4.,5.]
    dst = [0.,.25,1.,2.,3.5,4.,5.]
    args = (;layer_faces_nm=[0.,1.,5.],interfaces_nm=[0.,1.,4.])
    grid = LT.linked_source_grid(src,dst;args...)
    @test grid.parent==[1,1,2,2,2,3]
    lifted(v) = LT.linked_source_potential(grid,v)
    @test lifted(ones(3))==ones(6)
    @test lifted([2.,-1.,3.])==[2.,2.,-1.,-1.,-1.,3.]
    @test diff(dst)'*lifted([2.,-1.,3.]) == diff(src)'*[2.,-1.,3.]
    @test_throws DimensionMismatch lifted(zeros(2))
    @test_throws ArgumentError lifted([0.,Inf,1.])

    # Столбцы B — два независимых источника. Прямая опора на неравных
    # ячейках получена сложением дисперсий независимых амплитуд.
    B = [2. 0.; 1. -1.; 3. 1.]
    C = B*B'
    dense(c;kw...) = LT.linked_source_covariance(grid,c;max_bytes=288,kw...)
    @test_throws ArgumentError LT.linked_source_covariance(grid,C;covariance=:full,max_bytes=287)
    @test_throws ArgumentError dense(C;covariance=:unknown)
    @test_throws DimensionMismatch dense(zeros(2,2);covariance=:full)
    for bad in ([1. 0. 1.;0. 2. 0.;0. 0. 1.], [1. 2. 0.;2. 1. 0.;0. 0. 1.],C.*NaN)
        @test_throws ArgumentError dense(bad;covariance=:full)
    end
    u = sqrt.(diff(dst)/5)
    v = u .* cis.([.4,.1,.6,-1.,-.7,-.2])
    a,b = [u;im*v]/sqrt(2), [v;u]/sqrt(2)
    for covariance in (:full,:diagonal)
        A = covariance===:full ? B : Diagonal(sqrt.(diag(C)))
        D = dense(C;covariance)
        @test eigmin(Symmetric(D)) >= -1e-13
        @test D[1,2]==C[1,1]
        @test D[2,3]==(covariance===:full ? C[1,2] : 0.)
        @test diff(dst)'*D*diff(dst) ≈ sum(abs2,A'*diff(src)) atol=1e-13
        # Удаление недиагональных элементов уже после переноса теряет вес.
        @test diff(dst)'*Diagonal(D)*diff(dst) < diff(dst)'*D*diff(dst)
        r = LT.linked_source_transition(grid,C,a,b;covariance)
        exact = sum(abs2(dot(a[indices],lifted(w).*b[indices])) for w in eachcol(A)
            for indices in (1:6,7:12))
        @test r.variance ≈ exact atol=1e-13
        @test sum(r.amplitudes) ≈ dot(a,b) atol=1e-13
        @test size(r.amplitudes)==(3,2)
        @test LT.linked_source_transition(grid,C,im*a,b;covariance).variance ≈ exact atol=1e-13
    end
    @test_throws DimensionMismatch LT.linked_source_transition(grid,C,a,b[2:end];covariance=:full)
    @test_throws ArgumentError LT.linked_source_transition(grid,C,2a,b;covariance=:full)
    @test LT.linked_source_grid(src,src;args...).parent==1:3
    @test LT.linked_source_grid(src,[0.,nextfloat(1.),4.,5.];args...).parent==1:3
    @test_throws ArgumentError LT.linked_source_grid(src,[0.,1.,4.01,5.];args...)
    @test_throws ArgumentError LT.linked_source_grid(src,[0.,1.,4.,5.01];args...)
    @test_throws ArgumentError LT.linked_source_grid(src,dst;args...,interfaces_nm=[0.,1.,2.])
    @test_throws ArgumentError LT.linked_source_grid(src,dst;args...,layer_faces_nm=[0.,1.,3.5,5.])
    @test_throws ArgumentError LT.linked_source_grid(src,[0.,1.,4.,nextfloat(4.),5.];args...)
    @test_throws ArgumentError LT.linked_source_grid(src,dst;args...,
        layer_faces_nm=[0.,1.,nextfloat(1.),5.])
    @test_throws ArgumentError LT.linked_source_grid(src,dst;args...,
        interfaces_nm=[0.,1.,nextfloat(1.),4.])
    for field in (:source_faces_nm,:target_faces_nm,:parent)
        changed = deepcopy(grid)
        getproperty(changed,field)[1] += 1
        @test_throws ArgumentError LT.linked_source_potential(changed,ones(3))
        @test_throws ArgumentError LT.linked_source_covariance(changed,C;
            covariance=:full,max_bytes=288)
        @test_throws ArgumentError LT.linked_source_transition(changed,C,a,b;covariance=:full)
    end
end

@testset "Ядро источников LO до угловой квадратуры" begin
    p,s = physical_at(0.),ScaleSystem()
    src = collect(0:3).*(10/3)
    target = collect(0:6).*(10/6)
    mesh = LT.linked_source_grid(src,target;layer_faces_nm=[0.,10.],interfaces_nm=Float64[])
    @test_throws ArgumentError LT.linked_source_lo(mesh,p,s,-.1)
    @test_throws ArgumentError LT.linked_source_lo(mesh,physical_at(0.;thickness=11.),s,.1)
    lo = LT.linked_source_lo(mesh,p,s,.1)
    qs = ustrip(u"nm^-1",p.qᴸᴼ_s)
    @test lo.screening_nm_inv ≈ qs rtol=1e-14
    @test lo.covariance[1,3]/lo.covariance[1,1] ≈ exp(-hypot(.1,qs)*20/3) rtol=1e-14
    # При k=0, k′=0.1 нм⁻¹ передача равна 0.1 на каждом угле.
    n = NumericalParameters(;N_z=sites,N_b=sites,P_basis=1,N_E=count_E,
        E_min=-40u"meV",E_max=40u"meV",M_E=20u"meV",N_k=rings,k_max=.1u"nm^-1",
        N_φ=angle_count,N_qz=9,qz_max=1u"nm^-1",η_seed=1u"meV")
    g = build_grids(p,n,s)
    profiles = build_profiles(p,n,s,g)
    opt = ScatteringOptions(LO=true,acoustic=false,impurity=false,IFR=false,alloy=false)
    q = Matrix{ComplexF64}(I,sites,sites)
    ref = LT.linked_reference_kernels(p,s,g,profiles,q,opt;lo_longitudinal=:continuum)
    @test lo.covariance ≈ ref.kernel.lo_covariance[:,:,1,2] rtol=1e-14
    mesh.parent[1] = 2
    @test_throws ArgumentError LT.linked_source_lo(mesh,p,s,.1)
end
end
