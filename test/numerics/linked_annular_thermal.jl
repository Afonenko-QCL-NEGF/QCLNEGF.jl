module LinkedAnnularThermalTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function reference_problem()
    Q = [1. 0.;0. .6;0. .8]
    d = [.07,.055,.061]
    U = [.001,-.002,.003]
    chain = (;frame=Q,diagonal=[.13 .20;.22 .275;.24 .301],links=[-.04,-.032],
        x=[.2,.5,.8],periods=5,hop=-.025,left=-.015,right=-.012)
    return chain,d,U
end

# Прямое обращение целой цепи и аналитический интеграл в базисе
# собственных векторов. Матрицы контактов здесь не исключаются.
function dense(c,U,d,z,S,lo,hi;projected_only=true)
    (;frame,diagonal,links,periods,left,right,hop) = c
    j = periods÷2
    m = length(U)
    A = kron(Matrix(I,periods,periods),
        z*I-SymTridiagonal(diagonal[:,1]+U,links)-frame*S*frame')
    A[1,1] -= left
    A[end,end] -= right
    for i in m:m:size(A,1)-1
        A[i,i+1] = A[i+1,i] = -hop
    end
    V0 = projected_only ? frame : Matrix{Float64}(I,m,m)
    T = zeros(size(A,1),size(V0,2))
    T[j*m+1:(j+1)*m,:] = V0
    B = Diagonal(inv.(sqrt.(repeat(d,periods))))
    λ,V = eigen(B*A*B)
    f = (log.(λ.-lo).-log.(λ.-hi))./(hi-lo)
    return (T'*B*V)*Diagonal(f)*(V\(B*T))
end

@testset "Площадь тепловой опоры при нулевом сдвиге" begin
    c,d,U = reference_problem()
    S = [.01-.011im .007+.001im;.007-.001im -.004-.004im]
    for z in (.19+0im,.2+.03im,.105+3.8im)
        q = LT._annular_homogeneous(c,U,d,z,S,.08,.91)
        @test q.green≈dense(c,U,d,z,S,.08,.91) rtol=2.e-11
        @test q.bound<=1.e-10
        @test q.calls>0
        @test maximum(eigvals(Hermitian((q.green-q.green')/(2im))))<=1.e-12
        all_sites = LT._annular_homogeneous(c,U,d,z,S,.08,.91;projected_only=false)
        @test all_sites.green≈dense(c,U,d,z,S,.08,.91;projected_only=false) rtol=2.e-11
        @test c.frame'*all_sites.green*c.frame≈q.green rtol=2.e-11
        @test all_sites.calls==q.calls && all_sites.bound==q.bound
        @test minimum(-imag.(diag(all_sites.green)))>=-1.e-12
    end
    @test_throws ArgumentError LT._annular_homogeneous(c,U,d,.19,S',.08,.91)
    @test_throws ArgumentError LT._annular_homogeneous(c,U,d,.19,S',.08,.91;projected_only=false)
    @test_throws ArgumentError LT._annular_homogeneous(c,U,d,.19,S,.91,.08)
    @test_throws ArgumentError LT._annular_homogeneous(c,U,[0.,.1,.1],.19,S,.08,.91)
end

@testset "Предел +i0 для прямой опоры без рассеяния" begin
    c = (;frame=Matrix{Float64}(I,2,2),diagonal=[0. 1.;.5 1.5],links=[0.],
        x=[.25,.75],periods=3,hop=0.,left=0.,right=0.)
    U,d = zeros(2),ones(2)
    q = LT._annular_homogeneous(c,U,d,.25,nothing,0.,1.)
    @test q.green≈Diagonal([log(1/3)-im*π,log(1/5)]) atol=5.e-13
    @test_throws ArgumentError LT._annular_homogeneous(c,U,d,.5,nothing,0.,1.)
end

end
