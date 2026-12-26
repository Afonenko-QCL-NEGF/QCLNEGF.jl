module LinkedBDDContourChargeTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Лоренциан с полушириной γ. На симметричном окне при μ=0 интеграл
# fA точен по чётности A и f(E)+f(−E)=1, даже при γ намного меньше h/q.
function resonance(q)
    γ=.001
    kT=.2
    sub=(;step=.05,first=-200,length=400,phase=.5,y=5.75,tau=.2,cut=-5.)
    p=(;r=1,nk=1,nz=1,wk=[1.],spin_degeneracy=2,target_dimless=2atan(10/γ)/π)
    sides=LT._bdd_contour_sides(p,sub,q,kT)
    c=-2/(π*p.target_dimless)
    z=[complex(j+.5,sub.y)*sub.step for j in -200:199]
    δ=sub.step/q
    energy=[(j+.5)*δ for j in -200q:200q-1]
    G(t)=inv(t+im*γ)
    M=reshape(c*δ*imag.(G.(energy)),1,:)
    top=reshape(c*sub.step*G.(z),1,:)
    V=reshape(c*G.(sides.z),1,:,1)
    buf=(;M,energy,sub,kT,contour=(;sides,z))
    result=LT._width_contour_root(p,buf,(;top,V),0.)
    @test abs(sum(result.profile)-1)<1.e-10
    @test abs(sum(result.held)-1)<2.e-10
    @test abs(result.mu)<2.e-10
    @test result.contour.direct_L1>.01
    @test result.contour.side_bound<1.e-9
    @test result.contour.side_order==8
    @test_throws ArgumentError LT._width_contour_root(p,buf,(;top,V),NaN)
    @test_throws ArgumentError LT._width_contour_root(p,buf,(;top=zero(top),V=zero(V)),0.)
    @test_throws ArgumentError LT._bdd_contour_sides(p,sub,q,sub.y*sub.step/4)
    @test_throws ArgumentError LT._bdd_contour_sides(p,sub,3,kT)
    return result
end

@testset "Неразрешённый полюс на оси и замкнутый контур" begin
    a,b=resonance(4),resonance(8)
    @test abs(a.contour.direct_I-b.contour.direct_I)>.1
    @test abs(a.mu-b.mu)<1.e-10
end

@testset "Ориентация вертикалей и полная компенсация при нулевой функции" begin
    sub=(;step=.1,first=-10,length=22,phase=.5,y=1.,tau=1.,cut=-100.)
    p=(;r=1,nk=1,nz=1,wk=[.5],spin_degeneracy=2,target_dimless=1.)
    kT=1.e15
    s=LT._bdd_contour_sides(p,sub,4,kT)
    G(z)=-inv(z+.08im)/π
    V=reshape(G.(s.z),1,:,1)
    v=LT._bdd_contour_vertical(p,sub,kT,0.,s,V)
    # Обе вертикали нужны даже в отсутствие зависимости от μ.
    line(x)=-imag(log(x+im*(s.height+.08))-log(x+.08im))/(2π)
    @test only(v.left)≈line(s.edges[1]) atol=1e-14
    @test only(v.right)≈-line(s.edges[2]) atol=1e-14
    @test abs(only(v.left))>.01 && abs(only(v.right))>.01
    @test v.side_bound>=abs(only(v.left))+abs(only(v.right))
    empty=LT._bdd_contour_vertical(p,sub,kT,0.,s,zero(V))
    @test iszero(empty.left) && iszero(empty.right)
end

function check_kernel(stencil)
    p=(;r=2,nz=2,nk=1,wk=[.08],target_dimless=.1,spin_degeneracy=2)
    sub=(;step=.06,first=-3,length=7,phase=.5,y=.7,tau=.15,cut=-.1)
    q=4
    n=q*sub.length
    W=reshape([.05+.01cos(i+a)+.02a for i=1:n,a=1:3],n,3,1)
    W[:,2,:].*=.15
    P=LT._width_dispersion_plan(n,stencil)
    buf=(;q,sub,kT=.1,sigma=zeros(ComplexF64,2,2,sub.length,1))
    contour=LT._width_contour_plan(buf,p)
    plan=(;P...,kind=:continuous)
    R,R0=similar(W),similar(W)
    @test LT._width_dispersion!(R,W,plan,2,1;contour)==LT._width_dispersion!(R0,W,plan,2,1)
    @test R==R0
    X=zeros(ComplexF64,2,2,n)
    LT._width_restore!(X,W,1,1,1)
    g=LT._area_lattice([(;phase=0.,weight=1.)],stencil)
    (;D,F)=LT._area_derivatives(X,g;limiter=:continuous)
    table=LT._smooth_table(60)
    function direct(z)
        out=zeros(ComplexF64,2,2)
        for j in 1:n
            a,b,c=LT._smooth_kernel(z-(j-.5),table)
            @views out.+=a.*X[:,:,j].+b.*D[:,:,j].+c.*F[:,:,j]
        end
        return out
    end
    for i in 1:sub.length
        z=q*complex(i-.5,sub.y)
        @test contour.upper[:,:,i,1]≈direct(z) atol=2.e-13
    end
    sides=contour.sides
    before=copy(sides.S)
    LT._bdd_contour_matrix!(sides,X,D,F,1)
    @test sides.S≈before atol=2.e-13
    # Не подменять дисперсию свободной пары вещественной симметрией.
    for A in (X,D,F)
        A[1,2,:].*=im
        A[2,1,:].*=-im
    end
    LT._bdd_contour_matrix!(sides,X,D,F,1)
    for (i,t) in enumerate(sides.z)
        z=q*(t/sub.step-sub.first)
        @test sides.S[:,:,i,1]≈direct(z) atol=2.e-13
    end
    chain=(;frame=Matrix{Float64}(I,2,2),diagonal=reshape([.08,.12],2,1),
        links=[-.06],periods=3,x=[.25,.75],hop=-.04,left=0.,right=0.)
    ctx=(;p,chain,basis=LT._field_frame(chain))
    U=[.01,-.01]
    A=LT._bdd_contour_diagonal(ctx,sides.z,sides.S,U,sub.step,1)
    h=Matrix(SymTridiagonal(vec(chain.diagonal)+U,chain.links))
    # Независимое обращение всей цепи, обе границы открыты.
    for (i,z) in enumerate(sides.z)
        B=kron(Matrix{Float64}(I,3,3),z*I-h-sides.S[:,:,i,1])
        B[2,3]=B[3,2]=B[4,5]=B[5,4]=-chain.hop
        factor=-p.spin_degeneracy*only(p.wk)/(π*p.target_dimless)
        @test A[:,i,1]≈factor*diag(inv(B))[3:4] atol=2.e-11
    end
end

@testset "Обе линии одного сплайна, комплексная пара и вся цепь" begin
    check_kernel(5)
    check_kernel(7)
end
end
