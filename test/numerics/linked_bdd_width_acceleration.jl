module LinkedBDDWidthAccelerationTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

pack(A)=reshape([A[1,1],A[1,2],A[2,2]],1,3,1)
unpack(w)=[w[1] w[2]; w[2] w[3]]

# Два последовательных прямых шага с невязками D и 5D/4.
# Минимум без регуляризации при c=(5,-4). Ускорение меняет только
# одно собственное значение, так что положительных диагоналей мало.
function check_pair(x,halvings;singular=false,corrupt=false)
    p=(;r=2,nk=1,wk=[1.])
    D=singular ? [0. 0.;0. 2.] : ones(2,2)
    W=x*D+(singular ? zeros(2,2) : [3. -3.;-3. 3.])
    state=(;width=pack(W),U=[1.,2.],mu=0.)
    history=LT._width_history(state.width,state.U,2)
    first=(;U=[3.,4.],mu=.5)
    one,c1,n1=LT._width_anderson!(history,state,pack(W+D),first,p,.5)
    A=W+.5D
    @test unpack(one.width)==A && one.U==[2.,3.]
    @test n1==0 && !c1.extra && !c1.accepted && c1.c==[1.]
    corrupt && (history.rows[1].dx[1]=NaN32)
    trial=pack(A+1.25D)
    second=(;U=[.1,-.3],mu=.75)
    direct=LT._width_relax!(deepcopy(one),trial,second,.5)
    B=unpack(direct.width)
    # Независимый минимум с ограничением c₁+c₂=1 для двух невязок.
    R=1.25D
    δ=1.e-13*sum(abs2,R)
    a=(dot(R,R-D)+δ)/(sum(abs2,R-D)+2δ)
    full=a*A+(1-a)*B
    original=copy(trial)
    result,row,n=LT._width_anderson!(history,one,trial,second,p,.5)
    @test trial==original && result.mu==second.mu && row.extra
    @test n==halvings && history.rows[2].dx==Float32.(result.width.-pack(A))
    if singular || corrupt
        @test !row.accepted && row.c==[0.,1.]
        @test isequal(result,direct)
    else
        θ=2.0^(-n)
        expected=θ*full+(1-θ)*B
        @test minimum(eigvals(Symmetric(expected)))>0
        if n>0
            @test minimum(eigvals(Symmetric(2θ*full+(1-2θ)*B)))<0
        end
        @test row.accepted
        @test row.c≈[θ*a,1-θ*a] atol=1e-12
        @test unpack(result.width)≈expected atol=1e-12
        @test result.U≈θ*a*[2.,3.]+(1-θ*a)*direct.U atol=1e-12
    end
end

@testset "Общие веса Γ и U при ограничении экстраполяции" begin
    check_pair(3.,0)
    check_pair(.75,1)
    check_pair(.125,2)
    check_pair(.125,4;singular=true)
    check_pair(.125,0;corrupt=true)
end
end
