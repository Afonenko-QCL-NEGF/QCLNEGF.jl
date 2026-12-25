module LinkedBDDWidthJointTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

@testset "Две тепловые инжекции и четыре независимые группы" begin
    p=(;r=2,nk=2,wk=[.1,.7])
    E=[-1.,-.1,.1,1.]
    kT=.1
    W=reshape(collect(1.:24.),4,3,2)
    T=copy(W)
    T[1,2,2]+=1
    T[4,3,1]-=.5
    D=T-W
    d=(;mu=.07,dU=[.5,-.5],profile=[0.,0.],number=0.)
    diag=LT._width_joint_diagnostics(W,T,p,E,kT,d)
    f=1 ./ (1 .+ exp.((E .- d.mu)/kT))
    # Явная развёртка обеих симметричных половин, включая все кольца.
    flat(A,f)=[A[e,b,k]*sqrt(p.wk[k])*f[e] for k=1:2 for b in (1,2,2,3) for e=1:4]
    relative(f)=norm(flat(D,f))/max(norm(flat(W,f)),norm(flat(T,f)))
    @test diag.wn_thermal≈relative(f)
    @test diag.wp_thermal≈relative(1 .- f)
    @test diag.wn_thermal>diag.wp_thermal
    @test diag.dU==.5 && diag.profile_L1==0.
    # Одинаковая Γ в двух строках. Смена μ должна изменить обе кинетики.
    rows=[(;r=Float32.(D)),(;r=Float32.(D))]
    history=LT._width_joint_history(2)
    g=LT._width_joint_gram!(history,rows,1,d,E,kT,p)
    @test g≈fill(4.,1,1)
    other=(;mu=-.2,dU=-2d.dU,profile=[.01,-.01],number=.004)
    G=LT._width_joint_gram!(history,rows,2,other,E,kT,p)
    f2=1 ./ (1 .+ exp.((E .- other.mu)/kT))
    function ref(a,b)
        X=hcat(a,b)
        return X'X/max(sum(abs2,a),sum(abs2,b))
    end
    refG=ones(2,2)+ref(flat(D,f),flat(D,f2))+ref(flat(D,1 .- f),flat(D,1 .- f2))+
        ref(d.dU,other.dU)+ref(d.profile,other.profile)+ref([d.number],[other.number])
    @test G≈refG
    @test LT._width_extrapolate(G)≈LT._width_extrapolate(refG)
    @test LT._width_joint_gram!(history,rows,2,d,E,kT,p)≈reverse(G)
    # Контроль со сдвигом окна и различными матрицами.
    rows[2].r .*= -2
    g3=LT._width_joint_gram!(history,rows,2,other,E,kT,p)
    @test g3≈ref(flat(D,f),flat(-2D,f2))+ref(flat(D,1 .- f),flat(-2D,1 .- f2))+ref(d.dU,other.dU)+[0. 0.;0. 2.]+ref([1.],[-2.])
end
end
