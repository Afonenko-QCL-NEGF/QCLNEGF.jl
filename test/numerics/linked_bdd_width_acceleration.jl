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

function checked_pair(scores;singular=false)
    p=(;r=1,nk=1,wk=[1.])
    state=(;width=fill(4.,2,1,1),U=[1.],mu=0.)
    history=LT._width_history(state.width,state.U,2)
    seen=NamedTuple[]
    function guard(x,scratch)
        @test !Base.mightalias(x.width,scratch)
        push!(seen,deepcopy(x))
        fill!(scratch,-1.)
        return length(seen)==1 ? ones(7) : scores
    end
    one,row,_=LT._width_anderson!(history,state,state.width.+2.,(;U=[3.],mu=1.),p,.5;guard)
    @test isempty(seen) && isempty(row.guard_reference) && isempty(row.guard_proposal)
    before=deepcopy(one)
    trial=one.width.+1.
    update=(;U=[6.],mu=2.)
    direct=LT._width_relax!(deepcopy(one),trial,update,.5)
    singular && (history.rows[1].dx[1]=-1.e4)
    result,row,n=LT._width_anderson!(history,one,trial,update,p,.5;guard)
    @test row.extra && history.rows[2].dx==Float32.(result.width.-before.width)
    if singular
        @test isempty(seen) && isempty(row.guard_reference) && isempty(row.guard_proposal)
        @test n==4 && !row.accepted && result==direct
        return
    end
    @test n==0 && length(seen)==2 && first(seen)==direct
    @test last(seen).width≈fill(6.,2,1,1) && last(seen).U≈[6.] && last(seen).mu==update.mu
    @test row.guard_reference==ones(7) && row.guard_proposal==scores
    @test row.accepted==all(scores .<= 1.)
    @test result==seen[1+row.accepted]
    @test row.accepted ? row.c≈[-1.,2.] : row.c==[0.,1.]
end

@testset "Сравнение подстановок после проверки положительности Γ" begin
    checked_pair(ones(7))
    checked_pair(zeros(7))
    checked_pair(ones(7);singular=true)
    for i=1:7
        scores=zeros(7)
        scores[i]=nextfloat(1.)
        checked_pair(scores)
    end
    for bad in (ones(6),fill(Inf,7),fill(NaN,7),fill(-1.,7))
        @test_throws ErrorException checked_pair(bad)
    end
end

@testset "Поиск Γ по сырой паре после внутреннего корня" begin
    p=(;r=1,nk=1,wk=[1.])
    W=ones(1,1,1)
    h=LT._width_history(W,[0.],3)
    # Прямой шаг до 3 проходит минимум 1.75, половинный шаг принимается.
    probe(x)=(;score=abs(first(x)-1.75),valid=true)
    result,row=LT._width_root_search!(probe,h,W,3W,p,.75)
    @test row.direction===:direct && row.halvings==1 && only(W)==2.
    @test result.score==.25 && only(h.rows[1].dx)==1.
    # Коэффициенты выбраны по Γ. Если по n,p снижения нет, экстраполяция
    # отбрасывается вместе с историей. Успех требует новой подстановки.
    count=Ref(0)
    reject(x)=(count[]+=1; (;score=0.,valid=false))
    result,row=LT._width_root_search!(reject,h,W,W.+1.,p,.25)
    @test isnothing(result) && row.direction===:stalled && row.reset
    @test count[]==10 && h.size[]==0 && only(W)==2.
    result,row=LT._width_root_search!(probe,h,W,W.-.125,p,.25)
    @test row.direction===:direct && !row.reset && row.halvings==0
    @test result.score==.125 && only(W)==1.875
end
end
