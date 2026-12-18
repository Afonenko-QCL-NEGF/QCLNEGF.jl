module LinkedFieldVertexTests
using LinearAlgebra, Test
import QCLNEGF.LinkedTransport as LT

@testset "Ток рассеяния на подпространстве" begin
    nz,nk,n,pad=3,1,7,2
    μ=.03
    rule=(;first=-4,length=n,step=.1,pad,phase=.5,y=1.5,cut=-.27,tau=.3)
    w=LT._field_split_weights(rule,μ,.2,1)
    m=length(w.lower)
    U=zeros(nz)
    omega=[.75,2.1]
    d=[.9,-1.2,.4]
    for full in (true,false)
        frame=full ? Matrix{Float64}(I,nz,nz) : [1. 0.;0. inv(sqrt(2));0. inv(sqrt(2))]
        r=size(frame,2)
        p=(;nz,r,nk,wk=[1.],spin_degeneracy=2,current_scale=1.,energy_scale_eV=.1)
        chain=(;frame,diagonal=reshape([.2,-.12,.08],nz,1),links=[-.32,-.27],
            periods=3,x=[.15,.42,.8],hop=-.22,left=.07,right=-.06)
        basis=LT._field_frame(chain)
        pairs=[(i,j) for j in 1:nz for i in 1:j]
        C=zeros(2,1,length(pairs))
        C[1,1,:].=[d[i]*d[j] for (i,j) in pairs]
        work=zeros(ComplexF64,m,nk,length(pairs))
        scatter=(;Q=complex.(frame),P=zeros(ComplexF64,0,r),C,pairs,work,odd=similar(work),
            plus=zeros(n,2),shifts=[0,pad],t=[0.,tanh(.5)])
        op=(;p.wk,interfaces=zeros(1,1))
        block(x)=repeat(reshape(complex.(x),r,r,1,1),1,1,n,nk)
        eye=Matrix{ComplexF64}(I,r,r)
        S0=block(-.15im*eye)
        H0=block(-.12im*eye)
        G=LT._field_chain(chain,basis,w.lower,S0,U,w.step,0,1).green
        Y=LT._field_chain(chain,basis,w.upper,H0,U,w.step,0,1).green
        H=copy(eye); H[1,2]=.35im; H[2,1]=-.35im
        used=(;r=block(.02H),n=block(.12H),p=block(.18eye),h=block(.02H-.15im*eye),U)
        S=used.r.-.5im.*(used.n.+used.p)
        src=(;used.n,used.p,f=w.f[w.centre],fb=w.fb[w.centre])
        lo=LT._field_chain(chain,basis,w.lower,S,U,w.step,1,1;sources=src)
        hi=LT._field_chain(chain,basis,w.upper,used.h,U,w.step,1,1)
        mid(A)=A[:,:,w.centre,:]
        data=(;S,G=mid(lo.green),Y=mid(hi.green),L=mid(lo.kinetics[1].green),P=mid(lo.kinetics[2].green))
        SM=zeros(ComplexF64,r,r,length(omega),nk,5)
        ctx0=(;w,p,chain,basis,S0,H0,G,Y,rule,scatter,op,workers=1)
        pole=LT._field_vertex_rows(ctx0,used,1,μ .+ im.*omega,SM[:,:,:,:,1],U,0;reference=true).G
        gm=reshape(transpose(frame)*reshape(pole,nz,:),r,r,:,nk)
        thermal=(;potential=U,mu=μ,G=gm,omega,moment=[.13,.21],used=SM)
        ctx=(;ctx0...,thermal)
        V=transpose(frame)*Diagonal(d)*frame
        function apply(A;herm=false)
            out=similar(A)
            for i=1:n
                v=V*A[:,:,i,1]*V
                out[:,:,i,1].=herm ? (v+v')/2 : v
            end
            return out
        end
        fresh=(;r=apply(data.G;herm=true),h=apply(data.Y),n=apply(data.L),p=apply(data.P))
        bdd=collect(range(0.,2.;length=nz+1))
        state=(;used,fresh,data,currents=(;current=copy(bdd),flux=zeros(nz+1)))
        result=LT._field_vertex_power(ctx,state).vertex
        @test result.projection_error<1e-11
        @test result.first_end≈result.second_end atol=1e-11
        @test result.correction[[1,end]]≈zeros(2) atol=1e-11
        @test result.bdd==bdd && state.currents.current==bdd
        @test result.current≈bdd+result.correction
        if full
            @test norm(result.correction)<1e-11
        else
            @test norm(result.correction)>1e-8
        end
        bad=(;ctx...,thermal=(;thermal...,G=gm.+1.))
        @test_throws ErrorException LT._field_vertex_power(bad,state)
    end
end

@testset "Перенос двух аналитических берегов через след" begin
    μ=.07
    rule=(;first=-4,length=7,step=.1,pad=2,phase=.5,y=1.5,cut=-.27,tau=.3)
    w=LT._field_split_weights(rule,μ,.2,1)
    thermal=(;mu=μ,omega=[.75,2.1],moment=[.13,.21])
    ctx=(;w,rule,thermal)
    banks=LT._field_vertex_banks(ctx)
    n=length(w.lower)
    z(s,m=n)=[complex(sin(i+5j+2*e+s),cos(3i-7j+e-5s)) for i=1:2,j=1:2,e=1:m]
    adj(M)=permutedims(conj.(M),(2,1,3))
    herm(M)=(M+adj(M))/2
    sym(M)=(M+permutedims(M,(2,1,3)))/2
    A,B,G,Y,g,t,m,L,P=z(1),z(2),z(3),z(4),sym(z(5)),sym(z(6)),sym(z(7,2)),herm(z(8)),herm(z(9))
    W(f)=reshape(f,1,1,:)
    X=W(w.Fy).*(Y.-t)
    D=W(w.fb.+w.B).*L .-W(w.F).*P .- im.*W(w.B).*(g.-adj(g))
    conv(M,K)=reshape(reshape(M,4,:)*K,2,2,:)
    function mixed(a,F,T,B,ref)
        return conv(X,a.a)+conv(adj(X),a.b)+conv(D,a.d)+conv(m,a.left)+conv(adj(m),a.right)+
               W(F.-.5).*T+W(B).*ref
    end
    V=mixed(banks[1],w.F,G,w.B,g)
    U=mixed(banks[2],w.Fy,Y,w.By,t)
    comm(S,H)=real.(sum(diag(S[:,:,e]*H[:,:,e]-H[:,:,e]*S[:,:,e]) for e in axes(S,3)))
    exact=comm(A,V)+comm(B,U)
    Z=LT._field_vertex_dual(ctx,banks,A,B)
    trial=comm(W(w.F.-.5).*A,G)+comm(W(w.Fy.-.5).*B+Z.t,Y)+comm(Z.ref,g)+
          comm(Z.top,t)+comm(Z.atpole,m)+comm(W(w.fb.+w.B).*Z.d,L)-comm(W(w.F).*Z.d,P)
    @test norm(exact)>1e-4
    @test trial≈exact atol=5e-12
end

@testset "Конечная полоса и обращённый фононный сдвиг" begin
    μ=.07
    r,n,nk,pad=2,7,2,2
    rule=(;first=-4,length=n,step=.1,pad,phase=.5,y=1.5,cut=-.27,tau=.3)
    w=LT._field_split_weights(rule,μ,.2,1)
    thermal=(;mu=μ,omega=[.75,2.1],moment=[.13,.21])
    m=length(w.lower)
    wk=[.7,1.3]
    Q=complex.([1. 0.;0. inv(sqrt(2));0. inv(sqrt(2))])
    pairs=[(i,j) for j=1:3 for i=1:j]
    d=[.8 -.2;-.1 .5;.3 -.7]
    h=[[.7 .12;.12 .4],[.6 .8;.8 .1]]
    V=[transpose(Q)*Diagonal(d[:,g])*Q for g=1:2]
    C=zeros(4,nk,length(pairs))
    for k=1:nk,l=1:nk,g=1:2,(a,(i,j)) in enumerate(pairs)
        C[2l-2+g,k,a]=wk[l]*h[g][l,k]*d[i,g]*d[j,g]
    end
    work=zeros(ComplexF64,m,nk,length(pairs))
    t=tanh(.5)
    scatter=(;Q,P=zeros(ComplexF64,0,r),C,pairs,work,odd=similar(work),
        plus=zeros(n,2),shifts=[0,pad],t=[0.,t])
    ctx=(;w,thermal,rule,p=(;r,nk,wk),scatter,op=(;wk,interfaces=zeros(nk,nk)),workers=1)
    z(s)=[complex(sin(i+5j+2*e+s+7k),cos(3i-7j+e-5s+8k)) for i=1:r,j=1:r,e=1:n,k=1:nk]
    herm(A)=(A+permutedims(conj.(A),(2,1,3,4)))/2
    G,Y,L=z(1),z(2),herm(z(3))
    banks=LT._field_vertex_banks(ctx)
    M=LT._field_vertex_routed(ctx,banks,(;G,Y,L))
    function plain(A,even,odd)
        R=zeros(ComplexF64,r,r,m,nk)
        for k=1:nk,i=1:m,l=1:nk,(g,δ,c) in ((1,0,even),(2,pad,even/2+odd*t),(2,-pad,even/2-odd*t))
            j=i+δ-pad
            if 1<=j<=n
                R[:,:,i,k].+=(wk[l]*h[g][l,k]*c).*(V[g]*A[:,:,j,l]*V[g])
            end
        end
        return R
    end
    Iw=w.centre
    Z=G.*reshape(w.F[Iw],1,1,:,1).+.5im.*L
    H=Y.*reshape(w.Fy[Iw],1,1,:,1)
    @test M.E0≈plain(Z,1,0) atol=1e-12
    @test M.O0≈plain(Z,0,1) atol=1e-12
    @test M.Ey≈plain(H,1,0) atol=1e-12
    @test M.Oy≈plain(H,0,1) atol=1e-12
    @test M.Hp≈plain(herm(G),1,-.5)[:,:,Iw,:] atol=1e-12
    causal(q,y)=q==0 && y==0 ? -.5im : (1-(-1.)^q*exp(-π*y))/(2π*(q+im*y))
    A=zero(L)
    for k in 1:nk,i=1:n,j=1:n
        c,cy=causal(j-i,0.),causal(j-i,rule.y)
        T=c*w.F[Iw[j]]*G[:,:,j,k]-cy*w.Fy[Iw[j]]*Y[:,:,j,k]
        A[:,:,i,k].+=real(c).*L[:,:,j,k].-im.*(T.-T')
    end
    ext=[1:pad;pad+n+1:m]
    @test M.ML≈plain(A,1,-.5)[:,:,ext,:] atol=1e-12
    @test M.MP≈plain(A,1,.5)[:,:,ext,:] atol=1e-12
    @test norm(M.MP-M.ML)>1e-5
    if isdefined(LT,:_field_vertex_direct_routed)
        D=LT._field_vertex_direct_routed(ctx,banks,(;G,Y,L))
        B=zero(L)
        for k in 1:nk,i=1:n,j=1:n
            B[:,:,i,k].+=real(causal(j-i,0.)).*L[:,:,j,k]
        end
        @test D.E0≈plain(.5im.*L,1,0) atol=1e-12
        @test D.O0≈plain(.5im.*L,0,1) atol=1e-12
        @test iszero(D.Ey) && iszero(D.Oy)
        @test D.Hp≈M.Hp atol=1e-12
        @test D.ML≈plain(B,1,-.5)[:,:,ext,:] atol=1e-12
        @test D.MP≈plain(B,1,.5)[:,:,ext,:] atol=1e-12
    end
end
end
