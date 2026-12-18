module LinkedFieldVertexPowerTests
import QCLNEGF.LinkedTransport as LT
using Test, LinearAlgebra
# Независимая конечная фаза на полной матрице трёх периодов.
function _power_dense(chain,z,S,U,v;source=nothing,step=.1)
    nz,nk=size(chain.diagonal)
    n,m=size(S,3),length(z)
    Q=chain.frame
    G,L,P=ntuple(_->zeros(ComplexF64,nz,nz,m,nk),3)
    for k=1:nk,e=1:m
        A,N,B=ntuple(_->zeros(ComplexF64,3nz,3nz),3)
        for t=-1:1
            r=(t+1)*nz .+ (1:nz)
            i=e+t*v-(m-n)÷2
            H=SymTridiagonal(chain.diagonal[:,k]+U+(v*step).*(.5 .-chain.x),chain.links)
            A[r,r].=(z[e]+t*v*step)*I-H
            if 1<=i<=n
                A[r,r].-=Q*S[:,:,i,k]*Q'
                if source!==nothing
                    N[r,r].=Q*source.n[:,:,i,k]*Q'
                    B[r,r].=Q*source.p[:,:,i,k]*Q'
                end
            end
        end
        for edge in (nz,2nz)
            A[edge,edge+1]=A[edge+1,edge]=-chain.hop
        end
        A[1,1]-=chain.left
        A[end,end]-=chain.right
        R=inv(A)
        q=(nz+1):2nz
        G[:,:,e,k].=R[q,q]
        L[:,:,e,k].=(R*N*R')[q,q]
        P[:,:,e,k].=(R*B*R')[q,q]
    end
    return G,L,P
end

function _power_gaugecheck(full,stride)
    nz,nk,n,pad=3,2,7,2
    μ,ω,b=.07,[.75,2.1],[.13,.21]
    rule=(;first=-4,length=n,step=.1,pad,phase=.5,y=1.5,cut=-.27,tau=.3)
    w=LT._field_split_weights(rule,μ,.2,stride)
    m=length(w.lower)
    jmid=w.centre
    Q=full ? Matrix{Float64}(I,nz,nz) : Matrix(qr([1. .3;.5 -.7;.6 .4]).Q)
    r=size(Q,2)
    p=(;nz,r,nk,wk=[.7,1.3],spin_degeneracy=2,current_scale=1.,energy_scale_eV=.1)
    chain=(;frame=Q,diagonal=[.2 .18;-.12 -.09;.08 .19],links=[-.32,-.27],
           periods=3,x=[.15,.42,.8],hop=-.22,left=.07,right=-.06)
    op=(;p.wk,interfaces=zeros(nk,nk))
    basis=LT._field_frame(chain)
    pairs=[(i,j) for j=1:nz for i=1:j]
    d=[.8 -.2;-.1 .5;.3 -.7]
    h=[[.7 .12;.12 .4],[.6 .8;.8 .1]]
    V=[Q*(Q'*Diagonal(d[:,g])*Q)*Q' for g=1:2]
    C=zeros(4,nk,length(pairs))
    for k=1:nk,l=1:nk,g=1:2,(a,(i,j)) in enumerate(pairs)
        C[2l-2+g,k,a]=p.wk[l]*h[g][l,k]*d[i,g]*d[j,g]
    end
    work=zeros(ComplexF64,m,nk,length(pairs))
    t=tanh(.5)
    scatter=(;Q=complex.(Q),P=zeros(ComplexF64,0,r),C,pairs,work,odd=similar(work),
          plus=zeros(n,2),shifts=[0,pad],t=[0.,t])
    block(x,m=n)=repeat(reshape(complex.(x),r,r,1,1),1,1,m,nk)
    eye=Matrix{ComplexF64}(I,r,r)
    U0=zeros(nz)
    H=copy(eye); H[1,2]=.35im; H[2,1]=-.35im
    used=(;r=block(.02H),n=block(.12H),p=block(.18eye),h=block(.02H-.15im*eye),U=[-.02,.01,.015])
    S=used.r.-.5im.*(used.n.+used.p)
    S0,H0=block(-.15im*eye),block(-.12im*eye)
    SM=block(-.11im*eye,2)
    g=first(_power_dense(chain,w.lower,S0,U0,0))
    y=first(_power_dense(chain,w.upper,H0,U0,0))
    gm=first(_power_dense(chain,μ.+im.*ω,SM,U0,0))
    G,L,P=_power_dense(chain,w.lower,S,used.U,stride;source=used)
    Y=first(_power_dense(chain,w.upper,used.h,used.U,stride))
    project(A,J=axes(A,3))=begin
        out=zeros(ComplexF64,r,r,length(J),nk)
        for k=1:nk,(i,e) in enumerate(J)
            out[:,:,i,k].=Q'*A[:,:,e,k]*Q
        end
        out
    end
    thermal=(;potential=U0,mu=μ,G=project(gm),omega=ω,moment=b,used=reshape(SM,r,r,2,nk,1))
    ctx=(;w,p,chain,basis,S0,H0,G=project(g),Y=project(y),rule,scatter,op,thermal,workers=1)
    data=(;S,G=project(G,jmid),Y=project(Y,jmid),L=project(L,jmid),P=project(P,jmid))
    q=min(Float64(π),2rule.y*rule.step/rule.tau)
    band(a,d,q)=iszero(a)&&iszero(d) ? q/(2π) : (1-exp(-q*(a+im*d)))/(2π*(a+im*d))
    disp(a,d)=-im*band(a,-d,π)
    function W(a,z,R,R0,F,B)
        A=zero(G)
        for k=1:nk,e=1:m
            M=(F[e]-.5).*R[:,:,e,k]+B[e].*R0[:,:,e,k]
            for i=1:m
                X=w.Fy[i].*(Y[:,:,i,k]-y[:,:,i,k])
                D=(w.fb[i]+w.B[i]).*L[:,:,i,k]-w.F[i].*P[:,:,i,k]-im*w.B[i].*(g[:,:,i,k]-g[:,:,i,k]')
                M .+= disp(a,e-i).*D-band(rule.y-a,e-i,q).*X-band(rule.y+a,i-e,q).*X'
            end
            for i in eachindex(ω)
                M .+= b[i]/2 .* (gm[:,:,i,k]./(z[e]-μ-im*ω[i])+gm[:,:,i,k]'./(z[e]-μ+im*ω[i]))
            end
            A[:,:,e,k].=M
        end
        A
    end
    W0=W(0.,w.lower,G,g,w.F,w.B)
    Wy=W(rule.y,w.upper,Y,y,w.Fy,w.By)
    N,F,R,T=ntuple(_->zero(S),4)
    φ=.0123
    function derivative(V,face)
        gauge=Diagonal(exp.(-im*φ.*Float64.(collect(1:nz).>face)))
        (gauge*V*gauge'-gauge'*V*gauge)/(2sin(φ))
    end
    J,Jd,JE,Jbad=ntuple(_->zeros(nz+1),4)
    function put(k,e,A,X,Xy,E,U,c)
        j=e-pad
        N[:,:,j,k].+=c.*(Q'*A*E*A*Q)
        F[:,:,j,k].+=c.*(Q'*A*U*A*Q)
        R[:,:,j,k].+=c.*(Q'*A*X*A*Q)
        T[:,:,j,k].+=c.*(Q'*A*Xy*A*Q)
        a=p.spin_degeneracy*p.wk[k]*w.step*p.current_scale*c/(2π)
        B=X*A*L[:,:,e,k]+E*A*G[:,:,e,k]'
        for face=0:nz
            M=derivative(A,face)
            phaseTerm(X,D,f)=-imag(f*tr(M*X*A*D+A*X*M*D))
            Jd[face+1]+=a*real(tr(M*B))
            J[face+1]+=a*(real(tr(M*B))-phaseTerm(X,G[:,:,e,k],w.F[e])+phaseTerm(Xy,Y[:,:,e,k],w.Fy[e]))
            e0=(real(w.lower[e])-w.voltage/2)*p.energy_scale_eV
            z0=(w.upper[e]-w.voltage/2)*p.energy_scale_eV
            lo=real(tr(M*B))-phaseTerm(X,G[:,:,e,k],w.F[e])
            JE[face+1]+=a*(e0*lo+phaseTerm(Xy,Y[:,:,e,k],z0*w.Fy[e]))
            Jbad[face+1]+=a*e0*(lo+phaseTerm(Xy,Y[:,:,e,k],w.Fy[e]))
        end
    end
    outer=0.
    for k=1:nk,l=1:nk,e in jmid,(idx,s,u,o) in ((1,0,1.,0.),(2,pad,.5,t),(2,-pad,.5,-t))
        i=e+s
        c=p.wk[l]*h[idx][l,k]
        nsource=(u+o/2).*L[:,:,i,l]
        psource=(u-o/2).*P[:,:,i,l]
        X=u.*G[:,:,i,l]+o.*W0[:,:,i,l]
        Xy=u.*Y[:,:,i,l]+o.*Wy[:,:,i,l]
        put(k,e,V[idx],X,Xy,nsource,psource,c)
        if !(i in jmid)
            Γ=nsource+psource
            outer+=norm(Γ)
            for wj in jmid
                put(k,wj,V[idx],disp(0.,wj-e).*Γ,disp(rule.y,wj-e).*Γ,
                    (wj==e)*nsource,(wj==e)*psource,-c)
            end
        end
    end
    herm(x)=.5 .*(x.+permutedims(conj.(x),(2,1,3,4)))
    fresh=(;r=herm(R),n=N,p=F,h=T)
    state=(;used,fresh,data,currents=(;current=[.25,.7,-.3,.09],flux=[.4,.15,-.31,-.2]))
    result=LT._field_vertex_power(ctx,state)
    v,pwr=result.vertex,result.power
    @test outer>1e-4
    @test norm(R-herm(R)+.5im.*(N+F))<1e-11
    @test v.projection_error<1e-11
    @test v.cells≈-diff(J) atol=1e-10
    @test v.current≈state.currents.current+J atol=1e-10
    @test v.correction≈J atol=1e-10
    @test pwr.correction≈JE atol=1e-11
    @test pwr.flux≈state.currents.flux+JE atol=1e-11
    @test pwr.cells≈(pwr.first_end+pwr.second_end)/2
    @test pwr.bath≈(pwr.first_end-pwr.second_end)/2
    @test pwr.continuity_L1≈norm(diff(pwr.flux)-pwr.bath,1)
    Qbath=0.
    for k=1:nk,(j,e) in enumerate(jmid)
        a=p.spin_degeneracy*p.wk[k]*w.step*p.current_scale/(2π)
        E=(real(w.lower[e])-w.voltage/2)*p.energy_scale_eV
        Qbath+=a*E*real(tr(N[:,:,j,k]*data.P[:,:,j,k]-F[:,:,j,k]*data.L[:,:,j,k]))
    end
    @test abs(Qbath)>1e-8
    @test sum(pwr.first_end)≈Qbath atol=1e-11
    @test sum(pwr.second_end)≈-Qbath atol=1e-11
    @test pwr.correction[[1,end]]≈zeros(2) atol=1e-11
    @test pwr.work_correction≈p.energy_scale_eV*w.voltage*dot(chain.x,v.cells) atol=1e-11
    @test pwr.work_total≈dot(diff([0.;chain.x;1.]),v.current)*p.energy_scale_eV*w.voltage atol=1e-11
    U=used.U
    @test pwr.hartree_total≈p.energy_scale_eV*(dot(U,diff(v.current))+
        (first(U)+last(U))*(v.current[1]-v.current[end])/2) atol=1e-11
    @test pwr.hartree_total≈pwr.hartree_bdd+pwr.hartree_correction atol=1e-11
    @test pwr.work_total≈pwr.work_bdd+pwr.work_correction atol=1e-11
    @test_throws ErrorException LT._field_vertex_power((;ctx...,thermal=(;thermal...,G=thermal.G.+1)),state)
    @test_throws ArgumentError LT._field_vertex_power((;ctx...,w=(;w...,stride=0)),state)
    if full
        @test norm(pwr.correction)<1e-11
    else
        @test norm(JE)>1e-8
        @test norm(JE-Jbad)>1e-9
        @test norm(J-Jd)>1e-6
    end
end

@testset "Мощность в поле, сдвинутые пары и конечная фаза" begin
    for full in (true,false),s in (1,-1)
        _power_gaugecheck(full,s)
    end
end
end
