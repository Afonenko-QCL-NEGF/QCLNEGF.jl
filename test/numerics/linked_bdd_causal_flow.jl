module LinkedBDDCausalFlowTests
using Test, LinearAlgebra
import QCLNEGF.LinkedTransport as LT

# Асимметричная цепь с ненулевым локальным током и обменом на шве.
function sample(phase,workers)
    Q=[.6 0.;0. 1.;.8 0.]
    chain=(;frame=Q,diagonal=[.15 .21;.2 .24;.19 .23],links=[-.08,-.09],
        periods=3,x=[.1,.35,.8],hop=-.06,left=0.,right=0.)
    p=(;nz=3,nk=2,r=2,wk=[.07,.03],spin_degeneracy=2,current_scale=1300.,energy_scale_eV=.1)
    n=13
    rule=(;pad=2,length=n,step=.041,first=-3,phase,y=.5,cut=-.1,tau=.12)
    w=LT._field_split_weights(rule,.1,.06,0)
    X=(;r=zeros(ComplexF64,2,2,n,2),n=zeros(ComplexF64,2,2,n,2),
        p=zeros(ComplexF64,2,2,n,2),h=zeros(ComplexF64,2,2,n,2),U=[.03,-.01,-.02])
    for k=1:2,j=1:n
        X.r[:,:,j,k].=[.02 .012im;-.012im .01]
        X.n[:,:,j,k].=(.8+.25sin(j+k))*[.012 .002+.003im;.002-.003im .007]
        X.p[:,:,j,k].=(1.3+.1cos(j))*[.017 .001-.002im;.001+.002im .015]
        X.h[:,:,j,k].=[-.02im .004im;-.003im -.01im]
    end
    fresh=(;n=.8X.n,p=1.1X.p)
    cells=zeros(3,2,workers)
    basis=LT._field_frame(chain)
    sources=(;LT._field_sources(X,w)...,cells)
    S=LT._field_full_sigma(X)
    lo=LT._field_chain(chain,basis,w.lower,S,X.U,w.step,0,workers;sources)
    direct=LT._field_chain(chain,basis,w.lower,S,X.U,w.step,0,workers;sources=LT._field_sources(X,w))
    @test lo==direct
    hi=LT._field_chain(chain,basis,w.upper,X.h,X.U,w.step,0,workers)
    M=LT._field_moments(p,w,chain,lo,hi,X,fresh)
    fc=LT._bdd_flow(M.current,M.direct,M.flux,LT._bdd_cell_integral(p,w,cells),M.balance)
    @test maximum(abs,fc.equation)<1e-10
    @test maximum(abs,fc.source)>1e-3
    @test abs(fc.balance.fresh)>1e-3
    @test fc.balance.used>1e-5
    @test abs(fc.balance.energy_continuity)<1e-11
    @test fc.balance.continuity_L1<1e-10
    @test fc.maximum_current>1e-2
    return fc
end
@testset "Токи на реальной мере" begin
    u=sample(.25,1)
    v=sample(.75,2)
    w=sample(.25,2)
    @test u.source≈w.source atol=1e-12
    a=LT._bdd_add_currents!(nothing,u,.3)
    b=LT._bdd_add_currents!(a,v,.7)
    f=LT._bdd_area_currents(b)
    @test f.direct≈.3u.direct+.7v.direct
    @test f.balance.spread==maximum(f.current)-minimum(f.current)
    @test f.balance.seam_L1≈.3u.balance.seam_L1+.7v.balance.seam_L1
    @test f.balance.field==0
    @test f.balance.collision_used>0 && f.balance.collision_fresh<0
    @test f.balance.used>0 && f.balance.fresh<0
    @test maximum(abs,f.equation)<1e-10
    @test maximum(abs,diff(f.direct)+f.source)>1e-2
end
end
