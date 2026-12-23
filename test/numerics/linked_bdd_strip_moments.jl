module LinkedBDDStripMomentsTests
using Test
import QCLNEGF.LinkedTransport as LT

@testset "Порядок сумм нулевого поля на полосах" begin
    p=(;r=2,nz=3,nk=3,wk=[.07,.03,.13],spin_degeneracy=2,
        target_dimless=.41,current_scale=1300.,energy_scale_eV=.1)
    chain=(;links=[-.08,-.09])
    rule=(;pad=2,length=11,step=.041,first=-3,phase=.25,y=.5,cut=-.1,tau=.12)
    w=LT._field_split_weights(rule,.1,.06,0)
    # Разные фазы и знаки на кольцах, обе стороны шва и мнимая часть
    # верхней линии. Крайние строки вне w.centre исключены из интеграла.
    m=length(w.lower)
    wave(a,dims...)=reshape([cis(a*j) for j in 1:prod(dims)],dims)
    mat(a,n=m)=wave(a,p.r,p.r,n,p.nk)
    kin(a)=(;green=mat(a),density=real.(wave(a,p.nz,m,p.nk)),
        flow=imag.(wave(a,p.nz+1,m,p.nk)))
    lo=(;green=mat(.17),diagonal=wave(.4,p.nz,m,p.nk),kinetics=(kin(.22),kin(.32)))
    hi=(;diagonal=wave(.61,p.nz,m,p.nk),anti=wave(.73,p.nz-1,m,p.nk))
    sources(a)=(;n=mat(a,rule.length),p=mat(2a,rule.length))
    used,fresh=sources(.31),sources(.43)
    ref=(;charge=LT._field_density(p,w,lo,hi),flow=LT._field_moments(p,w,chain,lo,hi,used,fresh),
        spec=LT._field_spectrum(p,w,lo.green))
    @test !iszero(ref.flow.balance.used) && !iszero(ref.flow.balance.seam_L1)
    function observe(acc,rows)
        span=w.centre[rows]
        cut(A)=selectdim(A,ndims(A)-1,span)
        part(X)=map(A->view(A,:,:,rows,:),X)
        lower=(;green=cut(lo.green),diagonal=cut(lo.diagonal),
            kinetics=map(x->map(cut,x),lo.kinetics))
        LT._bdd_strip_observe!(acc,p,w,chain,rows,lower,map(cut,hi),part(used),part(fresh))
    end
    for tile in (1,5,rule.length)
        acc=LT._bdd_strip_moments(p,w)
        @test_throws ArgumentError observe(acc,2:2)
        @test_throws ArgumentError LT._bdd_strip_totals(acc,p,w,chain)
        for i in 1:tile:rule.length
            observe(acc,i:min(rule.length,i+tile-1))
        end
        @test_throws ArgumentError observe(acc,rule.length:rule.length)
        actual=LT._bdd_strip_totals(acc,p,w,chain)
        for key in keys(ref)
            @test isequal(actual[key],ref[key])
        end
    end
    @test_throws ArgumentError LT._bdd_strip_moments(p,LT._field_split_weights(rule,.1,.06,1))
end
end
