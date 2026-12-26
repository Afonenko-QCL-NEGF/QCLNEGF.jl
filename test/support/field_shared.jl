# Асимметричная сетка по кольцам, неполные группы по энергии, два
# узла внутри каждого кольца и один фононный сдвиг. Матрицы ковариаций,
# сплав и интерфейсные зонды проходят через штатную свёртку.
function fixture(s;phonon=true)
    chain = (;diagonal=[.105 .118;.145 .157;.203 .231],links=[-.088,-.109],
        hop=-.084,left=.032,right=-.018,frame=[1. 0.;0. .8;0. .6],periods=3,x=[.08,.44,.88])
    basis = LT._field_frame(chain)
    radial = (;order=2,weights=[.5,.5],blocks=[chain,(;chain...,diagonal=chain.diagonal.+.009)])
    p = (;r=2,nz=3,nk=2,wk=[.24,.76],spin_degeneracy=2,current_scale=1.,target_dimless=.41)
    rule = (;length=5,pad=1,step=.041,phase=.5,first=0,y=.4,cut=.15,tau=.1)
    w = LT._field_split_weights(rule,.086,.055,s)
    covariance = [.00036*(g+k)*(.72^abs(i-j)) for i=1:3,j=1:3,g=1:3,k=1:3]
    phonon || fill!(view(covariance,:,:,2,:),0.)
    op = (;chain.frame,p.wk,covariance,shifts=[0.,rule.step],alloy=[.001,.002,.001],
        probes=[.3 .45],interfaces=[.002 .001;.001 .003])
    scatter = LT._field_scatter_plan(op,rule,w.lower,.086,.055;tile=3)
    ctx = (;p,w,chain,basis,radial,op,scatter,rule,workers=1,drive_boundary=:shared_paired)
    n = [.026 -.013im; .013im .040] .* reshape(1.:10.,1,1,5,2) ./ 7
    u = [.056+.0im .013; .013 .114] .* reshape(12.:-1.:3.,1,1,5,2) ./ 7
    r = [.016 .013+.006im; .013-.006im .044] .+ zero(n)
    X = (;n,p=u,r,h=r.-.5im.*(n.+u),U=[.012,-.019,.05])
    return ctx,X
end

function direct(ctx,X)
    (;w,p) = ctx
    (;lo,hi) = LT._field_ring_pair(ctx,ctx.radial,X)
    charge = LT._field_density(p,w,lo,hi;integrals=true)
    I = vec(sum(reshape(charge.zero_measure.I,p.nz,:);dims=2))
    fresh = LT._field_energy_inject(ctx.op,w,ctx.rule,.086,.055,lo,1;paired=true)
    data = LT._field_data(ctx,X,lo,hi)
    st = (;used=X,fresh,data)
    rhs,_ = LT._field_drive(ctx,st)
    return (;st,rhs,I)
end

function dense(model)
    n = length(model.mass)
    a = zeros(n,n)
    for j in 1:n, i in max(1,j-model.band):min(n,j+model.band)
        a[i,j] = LT._field_coefficient(model.A,i,j,model.band)
    end
    return a
end
