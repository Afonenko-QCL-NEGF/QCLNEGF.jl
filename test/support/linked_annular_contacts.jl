# Комплексные несимметричные элементы и разные N,P различают сопряжение
# и транспонирование. Сдвиг вдоль цепи даёт разные плечи в поле.
function contact_case(;periods=33,hop=-.065,stride=0)
    κ = [0.,1.]
    chain = (;frame=Matrix{Float64}(I,2,2),diagonal=[.1 .85;.2 1.1],
        links=[-.047],x=[.25,.75],periods,hop,left=-.1,right=-.06)
    n = 41
    w = (;lower=complex.(.01 .* collect(0:n-1)),step=.01,centre=1:n,stride,
        voltage=.01stride)
    p = (;wk=[.25,.75]./(4π),spin_degeneracy=2.,target_dimless=.02,
        current_scale=1.e3,energy_scale_eV=.1,nz=2,nk=2,r=2)
    rep(A) = repeat(complex.(A),1,1,n,2)
    X = (;r=rep([0. .013im;-.013im .001]),n=rep([.04 .012im;-.012im .035]),
        p=rep([.015 -.007;-.007 .05]),U=[.001,-.002])
    return (;p,chain,w),X,κ
end
