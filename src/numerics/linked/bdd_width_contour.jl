# При подготовке на верхней линии достаточно одного отсчёта на h.
# При чётном q центр ячейки лежит на полшага правее узла q/2.
# Для всех трёх базисов берём Коши от того же сплайна, что и для PV.
function _width_contour_plan(buf,p)
    (;q,sub,kT)=buf
    sides=_bdd_contour_sides(p,sub,q,kT)
    n=q*sub.length
    K=zeros(2n,3,2)
    table=_smooth_table(60)
    for lag in 1-n:n-1
        e=mod1(lag+1,2n)
        coefs=_smooth_kernel(complex(lag+.5,q*sub.y),table)
        for i in 1:3
            K[e,i,1]=real(coefs[i])
            K[e,i,2]=imag(coefs[i])
        end
    end
    fft=N.FFTW.rfft(K,1)
    fft ./= 2n
    z=[complex(j+.5,sub.y)*sub.step for j in sub.first:sub.first+sub.length-1]
    # Этот буфер понадобится для вещественной оси только после
    # подстановки на верхней линии. Коэффициенты Γ не меняются.
    return (;q,sides,fft,z,upper=buf.sigma)
end

function _width_contour_column!(H,k,i,j,X,backward,acc,q)
    for (l,Y) in enumerate(acc)
        mul!(X,backward,Y)
        for e in axes(H,3)
            x=X[(e-1)*q+q÷2]
            H[i,j,e,k]=H[j,i,e,k]=l==1 ? complex(x) : complex(real(H[i,j,e,k]),x)
        end
    end
end

function _width_contour_sample(ctx,buf,state,workers)
    (;sides,z,upper)=buf.contour
    h=buf.sub.step
    T=_bdd_contour_diagonal(ctx,z,upper,state.U,h,workers)
    V=_bdd_contour_diagonal(ctx,sides.z,sides.S,state.U,h,workers)
    top=dropdims(sum(T;dims=3);dims=3).*h
    return (;top,V)
end

# Таблица M содержит веса A_j/(2π), а не f_j A_j/(2π).
# μ выбираем при неизменных Γ,U. Пуассон и Андерсон получают один
# и тот же профиль. Для контроля оставляем число с исходной оси.
function _width_contour_root(p,buf,sample,start)
    (;M,energy,sub,kT)=buf
    (;sides,z)=buf.contour
    (;top,V)=sample
    size(M)==(p.nz,length(energy)) && length(energy)>=2 &&
        size(top)==(p.nz,length(z)) && size(V)==(p.nz,length(sides.z),p.nk) ||
        throw(DimensionMismatch("узлы контурного заряда"))
    all(v->all(isfinite,v),(M,energy,top,V)) && all(>(0),diff(energy)) &&
        isfinite(start) && isfinite(kT) && kT>0 ||
        throw(ArgumentError("неверная мера контурного заряда"))
    mass=vec(sum(M;dims=1))
    minimum(mass)>=-1.e-14 || error("отрицательная спектральная мера")
    B=_contour_fermi.((energy.-sub.cut)./sub.tau)
    top_mass=vec(sum(top;dims=1))
    vertical=vec(sum(V;dims=(1,3))).*sides.dz
    F(x,μ)=_bdd_contour_F(x,μ,kT,sub)
    f(x,μ)=_contour_fermi((x-μ)/kT)
    function residual(μ)
        a=b=0.
        @inbounds for e in eachindex(energy)
            a+=mass[e]*B[e]*f(energy[e],μ)
        end
        @inbounds for e in eachindex(z)
            b+=imag(top_mass[e]*F(z[e],μ))
        end
        @inbounds for e in eachindex(vertical)
            b+=imag(vertical[e]*F(sides.z[e],μ))
        end
        return (a+b)-1
    end
    function root()
        for radius in (1,2,4,8,16,32,64)
            a,b=start-radius*kT,start+radius*kT
            if residual(a)<=0<=residual(b)
                return find_zero(residual,(a,b),Bisection())
            end
        end
        throw(ArgumentError("контурное число не имеет локального теплового корня"))
    end
    function evaluate(mu)
        ts=imag.(top*F.(z,mu))
        b=B.*f.(energy,mu)
        bs=M*b
        v=_bdd_contour_vertical(p,sub,kT,mu,sides,V)
        profile=ts+bs+vec(sum(v.left+v.right;dims=2))
        return (;profile,ts,bs,v)
    end
    mu=root()
    held=evaluate(start).profile
    (;profile,ts,bs,v)=evaluate(mu)
    abs(sum(profile)-1)<=1e-10 || error("не воспроизведено контурное число")
    direct=M*f.(energy,mu)
    contour=(;T=sum(ts),B=sum(bs),left=sum(v.left),right=sum(v.right),
        v.side_bound,v.side_order,direct_I=sum(direct),direct_L1=norm(direct-profile,1))
    return (;mu,profile,held,contour)
end
