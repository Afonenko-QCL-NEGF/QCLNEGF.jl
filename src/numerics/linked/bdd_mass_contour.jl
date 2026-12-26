# Для проверки независимых хвостов при нулевом поле интегрируем
# симметрическую часть резольвенты по двум вертикальным лучам.
# Внутренняя полоса вычисляется отдельно через конечную верхнюю дугу.
function _area_mass_path(n,first,step,bound,nin,nout;cluster_edges=false)
    x=ComplexF64[]
    weights=ComplexF64[]
    group=Int[]
    function leg(a,b,region,q)
        dz=(b-a)/2
        for (u,w) in zip(q.nodes,q.weights)
            # У кусочно-постоянного спектра на краю полосы логарифм.
            # Сгущаем узлы только на отрезке, примыкающем к оси.
            if cluster_edges && (isreal(a) || isreal(b))
                t = (1+(isreal(a) ? u : -u))/2
                start = isreal(a) ? a : b
                delta = isreal(a) ? b-a : a-b
                push!(x,start+t^3*delta)
                push!(weights,3t^2*w*dz*step/(2π))
                push!(group,region)
                continue
            end
            push!(x,a+(u+1)*dz)
            push!(weights,w*dz*step/(2π))
            push!(group,region)
        end
    end
    height=n/16
    q=gauss_rule(nin)
    y=0.
    while y<height
        next=min(height,iszero(y) ? .25 : 4y)
        leg(im*y,im*next,1,q)
        leg(n+im*next,n+im*y,1,q)
        y=next
    end
    for j=0:15
        leg(j*height+im*height,(j+1)*height+im*height,1,q)
    end
    v=gauss_rule(nout)
    # Для каждой полосы собственная пара лучей от нижнего и верхнего
    # края. Концы ±bound лежат за всеми полюсами (проверяется по кольцу).
    # Вычитания из единицы и замены удалённого края нормировкой нет.
    for (lo,hi,g) in (((-bound-first)/step,0.,2),(Float64(n),(bound-first)/step,3))
        for (a,sign) in ((lo,1),(hi,-1))
            y=0.
            while y<bound/step
                next=iszero(y) ? .125 : y*3
                leg(a+im*(sign>0 ? y : next),a+im*(sign>0 ? next : y),g,v)
                y=next
            end
            for (u,w) in zip(v.nodes,v.weights)
                t=2y/(1-u)
                push!(x,complex(a,t))
                push!(weights,im*sign*w*(t/(1-u))*step/(2π))
                push!(group,g)
            end
        end
    end
    return (;x,z=first.+step.*x,weights,group)
end

# На интервалах, удалённых от краёв, коэффициенты Коши интерполируются
# как гладкие функции положения узла. Сами матрицы ширины и их
# ограниченные производные берутся без отдельного сглаживания.
function _area_mass_panel(a,b,count)
    n=b-a+1
    if n<=count
        return (;index=a:b,knots=collect(a:b).-0.5,C=nothing)
    end
    t=[(j-.5)/count for j=1:count]
    x=cospi.(t)
    y=[(-1)^j*sinpi(t[j]) for j=1:count]
    C=zeros(count,n)
    for i=1:n
        u=2*(i-1)/(n-1)-1
        exact=findfirst(==(u),x)
        if isnothing(exact)
            @views C[:,i].=y./(u.-x)
            @views C[:,i]./=sum(C[:,i])
        else
            C[exact,i]=1.
        end
    end
    return (;index=a:b,knots=(a+b-1)/2 .+ ((n-1)/2).*x,C)
end

function _area_mass_grid(n,count)
    cuts=[0,n]
    d=32
    while d<n/2
        push!(cuts,d,n-d)
        d*=2
    end
    append!(cuts,round.(Int,range(0,n,length=17)))
    sort!(unique!(cuts))
    return [_area_mass_panel(a+1,b,(a==0 || b==n) ? b-a : count) for (a,b) in zip(cuts[1:end-1],cuts[2:end])]
end

function _area_mass_plan(n,first,step,bound,nin,nout,count)
    arc=_area_mass_path(n,first,step,bound,nin,nout)
    panels=_area_mass_grid(n,count)
    knots=reduce(vcat,(u.knots for u in panels))
    l=length(knots)
    table=_smooth_table(60)
    S=Array{ComplexF64}(undef,3l,length(arc.x))
    for (j,z) in enumerate(arc.x),i=1:l
        S[i,j],S[l+i,j],S[2l+i,j]=_smooth_kernel(z-knots[i],table)
    end
    return (;arc,panels,S,l,n,first,step)
end

function _area_mass_pack(plan,W,D,F)
    (;panels,n,l)=plan
    rows=size(W,1)*size(W,2)
    B=zeros(ComplexF64,rows,3l)
    for (d,A) in enumerate((W,D,F))
        offset=(d-1)*l
        P=reshape(A,rows,n)
        for (;index,knots,C) in panels
            q=length(knots)
            Y=view(B,:,offset+1:offset+q)
            V=view(P,:,index)
            if isnothing(C)
                Y.=V
            else
                mul!(reshape(reinterpret(Float64,Y),2rows,q),
                     reshape(reinterpret(Float64,V),2rows,length(index)),transpose(C))
            end
            offset+=q
        end
    end
    return B
end

function _area_mass_green!(ws,z,S,r,chain)
    (;c,a,b,cache)=ws
    _field_marginal!(a,c,z,S)
    _field_inverse!(a)
    _field_right!(a.right,a.B,c.T,c.r)
    mul!(view(cache,:,:,1),transpose(view(c.T,:,c.r+1:c.r+2)),a.right)
    tails=ntuple(i->_field_feeds!(view(b.feeds,:,i),nothing,chain,cache,1,0,0,i,b.trial),2)
    _field_marginal!(b,c,z,S)
    G,_=_field_central!(b,c,z,tails,nothing,nothing,S,true)
    return view(G,1:r,1:r)
end

function _area_mass_integrate(ws,chain,plan,W,D,F)
    r=ws.c.r
    (;arc,S,n)=plan
    size(W)==size(D)==size(F)==(r,r,n) || throw(DimensionMismatch("узлы сплайна"))
    coefficients=_area_mass_pack(plan,W,D,F)
    out=ntuple(_->zeros(ComplexF64,r,r),3)
    # Не храним матрицы G для всей дуги и обеих пар внешних лучей.
    buffer=Matrix{ComplexF64}(undef,r*r,64)
    for indices in Iterators.partition(eachindex(arc.z),64)
        Σ=view(buffer,:,1:length(indices))
        mul!(Σ,coefficients,view(S,:,indices))
        for (i,j) in enumerate(indices)
            G=_area_mass_green!(ws,arc.z[j],reshape(view(Σ,:,i),r,r),r,chain)
            out[arc.group[j]] .+= arc.weights[j].*G
        end
    end
    inner,left,right=map(a->im*(a-a'),out)
    return (;inner,left,right)
end
