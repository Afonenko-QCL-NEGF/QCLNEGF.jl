# Контроль причинного продолжения на одной позиции кольца. Γ постоянна
# в каждой ячейке, снаружи равна нулю. Дисперсия за обоими краями
# остаётся ненулевой. Такая опора не меняет ни r, ни h рабочего шага.
function _field_band_model(chain,k,U,step,stride,lo,W)
    r = size(chain.frame,2)
    n = size(W,3)
    size(W)==(r,r,n) && n>0 && ndims(W)==3 ||
        throw(DimensionMismatch("оси ширины спектральной опоры"))
    0<step<Inf && stride isa Int && isfinite(lo) && all(isfinite,W) ||
        throw(ArgumentError("неверные узлы спектральной опоры"))
    mass = zeros(ComplexF64,r,r)
    for cell in eachslice(W;dims=3)
        scale = max(norm(cell),floatmin(Float64))
        norm(cell-cell')<=1.e-10*scale && eigmin(Hermitian(cell))>=-1.e-10*scale ||
            throw(ArgumentError("ширина для опорного продолжения не положительна"))
        mass .+= cell
    end
    v = step*stride
    H = _field_band_hamiltonian(chain,k,U,v)
    c = _field_reduce(chain,_field_frame(chain),k,U,v,Inf)
    # Блочный эрмитов оператор состоит из цепи H и континуума
    # в сдвинутых полосах. К норме диагональной части добавляем
    # границу для связи, квадрат которой равен интегралу Γ/(2π).
    hi = lo+n*step
    offset = chain.periods÷2
    extent = max(abs(lo),abs(hi))+offset*abs(v)
    bound = 2*(max(opnorm(H,Inf),extent)+sqrt(norm(mass)*step/(2π)))
    isfinite(bound) && bound>extent || throw(ArgumentError("неверная граница спектра"))
    return (;chain,c,k,U=copy(U),step,stride,lo,hi,n,r,bound,offset,W=reshape(W,r*r,n))
end

# Ячейка j занимает [j-1,j]. Нижнюю линию читаем сверху,
# сохраняя скачок −iΓ/2. Края ячеек на самой оси исключены.
function _field_band_kernel!(out,x)
    size(out,2)==length(x) || throw(DimensionMismatch("коэффициенты продолжения"))
    for (i,u) in enumerate(x)
        isfinite(u) && imag(u)>=0 || throw(ArgumentError("неверная точка продолжения"))
        if isreal(u)
            t = real(u)
            isinteger(t) && 0<=t<=size(out,1) && throw(ArgumentError("узел на скачке ширины"))
            for j in axes(out,1)
                d = t-j
                a = -1<d<0 ? complex(log(abs((d+1)/d))/(2π),-.5) : log1p(1/d)/(2π)
                out[j,i] = a
            end
        else
            for j in axes(out,1)
                d = u-j
                out[j,i] = (abs(d+1)<.25 ? log(d+1)-log(d) : log1p(inv(d)))/(2π)
            end
        end
    end
    return out
end

function _field_band_sigma(model,x;tile=128)
    (;W,r,n) = model
    tile isa Int && tile>0 || throw(ArgumentError("размер блока продолжения"))
    work = Matrix{ComplexF64}(undef,n,min(length(x),tile))
    out = Matrix{ComplexF64}(undef,r*r,length(x))
    for rows in Iterators.partition(eachindex(x),tile)
        coeff = _field_band_kernel!(view(work,:,1:length(rows)),view(x,rows))
        mul!(view(out,:,rows),W,coeff)
    end
    return reshape(out,r,r,length(x))
end

function _field_band_workspace(model)
    (;c) = model
    return (;solver=_field_chain_workspace(c,nothing),temp=Vector{ComplexF64}(undef,size(c.h,1)))
end

# На дуге аналитичность требуется для одного и того же конечного
# гамильтониана при всех z. Концы в координатах не перемещаются.
function _field_band_resolvent!(ws,model,z,S)
    (;chain,c,stride,step,r,offset) = model
    (;solver,temp) = ws
    size(S)==(r,r,chain.periods) || throw(DimensionMismatch("сдвинутые самоэнергии"))
    center = offset+1
    tails = ntuple(2) do side
        sign = 2side-3
        g = complex(side==1 ? chain.left : chain.right)
        endpoint = view(c.T,:,r+3-side)
        for m in offset:-1:1
            t = z+step*(sign*m*stride)
            _field_marginal!(solver,c,t,view(S,:,:,center+sign*m))
            G = _field_attach!(solver,c.T,r,side==1 ? (g,0.0im) : (0.0im,g))
            mul!(temp,G,endpoint)
            g = chain.hop^2*dot(endpoint,temp)
        end
        return g
    end
    _field_marginal!(solver,c,z,view(S,:,:,center))
    G = _field_attach!(solver,c.T,r,tails)
    return view(G,1:r,1:r)
end

function _field_band_integrate(model,order;tile=8)
    (;chain,n,lo,step,bound,offset,r,stride) = model
    order isa Int && 2<=order<=128 && tile isa Int && tile>0 ||
        throw(ArgumentError("неверная квадратура полосы"))
    path = _area_mass_path(n,lo,step,bound,order,order;cluster_edges=true)
    ws = _field_band_workspace(model)
    out = ntuple(_->zeros(ComplexF64,r,r),3)
    shifts = stride.*(-offset:offset)
    for rows in Iterators.partition(eachindex(path.z),tile)
        x = vec(shifts .+ transpose(view(path.x,rows)))
        sigma = reshape(_field_band_sigma(model,x),r,r,chain.periods,length(rows))
        for (i,j) in enumerate(rows)
            G = _field_band_resolvent!(ws,model,path.z[j],view(sigma,:,:,:,i))
            out[path.group[j]] .+= path.weights[j].*G
        end
    end
    inner,left,right = map(a->im*(a-a'),out)
    return (;inner,left,right)
end

# Прямое интегрирование по одной позиции в каждой исходной ячейке.
# В запасе с обеих сторон явно задаётся та же дисперсия. В каждый
# центральный блок входят ровно periods периодов с неподвижными концами.
function _field_band_axis(model,phase;workers=1)
    (;chain,k,U,n,r,offset,stride,lo,step) = model
    phase isa Real && 0<phase<1 && workers isa Int && workers>0 ||
        throw(ArgumentError("неверная позиция внутри энергетической ячейки"))
    pad = abs(stride)*offset
    x = phase .+ (-pad:n+pad-1)
    S = _field_band_sigma(model,x)
    z = complex.(lo .+ step.*x)
    single = (;chain...,diagonal=chain.diagonal[:,k:k])
    basis = _field_frame(single)
    data = _field_chain(single,basis,z,reshape(S,r,r,:,1),U,step,stride,workers;projected_only=true)
    rows = pad+1:pad+n
    G = data.green[:,:,rows,1]
    integral = dropdims(sum(G;dims=3);dims=3)
    inner = (im*step/(2π)) .* (integral-integral')
    return (;inner,G,sigma=S[:,:,rows])
end
