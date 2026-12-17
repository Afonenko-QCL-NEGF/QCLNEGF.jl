struct CausalRows
    query::Matrix{Float64}
    rows::Matrix{Int}
    kinetic::SparseMatrixCSC{Float64,Int}
    pv::Matrix{Float64}
end

function stable_local_log(edge,z,width)
    edge == 0 && return 0.0
    ratio = width/z
    return abs(ratio) <= 0.5 ? log1p(ratio) : log(abs(edge/z))
end

function nodal_hat_pv(q,a,b,c)
    dl,dr = b-a,c-b
    z = q-b
    iszero(z) && return log(dl/dr)/(2π)
    # При сдвиге намного меньше шага dl/z и dr/z могут переполниться.
    # Выделяем общий log|z| до вычитания двух больших слагаемых.
    if abs(z)<floatmin(Float64)*max(dl,dr) && abs(z)<min(dl,dr)
        u,v = z/dl,z/dr
        l,r = log1p(u),log1p(-v)
        t = log(abs(z))
        return (log(dl/dr)+l-r+u*(log(dl)-t+l)+v*(log(dr)-t+r))/(2π)
    end
    left,right = q-a,q-c
    return (left/dl*stable_local_log(left,z,dl)+right/dr*stable_local_log(right,z,-dr))/(2π)
end

# A triangular hat on a uniform grid has a Toeplitz PV transform, including
# the first/last node iff both taper cells also span one step. The FFT changes
# only the order of summation. The dense path retains the actual nodal abscissae.
struct _UniformHatPV{F,B}
    nodes::Int
    kernel::Vector{ComplexF64}
    forward::F
    backward::B
    batch::Int
    corner::Float64
end

# FFTW plans and per-worker scratch must use the same SIMD alignment.
function _pv_workspace(n,batch)
    storage = Vector{ComplexF64}(undef,n*batch+3)
    skip = Int(mod(-UInt(pointer(storage)),UInt(64)) ÷ sizeof(ComplexF64))
    return reshape(view(storage,skip+1:skip+n*batch),n,batch)
end

function packed_pv(energy,support=tapered_support(energy); fft=false, batch=8)
    n = length(energy)
    length(support)==n+2 && view(support,2:n+1)==energy &&
        n>=2 && all(isfinite,support) && all(>(0),diff(support)) ||
        throw(ArgumentError("expected ordered energies with one taper node at each edge"))
    fft || return [nodal_hat_pv(x,support[j],support[j+1],support[j+2])
        for x in energy,j in 1:n]
    step = (last(energy)-first(energy))/(n-1)
    tol = 32eps(Float64)*maximum(abs,support)
    step > 2tol && all(dx->abs(dx-step)<=tol,diff(support)) ||
        throw(ArgumentError("FFT of linear hats requires one uniform spacing including both tapers"))
    batch>0 || throw(ArgumentError("positive FFT batch required"))
    # Embed the finite Toeplitz operator in a smooth-length circulant.
    # At length 2n−2 the extreme opposite lags share one bin. Its coefficient
    # stays zero. Apply just these two corner entries outside the convolution.
    len = nextprod((2,3,5),2n-2)
    corner = len==2n-2 ? nodal_hat_pv(Float64(n-1),-1.,0.,1.) : 0.
    kernel = zeros(ComplexF64,len)
    for lag in 1:(len==2n-2 ? n-2 : n-1)
        kernel[lag+1] = nodal_hat_pv(Float64(lag),-1.,0.,1.)
        kernel[len-lag+1] = -kernel[lag+1]
    end
    transform = N.FFTW.plan_fft!(kernel;flags=N.FFTW.ESTIMATE,num_threads=1)
    transform*kernel
    kernel ./= len
    prototype = _pv_workspace(len,batch)
    opts = (;flags=N.FFTW.ESTIMATE,num_threads=1)
    forward = N.FFTW.plan_fft!(prototype,1;opts...)
    backward = N.FFTW.plan_bfft!(prototype,1;opts...)
    return _UniformHatPV(n,kernel,forward,backward,batch,corner)
end

_pv_workspace(pv) = nothing
_pv_workspace(pv::_UniformHatPV) = _pv_workspace(length(pv.kernel),pv.batch)

"""
    mul_packed_pv!(out, gamma, pv)

Применяет дисперсионный оператор `pv` из обработчика `used_sink` к
упакованному уширению `gamma` с энергиями по столбцам. Записывает
эрмитову часть в отдельную действительную матрицу `out` тех же размеров.
Причинная константа и регулятор сюда не входят. Оператор можно использовать
параллельно для разных колец с раздельными выходными буферами.
"""
mul_packed_pv!(out,gamma,pv::AbstractMatrix) = mul!(out,gamma,transpose(pv))
mul_packed_pv!(out,gamma,pv,::Nothing) = mul_packed_pv!(out,gamma,pv)

function mul_packed_pv!(out,gamma,pv::_UniformHatPV,
        buffer::AbstractMatrix{ComplexF64}=_pv_workspace(pv))
    size(out)==size(gamma) && size(gamma,2)==pv.nodes ||
        throw(DimensionMismatch("packed causal product must span the energy axis"))
    axes(buffer)==(axes(pv.kernel,1),Base.OneTo(pv.batch)) ||
        throw(DimensionMismatch("FFT workspace must match the transform and batch lengths"))
    rows = size(gamma,1)
    for start in 1:2pv.batch:rows
        fill!(buffer,0)
        pairs = min(pv.batch,cld(rows-start+1,2))
        @inbounds for j in 1:pairs
            i = start+2(j-1)
            for e in 1:pv.nodes
                buffer[e,j] = complex(gamma[i,e],i<rows ? gamma[i+1,e] : 0.)
            end
        end
        pv.forward*buffer
        buffer .*= pv.kernel
        pv.backward*buffer
        if !iszero(pv.corner)
            @inbounds for j in 1:pairs
                i = start+2(j-1)
                first = complex(gamma[i,1],i<rows ? gamma[i+1,1] : 0.)
                last = complex(gamma[i,end],i<rows ? gamma[i+1,end] : 0.)
                buffer[1,j] -= pv.corner*last
                buffer[pv.nodes,j] += pv.corner*first
            end
        end
        @inbounds for j in 1:pairs
            i = start+2(j-1)
            for e in 1:pv.nodes
                out[i,e] = real(buffer[e,j])
                i<rows && (out[i+1,e] = imag(buffer[e,j]))
            end
        end
    end
    return out
end

function CausalRows(energies, shifted; support=tapered_support(energies))
    nq,nshifts = size(shifted)
    ne = length(energies)
    length(support)==ne+2 && view(support,2:ne+1)==energies && all(diff(support) .> 0) ||
        throw(ArgumentError("invalid causal support"))
    all(isfinite,shifted) || throw(ArgumentError("nonfinite shifted energies"))
    snapped = Array{Float64}(shifted)
    gap = 64eps(Float64)*max(maximum(abs,energies),1)
    @inbounds for i in eachindex(snapped)
        q = snapped[i]
        high = min(searchsortedfirst(energies,q),ne)
        low = max(high-1,1)
        closest = abs(q-energies[high]) <= abs(q-energies[low]) ? high : low
        if abs(q-energies[closest]) <= gap
            snapped[i] = energies[closest]
        end
    end
    # Distinct shifted nodes alone determine the PV rows. In particular at
    # zero field every period uses the same nE rows, not nperiods×nE.
    points = unique(vec(snapped))
    lookup = Dict(value=>i for (i,value) in enumerate(points))
    rows = map(x->lookup[x],snapped)
    pv = Matrix{Float64}(undef,length(points),ne)
    @inbounds for e in eachindex(energies), i in eachindex(points)
        pv[i,e] = nodal_hat_pv(points[i],support[e],support[e+1],support[e+2])
    end
    ri,ci,values = Int[],Int[],Float64[]
    for (i,q) in enumerate(points)
        if first(support) <= q <= last(support)
            lo = clamp(searchsortedlast(support,q;lt=(<)),1,ne+1)
            x = (q-support[lo])/(support[lo+1]-support[lo])
            if lo > 1 && x != 1
                push!(ri,i); push!(ci,lo-1); push!(values,1-x)
            end
            if lo <= ne && x != 0
                push!(ri,i); push!(ci,lo); push!(values,x)
            end
        end
    end
    return CausalRows(snapped,rows,sparse(ri,ci,values,length(points),ne),pv)
end

function sample_packed_ring(plan::CausalRows, occupation, reference; compact=false)
    r2,parts,ne = size(occupation)
    rank = isqrt(r2)
    rank^2==r2 && parts==2 && size(reference)==(rank,rank) && ne==size(plan.kinetic,2) ||
        throw(DimensionMismatch("packed ring requires rank²×LG×E"))
    return sample_real_ring(plan,transpose(view(occupation,:,1,:)),
        transpose(view(occupation,:,2,:)),reference;compact)
end

function sample_real_ring(plan,lk,gk,reference;compact=false)
    rank = size(reference,1)
    l,g = plan.kinetic*lk,plan.kinetic*gk
    dispersive = plan.pv*(lk+gk)
    result = Array{ComplexF64}(undef,rank,rank,3,size(plan.pv,1))
    @views for i in axes(result,4)
        r,d,f = result[:,:,1,i],result[:,:,2,i],result[:,:,3,i]
        unpack_hermitian!(r,dispersive[i,:])
        unpack_hermitian!(d,l[i,:])
        unpack_hermitian!(f,g[i,:])
        d .*= im
        f .*= -im
        r .+= reference .+ (f .- d)./2
    end
    compact && return result
    length(plan.rows)==size(result,4) && return reshape(result,rank,rank,3,size(plan.rows)...)
    return result[:,:,:,plan.rows]
end

function tapered_support(ε, edges=nothing)
    length(ε) >= 2 && all(isfinite, ε) && all(>(0), diff(ε)) ||
        throw(ArgumentError("energy support must be finite and strictly increasing"))
    lo, hi = isnothing(edges) ? (2ε[1]-ε[2], 2ε[end]-ε[end-1]) : edges
    isfinite(lo) && isfinite(hi) && lo < first(ε) && hi > last(ε) ||
        throw(ArgumentError("causal taper must extend beyond both band edges"))
    return [lo; ε; hi]
end

# PV integral of one triangular hat against 1/(2π(E-x)). The two endpoint
# terms with zero coefficients are assigned their finite limits explicitly.
function hat_pv(E, left, center, right)
    a, b, c = E-left, E-center, E-right
    dl, dr = center-left, right-center
    iszero(b) && return log(dl/dr)/(2π)
    ql, qr = dl/b, -dr/b
    hl = iszero(a) ? 0.0 : a/dl * (abs(ql) <= 0.5 ? log1p(ql) : log(abs(a/b)))
    hr = iszero(c) ? 0.0 : c/dr * (abs(qr) <= 0.5 ? log1p(qr) : log(abs(c/b)))
    return (hl + hr)/(2π)
end

function point_sources(energy, point)
    first(energy) <= point <= last(energy) || return (0, 0, 0.0)
    left = searchsortedlast(energy, point; lt=(<))
    left == lastindex(energy) && return (left, left, 0.0)
    right = left+1
    return (left, right, (point-energy[left])/(energy[right]-energy[left]))
end

@inline function hermitian_width(family, e, m, a, b)
    difference = family.Σᵍ[e, m, a, b] - family.Σˡ[e, m, a, b]
    transpose = family.Σᵍ[e, m, b, a] - family.Σˡ[e, m, b, a]
    return 0.5im*(difference-conj(transpose))
end

"""Geometry for real-axis PV evaluation over the finite chain."""
struct CausalGeometry
    energy::Vector{Float64}
    support::Vector{Float64}
    constant::Matrix{ComplexF64}
    drop::Float64
    periods::Int
end

"""Pack the upper triangular local width of one ring for small real BLAS batches."""
struct CausalRing
    geometry::CausalGeometry
    local_sum::SelfEnergyFamily
    gamma::Matrix{Float64}
    triangle::Vector{Tuple{Int,Int}}
end

function CausalRing(geometry, local_sum)
    ne = length(geometry.energy)
    nb = size(geometry.constant, 1)
    triangle = [(a,b) for b in 1:nb for a in 1:b]
    gamma = Matrix{Float64}(undef, ne, 2length(triangle))
    @inbounds for (i,(a,b)) in enumerate(triangle), e in 1:ne
        gamma[e,2i-1], gamma[e,2i] = reim(hermitian_width(local_sum,e,1,a,b))
    end
    return CausalRing(geometry, local_sum, gamma, triangle)
end

function kinetic_row(g, point)
    energy, support = g.energy, g.support
    first(support) < point < first(energy) &&
        return (0, 1, (point-first(support))/(first(energy)-first(support)))
    last(energy) < point < last(support) &&
        return (length(energy), 0, (point-last(energy))/(last(support)-last(energy)))
    return point_sources(energy, point)
end

@inline function sources_at(field, row, k, a, b)
    left, right, fraction = row
    low = iszero(left) ? 0.0im : field[left,k,a,b]
    iszero(fraction) && return low
    high = iszero(right) ? 0.0im : field[right,k,a,b]
    return (1-fraction)*low + fraction*high
end

function source_triplets(ring, points; block_size=192)
    g = ring.geometry
    ns, nb, ne = length(points), size(g.constant, 1), length(g.energy)
    local_field = N._empty_selfenergy(ns, 1, nb)
    for first_q in 1:block_size:ns
        last_q = min(first_q+block_size-1, ns)
        indices = first_q:last_q
        H = Matrix{Float64}(undef, length(indices), ne)
        @inbounds for e in 1:ne, (row, q) in enumerate(indices)
            H[row,e] = hat_pv(points[q], g.support[e], g.support[e+1], g.support[e+2])
        end
        result = H * ring.gamma
        fill_triplets!(local_field, ring, points, indices, result)
    end
    return local_field
end

function fill_triplets!(local_field, ring, points, indices, pv)
    g, source = ring.geometry, ring.local_sum
    @inbounds for (row,q) in enumerate(indices)
        kinetic = kinetic_row(g, points[q])
        for (i,(a,b)) in enumerate(ring.triangle)
            rab = g.constant[a,b]+complex(pv[row,2i-1],pv[row,2i])
            lab = sources_at(source.Σˡ,kinetic,1,a,b)
            gba = sources_at(source.Σᵍ,kinetic,1,b,a)
            gab = sources_at(source.Σᵍ,kinetic,1,a,b)
            lba = sources_at(source.Σˡ,kinetic,1,b,a)
            anti = (gab-lab-conj(gba-lba))/4
            local_field.Σᴿ[q,1,a,b] = rab+anti
            local_field.Σᴿ[q,1,b,a] = conj(rab)-conj(anti)
            local_field.Σˡ[q,1,a,b] = lab
            local_field.Σˡ[q,1,b,a] = lba
            local_field.Σᵍ[q,1,a,b] = gab
            local_field.Σᵍ[q,1,b,a] = gba
        end
    end
    return local_field
end

function shifted_rows(g, x)
    n = length(x)
    offsets = -g.periods:g.periods
    translated = [point + shift*g.drop for point in x, shift in offsets]
    # Equal translated energies share the same PV evaluation.
    points = unique(vec(translated))
    by_value = Dict(value => i for (i, value) in enumerate(points))
    rows = [[(by_value[translated[e,j]]=>1.0,) for e in 1:n] for j in axes(translated,2)]
    return points, rows
end
