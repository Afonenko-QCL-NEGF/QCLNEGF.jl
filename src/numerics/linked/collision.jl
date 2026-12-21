const COLLISION_CHANNELS = (:LO,:acoustic,:impurity,:IFR,:alloy)

struct LocalCollisionKernels{LO,IMP}
    coordinate_frame::Matrix{ComplexF64}
    weights_k::Vector{Float64}
    acoustic::Vector{Float64}
    alloy::Vector{Float64}
    interface_probes::Matrix{ComplexF64}
    interface_pair::Matrix{Float64}
    lo_covariance::LO
    impurity_covariance::IMP
    lo_plus::SparseMatrixCSC{Float64,Int}
    lo_minus::SparseMatrixCSC{Float64,Int}
    bose::Float64
    la::Union{Nothing,InelasticLA}
    # Строка D — диагональ одной локальной вершины в физических координатах.
    # Амплитудные зонды и D не могут действовать одновременно.
    interface_products::Union{Nothing,Matrix{Float64}}
    impurity_model::Symbol
    impurity_debye_nm_inv::Union{Nothing,Float64}
    impurity_radial::Symbol
end

# Обратная совместимость для прямого конструктора прежних амплитудных ядер.
LocalCollisionKernels(q,w,a,b,P,R,L,I,plus,minus,n,la) =
    LocalCollisionKernels(q,w,a,b,P,R,L,I,plus,minus,n,la,nothing)
LocalCollisionKernels(q,w,a,b,P,R,L,I,plus,minus,n,la,D) =
    LocalCollisionKernels(q,w,a,b,P,R,L,I,plus,minus,n,la,D,:single_2d,nothing,:node)
LocalCollisionKernels{LO,IMP}(q,w,a,b,P,R,L,I,plus,minus,n,la,D) where {LO,IMP} =
    LocalCollisionKernels{LO,IMP}(q,w,a,b,P,R,L,I,plus,minus,n,la,D,:single_2d,nothing,:node)

_ifr_vertex(v) = isnothing(v.interface_products) ? :amplitude : :local_product

# Входы Мацубары, нижней опоры и рестарта уже используют эту общую
# проверку. Для архивного варианта форма состояния остаётся прежней.
function _mark_ifr_vertex(state,v)
    if _ifr_vertex(v)===:local_product
        state = (;state...,ifr_vertex=:local_product)
    end
    v.impurity_model===:single_2d && return state
    return (;state...,v.impurity_model,v.impurity_debye_nm_inv)
end

function _check_ifr_vertex(state,v)
    get(state,:ifr_vertex,:amplitude)===_ifr_vertex(v) ||
        throw(ArgumentError("изменилась пространственная вершина шероховатости"))
    if v.impurity_model===:single_2d
        !haskey(state,:impurity_model) && !haskey(state,:impurity_debye_nm_inv) ||
            throw(ArgumentError("в состоянии задана другая модель примесей"))
    else
        get(state,:impurity_model,nothing)===v.impurity_model &&
            get(state,:impurity_debye_nm_inv,nothing)===v.impurity_debye_nm_inv ||
            throw(ArgumentError("изменились модель или экранирование примесей"))
    end
    return true
end

function _check_impurity_transfer(a,b)
    a.impurity_model===b.impurity_model===:single_2d && return nothing
    a.impurity_model===b.impurity_model && a.impurity_debye_nm_inv===b.impurity_debye_nm_inv &&
        a.impurity_radial===b.impurity_radial ||
        throw(ArgumentError("для переноса нужны прежние модель и мера примесей"))
    return nothing
end

function _interface_gram(v)
    D = v.interface_products
    isnothing(D) && return nothing
    isempty(v.interface_probes) && size(D,2)==size(v.coordinate_frame,1) &&
        size(D,1)>0 && all(isfinite,D) || throw(ArgumentError("неверная локальная вершина IFR"))
    C = D'*D
    all(isfinite,C) || throw(ArgumentError("переполнение ковариации IFR"))
    return C
end


# Reuse the already validated vertices and projected interface probes.
function _kernels_with_lo_transfers(v, plus, minus)
    return typeof(v)(v.coordinate_frame, v.weights_k, v.acoustic, v.alloy,
        v.interface_probes, v.interface_pair, v.lo_covariance, v.impurity_covariance,
        plus, minus, v.bose, v.la, v.interface_products,
        v.impurity_model,v.impurity_debye_nm_inv,v.impurity_radial)
end

"""Build local kernels from device-supplied spatial vertices and energy translations.

Covariances use (z,z′,incoming k,outgoing k), before multiplication by wk.
Interface rows are interpolation probes in the physical coordinate period.
When restoring archived probes already expressed in the columns of `q`,
pass `projected_interface_probes=true` to keep their recorded representation.

Для восстановленных ковариаций примесей задайте исходную меру
`impurity_radial` и модель `impurity_model`. Только для `:periodic_debye`
нужна также исходная `impurity_debye_nm_inv` в нм⁻¹.
"""
function LocalCollisionKernels(q, wk, acoustic, alloy, interface_sites, interface_pair,
        lo_covariance, impurity_covariance, lo_plus, lo_minus, bose;
        projected_interface_probes::Bool=false,impurity_model=:single_2d,
        impurity_debye_nm_inv=nothing,impurity_radial=:node)
    impurity_radial in (:node,:cell_pair) &&
        ((impurity_model===:single_2d && isnothing(impurity_debye_nm_inv)) ||
         (impurity_model===:periodic_debye && impurity_debye_nm_inv isa Float64 &&
            isfinite(impurity_debye_nm_inv) && impurity_debye_nm_inv>0)) ||
        throw(ArgumentError("несогласованные модель, экран и мера примесей"))
    nz,r = size(q)
    nk = length(wk)
    expected_probe_columns = projected_interface_probes ? r : nz
    length(acoustic) == length(alloy) == nz && size(interface_sites,2)==expected_probe_columns ||
        throw(DimensionMismatch("spatial strengths or interface probe coordinates differ"))
    if projected_interface_probes
        all(isfinite,interface_sites) ||
            throw(ArgumentError("nonfinite archived interface probes"))
    end
    size(interface_pair) == (nk,nk) || throw(DimensionMismatch("interface covariance requires both radial axes"))
    size(lo_covariance) == size(impurity_covariance) == (nz,nz,nk,nk) ||
        throw(DimensionMismatch("spatial covariances require two site and two radial axes"))
    size(lo_plus) == size(lo_minus) && size(lo_plus,1)==size(lo_plus,2) ||
        throw(DimensionMismatch("LO transfer pair requires a square common energy measure"))
    all(>(0),wk) && bose>=0 || throw(ArgumentError("negative physical weights"))
    rank_error = norm(q' * q - I)/sqrt(r)
    rank_error < 1e-10 || throw(ArgumentError("local coordinate frame must be orthonormal"))
    probes = projected_interface_probes ? interface_sites : interface_sites*q
    return LocalCollisionKernels(Matrix{ComplexF64}(q), collect(Float64,wk),
        collect(Float64,acoustic),collect(Float64,alloy),Matrix{ComplexF64}(probes),
        Matrix{Float64}(interface_pair),lo_covariance,impurity_covariance,
        sparse(Float64.(lo_plus)),sparse(Float64.(lo_minus)),Float64(bose),nothing,nothing,
        impurity_model,impurity_debye_nm_inv,impurity_radial)
end

function contract_spatial!(dest, fields, cov, weights, k_out)
    fill!(dest,0)
    @views for kin in eachindex(weights)
        phase = fields[:,:,kin]
        kernel = cov[:,:,kin,k_out]
        w = weights[kin]
        @inbounds @simd for i in eachindex(dest)
            dest[i] += w*kernel[i]*phase[i]
        end
    end
    return dest
end

function _collision_workspace(ker;spatial=true)
    nz,r = size(ker.coordinate_frame)
    nk = length(ker.weights_k)
    faces = size(ker.interface_probes,1)
    ifr = _interface_gram(ker)
    block = spatial || !isnothing(ifr) ? nz : 0
    return (;ifr,zbuf=zeros(ComplexF64,block,block),reduced=zeros(ComplexF64,r,r),
        qtemp=zeros(ComplexF64,nz,r),site_temp=zeros(ComplexF64,faces,r),
        fields=Array{ComplexF64}(undef,block,block,nk),
        occupation=zeros(ComplexF64,r,r),z_charge=zeros(Float64,nz),
        face_charge=zeros(Float64,faces,nk),charge=zeros(Float64,faces),
        shifted=zeros(Float64,r^2),reverse=zeros(Float64,r^2))
end

# The transposed sparse transfer stores all inputs of output e in one column.
# Apply it to one packed vector; never materialize a shifted r²×E×k field.
function _transfer_column!(out,green,c,e,k,transfer)
    fill!(out,0.)
    for j in transfer.colptr[e]:transfer.colptr[e+1]-1
        index = transfer.rowval[j]
        coeff = transfer.nzval[j]
        @views out .+= coeff .* green[:,c,index,k]
    end
    return out
end

function _scatter_elastic!(dest,green,ker,ws,c,e;spatial=true)
    (;zbuf,reduced,qtemp,site_temp,fields,occupation,z_charge,face_charge,charge) = ws
    q,site,wk = ker.coordinate_frame,ker.interface_probes,ker.weights_k
    fill!(z_charge,0)
    @views for kin in eachindex(wk)
        unpack_hermitian!(occupation,green[:,c,e,kin])
        mul!(qtemp,q,occupation)
        if spatial || !isnothing(ws.ifr)
            mul!(fields[:,:,kin],qtemp,q')
            for z in eachindex(z_charge)
                z_charge[z] += wk[kin]*real(fields[z,z,kin])
            end
        else
            for z in eachindex(z_charge)
                z_charge[z] += wk[kin]*real(dot(q[z,:],qtemp[z,:]))
            end
        end
        mul!(site_temp,site,occupation)
        for f in eachindex(charge)
            face_charge[f,kin] = real(dot(site[f,:],site_temp[f,:]))
        end
    end
    @views for (channel,strength) in ((2,ker.acoustic),(5,ker.alloy))
        channel==2 && !isnothing(ker.la) && continue
        qtemp .= (strength.*z_charge).*q
        mul!(reduced,q',qtemp)
        for kout in eachindex(wk)
            pack_hermitian!(dest[:,c,e,kout,channel],reduced)
        end
    end
    @views for kout in eachindex(wk)
        if isnothing(ws.ifr)
            fill!(charge,0)
            for kin in eachindex(wk)
                charge .+= wk[kin]*ker.interface_pair[kin,kout].*face_charge[:,kin]
            end
            site_temp .= charge.*site
            mul!(reduced,site',site_temp)
        else
            fill!(zbuf,0)
            for kin in eachindex(wk)
                zbuf .+= (wk[kin]*ker.interface_pair[kin,kout]).*fields[:,:,kin]
            end
            zbuf .*= ws.ifr
            mul!(qtemp,zbuf,q)
            mul!(reduced,q',qtemp)
        end
        pack_hermitian!(dest[:,c,e,kout,4],reduced)
        spatial || continue
        contract_spatial!(zbuf,fields,ker.impurity_covariance,wk,kout)
        mul!(qtemp,zbuf,q)
        mul!(reduced,q',qtemp)
        pack_hermitian!(dest[:,c,e,kout,3],reduced)
    end
    return nothing
end

function _scatter_lo!(out,ker,ws)
    (;zbuf,reduced,qtemp,fields) = ws
    q,wk = ker.coordinate_frame,ker.weights_k
    @views for kout in eachindex(wk)
        contract_spatial!(zbuf,fields,ker.lo_covariance,wk,kout)
        mul!(qtemp,zbuf,q)
        mul!(reduced,q',qtemp)
        pack_hermitian!(out[:,kout],reduced)
    end
    return nothing
end

function _scatter_energy!(dest,green,ker,ws,c,e,forward,backward,bose)
    _scatter_elastic!(dest,green,ker,ws,c,e)
    (;qtemp,fields,occupation,shifted,reverse) = ws
    q,wk = ker.coordinate_frame,ker.weights_k
    # The elastic site block is now dead. Reuse it for the shifted LO field.
    @views for kin in eachindex(wk)
        _transfer_column!(shifted,green,c,e,kin,forward)
        if bose>0
            _transfer_column!(reverse,green,c,e,kin,backward)
            shifted .= (1+bose).*shifted .+ bose.*reverse
        end
        unpack_hermitian!(occupation,shifted)
        mul!(qtemp,q,occupation)
        mul!(fields[:,:,kin],qtemp,q')
    end
    return _scatter_lo!(view(dest,:,c,e,:,1),ker,ws)
end

# Let B[z,i,a] = Q[z,i] * conj(Q[z,a]). With a spatial covariance C the
# outgoing (i,j) element equals sum_ab (B' C B)[i,a,j,b] X[a,b]. A real
# matrix on packed Hermitian inputs retains both real and imaginary parts.
function _packed_vertex!(T,G,r)
    row = 1
    @inbounds for j in 1:r, i in 1:j
        idx = i==j ? i : r + row
        for a in 1:r
            z = G[i,a,j,a]
            T[idx,a] = real(z)
            i==j || (T[idx+1,a] = imag(z))
        end
        col = r+1
        for b in 2:r, a in 1:b-1
            u,v = G[i,a,j,b],G[i,b,j,a]
            T[idx,col] = real(u+v)
            T[idx,col+1] = -imag(u-v)
            if i!=j
                T[idx+1,col] = imag(u+v)
                T[idx+1,col+1] = real(u-v)
            end
            col += 2
        end
        i==j || (row += 2)
    end
    return T
end

# При строго вещественных Q и C оператор X ↦ Qᵀ ( C ∘ (Q X Qᵀ) ) Q
# не смешивает вещественную симметричную и мнимую кососимметричную части.
# Обе части сохраняются даже при сколь угодно малой норме одной из них.
struct _SplitVertex
    sym::Matrix{Float64}
    skew::Matrix{Float64}
end

struct _SplitVertices
    lo::Matrix{_SplitVertex}
    impurity::Matrix{_SplitVertex}
    rank::Int
end

function _split_vertex(T,even,odd)
    @views all(iszero,T[even,odd]) && all(iszero,T[odd,even]) ||
        error("unexpected real/imaginary coupling in a real projected operator")
    return _SplitVertex(T[even,even],T[odd,odd])
end

function _packed_spatial_kernels(ker; split=true,workers::Int=Threads.nthreads(:default))
    workers>0 || throw(ArgumentError("positive worker count required"))
    q = ker.coordinate_frame
    exact = split && size(q,2)>1 && all(isreal,q) &&
        all(isreal,ker.lo_covariance) && all(isreal,ker.impurity_covariance)
    return _spatial_vertices(ker,Val(exact),min(workers,Threads.nthreads(:default)))
end

function _spatial_vertices(ker,::Val{split},workers) where split
    q = ker.coordinate_frame
    nz,r = size(q)
    nk = length(ker.weights_k)
    pairs = [(i,j) for j in 1:nk for i in 1:j]
    B = reshape([q[z,i]*conj(q[z,a]) for z in 1:nz,i in 1:r,a in 1:r],nz,r^2)
    even = [1:r; r+1:2:r^2]
    odd = r+2:2:r^2
    projected = map((ker.lo_covariance,ker.impurity_covariance)) do covariance
        @views all(covariance[:,:,i,j]==covariance[:,:,j,i] for (i,j) in pairs if i!=j) ||
            throw(ArgumentError("packed vertices require reciprocal radial covariances"))
        vertex = split ? _SplitVertex : Matrix{Float64}
        blocks = Matrix{vertex}(undef,nk,nk)
        N._production_worker_ranges!(length(pairs),min(length(pairs),workers);nested=true) do _,lo,hi
            buffer = Matrix{ComplexF64}(undef,nz,nz)
            tmp = similar(B)
            G = Matrix{ComplexF64}(undef,r^2,r^2)
            dense = split ? Matrix{Float64}(undef,r^2,r^2) : nothing
            @views for index in lo:hi
                i,j = pairs[index]
                buffer .= covariance[:,:,i,j]
                mul!(tmp,buffer,B)
                mul!(G,B',tmp)
                dest = split ? dense : Matrix{Float64}(undef,r^2,r^2)
                T = _packed_vertex!(dest,reshape(G,r,r,r,r),r)
                blocks[i,j] = blocks[j,i] = split ? _split_vertex(T,even,odd) : T
            end
        end
        blocks
    end
    split && return _SplitVertices(first(projected),last(projected),r)
    return (;lo=first(projected),impurity=last(projected))
end

# Исходная упаковка — r диагоналей и пары Re,Im над диагональю.
# Временная упаковка — r диагоналей, все Re, затем все Im.
@inline function _split_source_column!(target,source,r,m,e,k)
    @inbounds begin
        for i in 1:r
            target[i,e,k] = source[i,e,k]
        end
        for i in 1:m-r
            target[r+i,e,k] = source[r+2i-1,e,k]
            target[m+i,e,k] = source[r+2i,e,k]
        end
    end
end

@inline function _merge_vertex_column!(target,tmp,r,m,e,k)
    @inbounds begin
        for i in 1:2(m-r)
            tmp[i] = target[r+i,e,k]
        end
        for i in 1:m-r
            target[r+2i-1,e,k] = tmp[i]
            target[r+2i,e,k] = tmp[m-r+i]
        end
    end
end

function _apply_spatial_columns!(phonon,impurity,source,wk,vertices::_SplitVertices,parts,work,workers)
    d,n,nk = size(source)
    r = vertices.rank
    m = r*(r+1)÷2
    sym,skew = 1:m,m+1:d
    # Канал IFR перезаписывается целиком позднее, до этого он доступен
    # под временную перестановку компонент входного массива.
    total = n*nk
    N._production_worker_ranges!(total,min(total,workers);nested=true) do _,lo,hi
        for j in lo:hi
            _split_source_column!(work,source,r,m,mod1(j,n),cld(j,n))
        end
    end
    count = parts*nk
    N._production_worker_ranges!(count,min(count,workers);nested=true) do _,lo,hi
        tmp = Vector{Float64}(undef,d)
        @views for j in cld(lo,parts):cld(hi,parts)
            offset = (j-1)*parts
            first = fld(max(lo-1-offset,0)*n,parts)+1
            last = fld(min(hi-offset,parts)*n,parts)
            E = first:last
            for i in eachindex(wk)
                β = i==1 ? 0. : 1.
                l,h = vertices.lo[i,j],vertices.impurity[i,j]
                mul!(phonon[sym,E,j],l.sym,work[sym,E,i],wk[i],β)
                mul!(impurity[sym,E,j],h.sym,work[sym,E,i],wk[i],β)
                mul!(phonon[skew,E,j],l.skew,work[skew,E,i],wk[i],β)
                mul!(impurity[skew,E,j],h.skew,work[skew,E,i],wk[i],β)
            end
            for e in E
                _merge_vertex_column!(phonon,tmp,r,m,e,j)
                _merge_vertex_column!(impurity,tmp,r,m,e,j)
            end
        end
    end
    return nothing
end

function _apply_spatial_columns!(phonon,impurity,source,wk,vertices,parts,work,workers)
    # Each worker owns a contiguous set of columns. Keep the existing
    # ring partition for spectra. Kinetic batches can split between L and U.
    n = size(source,2)
    count = parts*length(wk)
    N._production_worker_ranges!(count,min(count,workers);nested=true) do _,lo,hi
        @views for j in cld(lo,parts):cld(hi,parts)
            offset = (j-1)*parts
            first = fld(max(lo-1-offset,0)*n,parts)+1
            last = fld(min(hi-offset,parts)*n,parts)
            E = first:last
            for i in eachindex(wk)
                A = source[:,E,i]
                β = i==1 ? 0. : 1.
                mul!(phonon[:,E,j],vertices.lo[i,j],A,wk[i],β)
                mul!(impurity[:,E,j],vertices.impurity[i,j],A,wk[i],β)
            end
        end
    end
    return nothing
end

function _apply_spatial_kernels!(out,occ,wk,vertices)
    workers = Threads.nthreads(:default)
    parts = min(size(occ,3),cld(workers,length(wk)))
    @views _apply_spatial_columns!(occ[:,2,:,:],out[:,1,:,:,3],occ[:,1,:,:],wk,vertices,parts,out[:,1,:,:,4],workers)
end

# Exact reciprocal integer shifts only. Visit each energy ladder along +m.
# The predecessor has been overwritten, so preserve one packed vector.
# The successor is still unshifted. The two tails are zero outside the band.
function _shift_kinetic_ladders!(phonon,bose,stride,workers)
    d,_,ne,nk = size(phonon)
    0 < stride < ne || throw(ArgumentError("kinetic LO shift must be inside the energy band"))
    count = 2nk
    N._production_worker_ranges!(count,min(count,workers);nested=true) do _,lo,hi
        previous = Vector{Float64}(undef,d)
        for group in lo:hi
            c,k = mod1(group,2),cld(group,2)
            plus,minus = c==1 ? (1+bose,bose) : (bose,1+bose)
            for first in 1:stride
                fill!(previous,0)
                for e in first:stride:ne
                    @inbounds @simd for i in 1:d
                        current = phonon[i,c,e,k]
                        next = e+stride≤ne ? phonon[i,c,e+stride,k] : 0.
                        phonon[i,c,e,k] = plus*next + minus*previous[i]
                        previous[i] = current
                    end
                end
            end
        end
    end
    return phonon
end

# L and U are independent inputs. Their columns share one spatial operator
# even away from FDT. Compute both at the incoming energy before translating.
function _scatter_kinetic_pair!(out,occ,ker,vertices,stride,acoustic! = scatter_la_packed!;
        workers::Int=Threads.nthreads(:default))
    Base.require_one_based_indexing(out,occ)
    workers>0 && !Base.mightalias(out,occ) ||
        throw(ArgumentError("paired scattering requires distinct arrays and positive workers"))
    d,_,ne,nk = size(occ)
    size(occ)==(size(ker.coordinate_frame,2)^2,2,size(ker.lo_plus,1),length(ker.weights_k)) ||
        throw(DimensionMismatch("invalid paired kinetic occupation"))
    size(out)==(d,2,ne,nk,length(COLLISION_CHANNELS)) ||
        throw(DimensionMismatch("invalid paired kinetic destination"))
    slots = min(workers,Threads.nthreads(:default))
    la = ker.la
    if !isnothing(la)
        stride==la.stride && all(iszero,ker.acoustic) && ker.weights_k==la.weights_k &&
            ker.coordinate_frame==la.frame ||
            throw(ArgumentError("incompatible LA grid, frame or duplicate elastic channel"))
        # Смещения LA действуют на исходные L и U. В _scatter_elastic!
        # канал 2 пропускается, а канал 4 остаётся рабочей памятью LO.
        acoustic!(view(out,:,:,:,:,2),occ,la;workers=slots)
    end
    phonon = view(out,:,:,:,:,1)
    impurity = view(out,:,:,:,:,3)
    _apply_spatial_columns!(reshape(phonon,d,2ne,nk),reshape(impurity,d,2ne,nk),
        reshape(occ,d,2ne,nk),ker.weights_k,vertices,2ne,reshape(view(out,:,:,:,:,4),d,2ne,nk),slots)
    _shift_kinetic_ladders!(phonon,ker.bose,stride,slots)
    count = 2ne
    N._production_worker_ranges!(count,min(count,slots);nested=true) do _,lo,hi
        ws = _collision_workspace(ker;spatial=false)
        for i in lo:hi
            _scatter_elastic!(out,occ,ker,ws,mod1(i,2),cld(i,2);spatial=false)
        end
    end
    return out
end

"""Recompute all five local scattering mechanisms in bounded energy tiles.

Destination ordering is rank²×LG×E×k×channel.
Each active worker holds one spatial block (z,z′,k) regardless of energy
count. The caller's tile and Julia thread pool both cap active workers.
Callbacks observe completed tiles in ascending order on the calling task.
"""
function scatter_packed!(dest,green,ker::LocalCollisionKernels;tile=8,workers=1,
        observe=_->nothing,lo_occupation_transfer=nothing)
    r = size(ker.coordinate_frame,2)
    r2,parts,ne,nk = size(green)
    r2==r^2 && parts==2 && nk==length(ker.weights_k) && size(ker.lo_plus,1)==ne ||
        throw(DimensionMismatch("packed occupation shape differs from geometry or measures"))
    size(dest) == (r2,2,ne,nk,length(COLLISION_CHANNELS)) || throw(DimensionMismatch("wrong output array"))
    tile>0 && workers>0 && ne>0 || throw(ArgumentError("nonpositive tile, worker count or energy count"))
    slots = min(tile,workers,ne,Threads.nthreads(:default))
    if isnothing(lo_occupation_transfer)
        transfers = (copy(transpose(ker.lo_plus)),copy(transpose(ker.lo_minus)))
        bose = ker.bose
    else
        length(lo_occupation_transfer)==2 && all(T -> size(T)==(ne,ne) && all(isfinite,T) && all(>=(0),T),
            lo_occupation_transfer) || throw(ArgumentError("custom LO occupation matrices must be finite and nonnegative"))
        transfers = ntuple(i->copy(transpose(sparse(lo_occupation_transfer[i]))),2)
        bose = 0.
    end
    if !isnothing(ker.la)
        isnothing(lo_occupation_transfer) ||
            throw(ArgumentError("LA test requires exact unmodified LO translations"))
        scatter_la_packed!(view(dest,:,:,:,:,2),green,ker.la;workers=slots)
    end
    spaces = [_collision_workspace(ker) for _ in 1:slots]
    for c in 1:2, start in 1:tile:ne
        stop = min(start+tile-1,ne)
        count = stop-start+1
        N._production_worker_ranges!(count,min(slots,count);nested=true) do slot,lo,hi
            for i in lo:hi
                _scatter_energy!(dest,green,ker,spaces[slot],c,start+i-1,transfers[c],transfers[3-c],bose)
            end
        end
        observe((occupation=c,last_energy=stop))
    end
    return dest
end

export with_inelastic_la

"""
    with_inelastic_la(v,la;lo_thermal_energy=la.kT)

Заменить выключенную LA неупругой на точной сетке LO. При различии
температур ванн передать kBT_LO/E₀. Размерный сборщик заново проверяет
число фононов по Tᴸᴼ. В равновесии по-прежнему нужна общая температура.
"""
function with_inelastic_la(v::LocalCollisionKernels,la::InelasticLA;lo_thermal_energy::Real=la.kT)
    isnothing(v.la) && all(iszero,v.acoustic) ||
        throw(ArgumentError("turn off elastic LA before attaching inelastic LA"))
    v.coordinate_frame==la.frame && v.weights_k==la.weights_k &&
        size(v.lo_plus,1)==length(la.energy) ||
        throw(ArgumentError("LA frame or measure differs from linked kernels"))
    t = _thermal_transfers(la.energy,la.stride*la.step)
    isfinite(lo_thermal_energy) && lo_thermal_energy>0 ||
        throw(ArgumentError("invalid optical bath temperature"))
    isapprox(v.bose,inv(expm1(la.stride*la.step/lo_thermal_energy));rtol=64eps(Float64)) ||
        all(iszero,v.lo_covariance) ||
        throw(ArgumentError("incorrect LO population for the requested optical bath"))
    return typeof(v)(v.coordinate_frame,v.weights_k,v.acoustic,v.alloy,
        v.interface_probes,v.interface_pair,v.lo_covariance,v.impurity_covariance,
        t.plus,t.minus,v.bose,la,v.interface_products,
        v.impurity_model,v.impurity_debye_nm_inv,v.impurity_radial)
end
