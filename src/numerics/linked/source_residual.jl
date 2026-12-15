pack_fro_weights(rank) = vcat(ones(rank),fill(2.,rank^2-rank))

function weighted_packed_norm(matrix,weight,fro)
    size(matrix)==(length(fro),length(weight)) ||
        throw(DimensionMismatch("invalid packed matrix or measure"))
    total = 0.
    @inbounds for e in eachindex(weight), i in eachindex(fro)
        total += (fro[i]*weight[e])*abs2(matrix[i,e])
    end
    return total
end

# Only collapse a local channel after checking equal ring data
# and equal constants. The output norm still integrates every radial weight.
function _ring_independent(source,new,p,c)
    @views for k in 2:p.nk
        p.const_by_channel[:,:,k,c]==p.const_by_channel[:,:,1,c] &&
            source[:,:,:,k,c]==source[:,:,:,1,c] &&
            new[:,:,:,k,c]==new[:,:,:,1,c] || return false
    end
    return true
end

function packed_source_residual(source,new,p,pv; workers=1,collapse_local=false)
    channels = length(COLLISION_CHANNELS)
    size(source)==size(new)==(p.r^2,2,p.ne,p.nk,channels) ||
        throw(DimensionMismatch("packed source residual dimensions"))
    workers>0 || throw(ArgumentError("positive worker count required"))
    d = pack_fro_weights(p.r)
    sums = zeros(3,2,p.nk,channels)
    shared = ntuple(c->collapse_local && c in (2,5) && _ring_independent(source,new,p,c),channels)
    jobs = [(k,c) for c in 1:channels for k in 1:(shared[c] ? 1 : p.nk)]
    weights = vec(sum(p.weights;dims=2))
    count = length(jobs)
    # Fixed (k,channel) slots make the reduction independent of completion order.
    N._production_worker_ranges!(count,min(count,workers,Threads.nthreads(:default));nested=true) do _,lo,hi
        constant = zeros(p.r^2)
        gamma = Matrix{Float64}(undef,p.r^2,p.ne)
        re = similar(gamma)
        # План БПФ общий, буфер принадлежит одному исполнителю на весь его диапазон.
        buffer = _pv_workspace(pv)
        @views for j in lo:hi
            k,c = jobs[j]
            measure = shared[c] ? weights : p.weights[:,k]
            old_lg = source[:,:,:,k,c]
            new_lg = new[:,:,:,k,c]
            for component in 1:2
                gamma .= new_lg[:,component,:] .- old_lg[:,component,:]
                sums[component+1,1,k,c] = weighted_packed_norm(gamma,measure,d)
                sums[component+1,2,k,c] = weighted_packed_norm(new_lg[:,component,:],measure,d)
            end
            gamma .= new_lg[:,1,:] .+ new_lg[:,2,:]
            pack_hermitian!(constant,p.const_by_channel[:,:,k,c])
            mul_packed_pv!(re,gamma,pv,buffer)
            re .+= constant
            sums[1,2,k,c] = weighted_packed_norm(re,measure,d)+weighted_packed_norm(gamma,measure,d)/4
            gamma .-= old_lg[:,1,:] .+ old_lg[:,2,:]
            mul_packed_pv!(re,gamma,pv,buffer)
            sums[1,1,k,c] = weighted_packed_norm(re,measure,d)+weighted_packed_norm(gamma,measure,d)/4
        end
    end
    totals = dropdims(sum(sums;dims=3);dims=3)
    return sqrt.(totals[:,1,:]./max.(totals[:,2,:],1e-300))
end

# Weighted input trace excluded by each zero-extended LO translation. The
# row deficit of the reverse operator is the input deficit of the forward one.
function lo_edge_kinetic(p, packed)
    losses = map((p.v.lo_minus,p.v.lo_plus)) do reverse
        deficit = max.(0.,1 .- vec(sum(reverse;dims=2)))
        [p.density_scale*sum(p.weights[e,k]*deficit[e]*sum(view(packed,1:p.r,c,e,k))
            for k in 1:p.nk, e in 1:p.ne) for c in 1:2]
    end
    return (; plus_lesser_greater_cm2=losses[1], minus_lesser_greater_cm2=losses[2])
end
