"""
    LinkedProblem(energy, energy_weights, radial_weights, modes, block_width,
                  offsets, voltage, reach, hamiltonian, hopping, anchor, kernels;
                  spin_degeneracy, current_scale, density_scale, target_dimless, energy_scale_eV=0.1)

Physical inputs for a finite Q-linked chain in the dimensionless units of the
packed solver. The local coordinate frame and translated LO weights live in
`kernels`. Hamiltonians are mode × mode × k; the hopping array has one entry
per physical cut (including both seams) and radial ring. The causal anchor is
rank × rank × k × channel in `COLLISION_CHANNELS` order.
"""
struct LinkedProblem{K<:LocalCollisionKernels}
    en::Vector{Float64}
    we::Vector{Float64}
    support::Vector{Float64}
    wk::Vector{Float64}
    weights::Matrix{Float64}
    geo::TailGeometry
    h::Array{ComplexF64,3}
    hops::Matrix{Float64}
    const_by_channel::Array{ComplexF64,4}
    v::K
    ne::Int
    nk::Int
    r::Int
    nb::Int
    nz::Int
    spin_degeneracy::Float64
    current_scale::Float64
    density_scale::Float64
    target_dimless::Float64
    shift_error::Float64
    energy_scale_eV::Float64
end

function LinkedProblem(energy, energy_weights, radial_weights, modes, block_width,
        offsets, voltage, reach, hamiltonian, hopping, anchor, kernels::LocalCollisionKernels;
        spin_degeneracy, current_scale, density_scale, target_dimless, taper_edges=nothing,
        energy_scale_eV::Real=0.1)
    return _linked_problem(Val(:raw),energy,energy_weights,radial_weights,modes,block_width,
        offsets,voltage,reach,hamiltonian,hopping,anchor,kernels;
        spin_degeneracy,current_scale,density_scale,target_dimless,taper_edges,energy_scale_eV)
end

# Ненулевое поле с LA допускается после проверки паспорта мер в
# _linked_cell_problem. Публичный конструктор LinkedProblem не выбирает маршрут.
function _linked_problem(route,energy,energy_weights,radial_weights,modes,block_width,
        offsets,voltage,reach,hamiltonian,hopping,anchor,kernels::LocalCollisionKernels;
        spin_degeneracy,current_scale,density_scale,target_dimless,taper_edges=nothing,
        energy_scale_eV::Real=0.1)
    support = tapered_support(energy,taper_edges)
    ne,nk = length(energy),length(radial_weights)
    length(energy_weights)==ne && !isempty(radial_weights) &&
        all(w->isfinite(w) && w>0,energy_weights) && all(w->isfinite(w) && w>0,radial_weights) ||
        throw(ArgumentError("physical weights must be positive and match the axes"))
    radial_weights == kernels.weights_k ||
        throw(ArgumentError("collision and transport radial weights differ"))
    all(s->isfinite(s) && s>0,(spin_degeneracy,current_scale,density_scale,target_dimless,energy_scale_eV)) ||
        throw(ArgumentError("invalid physical scales"))
    isfinite(voltage) || throw(ArgumentError("nonfinite period voltage"))
    la = kernels.la
    if !isnothing(la)
        iszero(voltage) || route===Val(:centers) ||
            throw(ArgumentError("assemble biased LA through linked_field_problem"))
        _check_la_cells(kernels,energy,energy_weights,radial_weights,voltage,support,energy_scale_eV)
    end
    q = kernels.coordinate_frame
    nz,r = size(q)
    m = size(modes,2)
    size(hamiltonian)==(m,m,nk) && size(hopping)==(nz+1,nk) &&
        size(anchor)==(r,r,nk,length(COLLISION_CHANNELS)) && size(kernels.lo_plus)==(ne,ne) ||
        throw(DimensionMismatch("linked inputs differ in geometry, channels, or measure"))
    all(isfinite,hopping) || throw(ArgumentError("nonfinite physical hopping"))
    all(isfinite,anchor) || throw(ArgumentError("nonfinite causal anchor"))
    geo = TailGeometry(modes,q,block_width,offsets,voltage,reach)
    @views for k in 1:nk
        block = hamiltonian[:,:,k]
        norm(block-block') <= 1e-12*max(norm(block),1e-300) ||
            throw(ArgumentError("non-Hermitian mode Hamiltonian at ring $k"))
    end
    @views for i in eachindex(geo.block_ranges), j in eachindex(geo.block_ranges)
        abs(i-j)<=geo.reach && continue
        rows,cols=geo.block_ranges[i],geo.block_ranges[j]
        norm(geo.metric[rows,cols])+norm(hamiltonian[rows,cols,:]) <= 1e-12 ||
            throw(ArgumentError("mode geometry exceeds declared half-bandwidth at block ($i,$j)"))
        any(b->norm(b[:,rows])*norm(b[:,cols])>1e-12,geo.bases) &&
            throw(ArgumentError("local sources exceed declared half-bandwidth at block ($i,$j)"))
    end
    shift_error = _checked_lo_adjoint(energy_weights,kernels.lo_plus,kernels.lo_minus)
    weights = (energy_weights*radial_weights').*(spin_degeneracy/(2π))
    return LinkedProblem(collect(Float64,energy),collect(Float64,energy_weights), support,
        collect(Float64,radial_weights),weights,geo,convert(Array{ComplexF64,3},hamiltonian),
        convert(Matrix{Float64},hopping),convert(Array{ComplexF64,4},anchor),kernels,
        ne,nk,r,Int(block_width),nz,Float64(spin_degeneracy),Float64(current_scale),
        Float64(density_scale),Float64(target_dimless),shift_error,Float64(energy_scale_eV))
end

function _reject_historical_la(p)
    isnothing(p.v.la) || throw(ArgumentError(
        "inelastic LA needs linked_field_step or the thermal path, without charge projection or mesh transfer"))
    return nothing
end

function node_contract(ws,geometry)
    r,l,g = ntuple(j -> view(ws.local_green,:,:,j),3)
    radius = max(norm(r),floatmin(Float64))
    jump = norm((g-l)-(r-r'))/radius
    weighted = imag(dot(geometry.center_metric,view(ws.mode_green,:,:,2)))
    trace = imag(tr(l))
    number = abs(weighted-trace)/max(abs(trace),1e-300)
    # Sign of spectral component is assessed in the positive kinetic product;
    # checking the cancellation-prone difference of retarded blocks is separate.
    minimum_psd = zeros(3)
    for (i,p) in enumerate((im*(g-l),-im*l,im*g))
        ev = eigvals(Hermitian(p))
        minimum_psd[i] = min(0,first(ev)/max(maximum(abs,ev),1e-300))
    end
    return jump,number,minimum_psd
end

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

function source_residual(source,new,p,plan;workers=1)
    central = div(length(p.geo.offsets),2)*p.ne .+ (1:p.ne)
    indices = plan.rows[central]
    # Keep a BLAS-compatible view for contiguous central energies.
    h = all(==(1),diff(indices)) ? view(plan.pv,first(indices):last(indices),:) : plan.pv[indices,:]
    residual = packed_source_residual(source,new,p,h;workers)
    return Dict(String(name)=>residual[:,c] for (c,name) in enumerate(COLLISION_CHANNELS))
end

function local_collision_balance(p,normalized,fresh)
    d = pack_fro_weights(p.r)
    output = Dict{String,Float64}()
    for (c,name) in enumerate(COLLISION_CHANNELS)
        diff,base = 0.,0.
        @inbounds for k in 1:p.nk, e in 1:p.ne
            gain,loss = 0.,0.
            for i in eachindex(d)
                gain += d[i]*fresh[i,1,e,k,c]*normalized[i,2,e,k]
                loss += d[i]*fresh[i,2,e,k,c]*normalized[i,1,e,k]
            end
            diff += p.weights[e,k]*(gain-loss)
            base += p.weights[e,k]*(abs(gain)+abs(loss))
        end
        output[String(name)] = abs(diff)/max(base,1e-300)
    end
    return output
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

function _nodal_point!(ws,p,k,e,source,rows,packed,ret,cavities,response,previous,normalized,profiles)
    geo = p.geo
    @views begin
        for period in axes(rows,2)
            ws.triplets[:,:,:,period] .= source[:,:,:,rows[e,period]]
        end
        sample_node!(ws,geo,p.en[e],p.h[:,:,k],p.hops[:,k],ws.triplets)
        R,L,G = ws.local_green[:,:,1],ws.local_green[:,:,2],ws.local_green[:,:,3]
        ret[:,:,e] .= R
        pack_hermitian!(packed[:,1,e,k],-im .* L)
        pack_hermitian!(packed[:,2,e,k], im .* G)
        parts = boundary_parts(ws,geo)
        cavities[:,:,:,:,e,k] .= parts
        center = geo.center_modes
        edge = dropdims(sum(parts;dims=4);dims=4)
        s_r = inv(ws.d[center,center]-edge[:,:,1])
        s_l = s_r*(ws.mode_source[center,center,2]+edge[:,:,2])*s_r'
        s_g = s_r*(ws.mode_source[center,center,3]+edge[:,:,3])*s_r'
        cavity = max(norm(s_r-ws.mode_green[center,center,1])/max(norm(s_r),1e-300),
            norm(s_l-ws.mode_green[center,center,2])/max(norm(s_l),1e-300),
            norm(s_g-ws.mode_green[center,center,3])/max(norm(s_g),1e-300))
        mul!(ws.kinetic_scratch,ws.d,ws.mode_green[:,:,1])
        for i in axes(ws.d,1)
            ws.kinetic_scratch[i,i] -= 1
        end
        dyson = norm(ws.kinetic_scratch)/sqrt(size(ws.d,1))
        n,empty = imag(tr(L)),-imag(tr(G))
        profiles[:,:,e] .= ws.bond_profile
        jump,num,psd = node_contract(ws,geo)
        diff,base = 0.,0.
        if isnothing(previous)
            mul!(response[:,:,e,k],centered_basis(geo),ws.mode_green[:,:,1])
        else
            old_p = previous.response[:,:,e,k]
            # After the nodal contracts R and L may be reused as scratch.
            mul!(ws.observer_scratch,old_p,ws.mode_source[:,:,2])
            mul!(R,ws.observer_scratch,old_p')
            unpack_hermitian!(L,normalized[:,1,e,k])
            R .= (-im).*R .- L
            diff,base = sum(abs2,R),sum(abs2,L)
        end
    end
    return (n,empty,jump,num,dyson,cavity,psd[1],psd[2],psd[3],diff,base)
end

function nodal_image(p,total,plan,anchor;previous=nothing,normalized=nothing,observe=_->nothing,
        counter=nothing,workers=1,retain_retarded=true)
    (;r,ne,nk,nb,nz,geo) = p
    workers>0 || throw(ArgumentError("positive worker count required"))
    slots = min(ne,workers,Threads.nthreads(:default))
    m = size(p.h,1)
    comp = p.density_scale
    j0 = p.current_scale
    stage_is_initial = isnothing(previous)
    packed = Array{Float64}(undef,r^2,2,ne,nk)
    # The input retarded ring is needed for the spectral sum only. The
    # rK response is stored separately in the full mode space.
    ret = Array{ComplexF64}(undef,r,r,ne,retain_retarded ? nk : 1)
    cavities = Array{ComplexF64}(undef,nb,nb,3,3,ne,nk)
    stored_response = stage_is_initial ? Array{ComplexF64}(undef,r,m,ne,nk) : nothing
    curr = zeros(nz+1,2)
    number,holes = 0.,0.
    metric = spectral_completeness(geo)
    gr_defect = zeros(nk)
    max_spectral_identity,max_number,max_dyson,max_cavity = 0.,0.,0.,0.
    min_psd = zeros(3)
    spaces = [TailWorkspace(geo,counter) for _ in 1:slots]
    profiles = zeros(nz+1,2,ne)
    diagnostics = Vector{NTuple{11,Float64}}(undef,ne)
    rk_diff,rk_base = 0.,0.
    @views for k in 1:nk
        spectral = zeros(ComplexF64,r,r)
        # One translated source per ring, even with multiple energy workers.
        source = sample_packed_ring(plan,total[:,:,:,k],anchor[:,:,k];compact=true)
        ring_ret = ret[:,:,:,retain_retarded ? k : 1]
        N._production_worker_ranges!(ne,slots;nested=true) do slot,lo,hi
            for e in lo:hi
                diagnostics[e] = _nodal_point!(spaces[slot],p,k,e,source,plan.rows,packed,ring_ret,
                    cavities,stored_response,previous,normalized,profiles)
            end
        end
        # The physical quadrature is reduced in its original k,E order.
        for e in 1:ne
            n,empty,jump,num,dyson,cavity,pr,pl,pg,diff,base = diagnostics[e]
            weight = p.weights[e,k]
            number += weight*n
            holes += weight*empty
            curr .+= (j0*weight).*profiles[:,:,e]
            R = ring_ret[:,:,e]
            spectral .+= (im*p.we[e]/(2π)).*(R-R')
            max_spectral_identity = max(max_spectral_identity,jump)
            max_number = max(max_number,num)
            max_dyson = max(max_dyson,dyson)
            max_cavity = max(max_cavity,cavity)
            min_psd .= min.(min_psd,(pr,pl,pg))
            rk_diff += weight*diff
            rk_base += weight*base
        end
        gr_defect[k] = norm(spectral-metric)/norm(metric)
        observe((;k,spectral_defect=gr_defect[k]))
    end
    raw = Dict("raw_sheet_cm2"=>comp*number,"raw_holes_cm2"=>comp*holes,
        "raw_lambda"=>number/p.target_dimless,"raw_profile_A_cm2"=>curr[:,1],
        "raw_outward_left_right_A_cm2"=>[-curr[1,1],curr[end,1]],
        "spectral_weight_relative_by_ring"=>gr_defect,"kinetic_PSD_min_relative"=>min_psd,
        "Dyson_max_relative"=>max_dyson,"charge_metric_max_relative"=>max_number,
        "spectral_identity_max_relative"=>max_spectral_identity,"coupled_cavity_max_relative"=>max_cavity)
    if max(max_dyson,max_number,max_spectral_identity,max_cavity)>=1e-8 || minimum(min_psd)<-1e-9
        error("outer linked algebraic contracts failed: $raw")
    end
    return (;occupation=packed,retarded=retain_retarded ? ret : nothing,response=stored_response,cavities,raw,number,holes,curr,
        rK=stage_is_initial ? 0. : sqrt(rk_diff/rk_base))
end

function project_pair!(out, occupation, a, c)
    @views begin
        out[:,1,:,:] .= a.*occupation[:,1,:,:].+c.*occupation[:,2,:,:]
        out[:,2,:,:] .= (1-c).*occupation[:,2,:,:].+(1-a).*occupation[:,1,:,:]
    end
    return out
end

function prepare_occupation!(out,before,p)
    n,g,N = before.number,before.holes,p.target_dimless
    n>0 && g>0 || error("nonpositive raw occupation measure")
    a,c = min(1.,N/n),max(0.,(N-n)/g)
    c<=1 || error("No hole capacity for occupation projection")
    project_pair!(out,before.occupation,a,c)
    @views profile = a.*before.curr[:,1].-c.*before.curr[:,2]
    capture = sum(p.weights.*dropdims(sum(view(out,1:p.r,1,:,:);dims=1);dims=1))
    abs(capture/N-1)<1e-12 || error("normalization missed charge target")
    return Dict("physical_sheet_cm2"=>capture*p.density_scale,"a"=>a,"c"=>c,
        "outward_left_right_A_cm2"=>[-first(profile),last(profile)],"profile_A_cm2"=>profile)
end

function cavity_residuals(input,fresh,p)
    d,b = zeros(3,3),zeros(3,3)
    @views for k in 1:p.nk, e in 1:p.ne, side in 1:3, comp in 1:3
        w = p.weights[e,k]
        a = fresh[:,:,comp,side,e,k]
        old = input[:,:,comp,side,e,k]
        d[comp,side] += w*sum(i->abs2(a[i]-old[i]),eachindex(a,old))
        b[comp,side] += w*sum(abs2,a)
    end
    return Dict(name=>sqrt.(d[:,i]./max.(b[:,i],1e-300)) for (i,name) in
        enumerate(("left","right","mixed")))
end


"""
    linked_fresh_map(problem, seed; projector=project_linked, selected_rows=false, ...)

Run one full unmixed map using rank² × LG × E × k × channel packed real sources.
Return the fresh packed sources, nodal Green functions and cavities, the adaptive
raw Green functions when enabled, and scalar/current-profile diagnostics.
`projector` is the ring projector used for both images. It receives the
`sampler` keyword to support the exact selected-row solve. Pass `nothing` to use
nodal observations alone. Set `projection_for_collision=false` to apply the
adaptive charge coefficients to nodal occupations before recomputing collisions.
The optional `observe` callback receives stage and ring or energy-tile progress.

The resonance projector defaults to order 12 on one subdivision. The
distance-tiered projector defaults to GL9/13/18 on two subdivisions.
"""
linked_fresh_map(p::LinkedProblem,seed::AbstractArray{Float64,5};options...) =
    _linked_fresh_map(p,seed,nothing;options...)

function _linked_fresh_map(p::LinkedProblem,seed::AbstractArray{Float64,5},input_projection;
        tile=8,projector=project_linked,projection_for_collision=true,selected_rows=false,
        order=projector === project_linked_economical ? 18 : 12,
        subdivisions=projector === project_linked_economical ? 2 : 1,
        grading=true,workers=Threads.nthreads(:default),chunk_workers=1,quadrature=nothing,
        lo_occupation_transfer=nothing,direct_lo_displacement=nothing,observe=_->nothing,counter=nothing)
    _reject_historical_la(p)
    size(seed) == (p.r^2,2,p.ne,p.nk,length(COLLISION_CHANNELS)) ||
        throw(DimensionMismatch("seed must be rank² × LG × E × k × channel"))
    tile > 0 && subdivisions > 0 && order >= 2 && workers > 0 && chunk_workers > 0 ||
        throw(ArgumentError("invalid tile, subdivisions, quadrature order, or worker count"))
    projector === project_linked_economical && order != 18 &&
        throw(ArgumentError("distance-tiered linked projection uses order 18 near poles"))
    chunk_workers == 1 || projector in (project_linked,project_linked_economical,project_linked_uniform) ||
        throw(ArgumentError("chunk parallelism requires a built-in linked projector"))
    isnothing(quadrature) || projector === project_linked ||
        throw(ArgumentError("measured linked quadrature requires the resonance projector"))
    # Ring and chunk workers are alternative projection policies; outside
    # projection either budget can serve independent energy/channel tasks.
    phase_workers = max(workers,chunk_workers)
    start = time()
    plan = CausalRows(p.en,shifted_queries(p.geo,p.en);support=p.support)
    anchor = dropdims(sum(p.const_by_channel;dims=4);dims=4)
    seed_total = dropdims(sum(seed;dims=5);dims=5)
    input = nodal_image(p,seed_total,plan,anchor;counter,workers=phase_workers,retain_retarded=false,
        observe=record->observe((;stage=:input_nodal,record...)))
    projected_total, source_energy, source_support = if isnothing(input_projection)
        seed_total,p.en,p.support
    else
        dropdims(sum(input_projection.seed;dims=5);dims=5),input_projection.energy,input_projection.support
    end
    projected_input = projected_image(p,projected_total,anchor,:input_projected;
        projector,selected_rows,order,subdivisions,grading,workers,chunk_workers,quadrature,observe,
        source_energy,source_support,counter,retain_retarded=false)
    input_for_measure = isnothing(projected_input) ? input : projected_input
    normalized = similar(input.occupation)
    normalization = prepare_occupation!(normalized,input_for_measure,p)
    nodal_normalized = if isnothing(projected_input)
        normalized
    else
        project_pair!(similar(normalized),input.occupation,normalization["a"],normalization["c"])
    end
    collision_occupation = projection_for_collision ? normalized : nodal_normalized
    source = Array{Float64}(undef,size(seed))
    scatter_packed!(source,collision_occupation,p.v;tile,workers=phase_workers,lo_occupation_transfer,
        observe=record->observe((;stage=:collision,record...)))
    if !isnothing(direct_lo_displacement)
        isnothing(lo_occupation_transfer) ||
            throw(ArgumentError("direct evaluation cannot be combined with a custom LO transfer"))
        direct_linked_lo!(view(source,:,:,:,:,1),p,projected_total,anchor,source_energy,source_support,
            direct_lo_displacement, normalization["a"],normalization["c"];selected_rows,tile,counter)
    end
    balances = local_collision_balance(p,collision_occupation,source)
    fresh_total = dropdims(sum(source;dims=5);dims=5)
    fresh = nodal_image(p,fresh_total,plan,anchor;previous=input,normalized=nodal_normalized,counter,workers=phase_workers,
        observe=record->observe((;stage=:fresh_nodal,record...)))
    projected_fresh = projected_image(p,fresh_total,anchor,:fresh_projected;
        projector,selected_rows,order,subdivisions,grading,workers,chunk_workers,quadrature,observe,counter)
    residuals = source_residual(seed,source,p,plan;workers=phase_workers)
    boundary = cavity_residuals(input.cavities,fresh.cavities,p)
    summary = Dict{String,Any}(
        "voltage_meV_per_period"=>p.geo.voltage*(1000p.energy_scale_eV),"dimensions"=>[p.ne,p.nk,p.r,p.nb],
        "physical_E_measure_meV"=>(1000p.energy_scale_eV)*sum(p.we),"physical_radial_measure"=>sum(p.wk),
        "LO_weighted_adjoint_relative"=>p.shift_error,
        "LO_occupation_transfer"=>!isnothing(direct_lo_displacement) ? "direct shifted Dyson arguments" :
            (isnothing(lo_occupation_transfer) ?
                "standard Bose-weighted adjoint pair" : "explicit custom LO occupation matrices"),
        "input"=>input.raw,"input_pair_projection"=>normalization,
        "fresh"=>fresh.raw,"weighted_rK"=>fresh.rK,"weighted_rSigma_channels_RLG"=>residuals,
        "weighted_rSigma_boundaries_RLG"=>boundary,"fresh_channel_balance"=>balances,
        "elapsed_seconds_including_setup"=>time()-start)
    if !isnothing(projector)
        summary["projected_input"] = projected_input.raw
        summary["collision_input_quadrature_source_nodes"] = length(source_energy)
        summary["LO_band_loss_raw"] = lo_edge_kinetic(p,projected_input.occupation)
        summary["projected_fresh"] = projected_fresh.raw
        summary["rK_measure_convention"] =
            "nodal fresh candidate on input retarded, with adaptive projection coefficients"
        summary["collision_occupation"] = projection_for_collision ?
            "positive adaptive hat projection" : "nodal occupation with adaptive charge coefficients"
    end
    fresh_state = (;occupation=fresh.occupation,retarded=fresh.retarded,cavities=fresh.cavities)
    adaptive_state = isnothing(projected_fresh) ? nothing :
        (;occupation=projected_fresh.occupation,retarded=projected_fresh.retarded,
            seam_lesser=projected_fresh.seam_lesser)
    return (;source,fresh=fresh_state,projected=adaptive_state,summary)
end

function projected_image(p,total,anchor,stage;projector,selected_rows,order,subdivisions,
        grading,workers,chunk_workers,quadrature,observe,source_energy=p.en,source_support=p.support,
        counter=nothing,retain_retarded=true)
    isnothing(projector) && return nothing
    occupation = similar(total,p.r^2,2,p.ne,p.nk)
    retarded = retain_retarded ? Array{ComplexF64}(undef,p.r,p.r,p.ne,p.nk) : nothing
    return linked_projected_stage!(occupation,p,total,anchor;retarded,projector,selected_rows,
        order,subdivisions,grading,workers,chunk_workers,quadrature,source_energy,source_support,counter,
        observe=record->observe((;stage,record...)))
end
