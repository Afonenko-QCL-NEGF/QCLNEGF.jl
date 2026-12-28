function _checked_spatial_faces(faces_nm)
    faces = collect(Float64,faces_nm)
    length(faces) >= 2 && all(isfinite,faces) &&
        all(w->isfinite(w) && w>0,diff(faces)) ||
        throw(ArgumentError("spatial faces must define finite positive cell widths"))
    return faces
end

function _linked_spatial_probe(p,occupation,current,faces_nm)
    faces = _checked_spatial_faces(faces_nm)
    length(faces) == p.nz+1 && size(current) == (p.nz+1,2) &&
        size(occupation) == (p.r^2,2,p.ne,p.nk) ||
        throw(DimensionMismatch("linked spatial probe axes differ from the projected state"))
    q = p.v.coordinate_frame
    integrated = zeros(Float64,p.r^2)
    moment = zeros(ComplexF64,p.r,p.r)
    work = zeros(ComplexF64,p.nz,p.r)
    density_cm3 = zeros(p.nz,2)
    widths_cm = diff(faces).*1e-7
    @views for c in 1:2
        fill!(integrated,0)
        for k in 1:p.nk, e in 1:p.ne
            integrated .+= p.weights[e,k].*occupation[:,c,e,k]
        end
        unpack_hermitian!(moment,integrated)
        mul!(work,q,moment)
        for z in 1:p.nz
            density_cm3[z,c] = real(dot(q[z,:],work[z,:]))*p.density_scale/widths_cm[z]
        end
    end
    return (;density_cm3,current_A_cm2=Matrix{Float64}(current))
end

"""
    linked_spatial_probe(p, result, faces_nm)
    linked_spatial_probe(p, seed, faces_nm; projector, order, subdivisions, workers, ...)

Read the two raw projected kinetic densities and currents on the central
physical period. Densities are cell averages in cm⁻³. Currents use the
transport orientation and include the two seam faces in A/cm².
Supply a projected map result or evaluate the incoming source once.
"""
function linked_spatial_probe(p::LinkedProblem,result::NamedTuple,faces_nm)
    _reject_historical_la(p)
    isnothing(result.projected) &&
        throw(ArgumentError("the linked spatial probe requires a projected map result"))
    projected = result.summary["projected_fresh"]
    current = hcat(projected["raw_profile_A_cm2"],projected["raw_greater_profile_A_cm2"])
    return _linked_spatial_probe(p,result.projected.occupation,current,faces_nm)
end

function linked_spatial_probe(p::LinkedProblem,seed::AbstractArray{Float64,5},faces_nm;
        projector=project_linked,order=projector === project_linked_economical ? 18 : 12,
        subdivisions=projector === project_linked_economical ? 2 : 1,
        grading=projector !== project_linked_uniform,
        selected_rows=false,workers=Threads.nthreads(:default),chunk_workers=1,quadrature=nothing,counter=nothing)
    _reject_historical_la(p)
    size(seed) == (p.r^2,2,p.ne,p.nk,length(COLLISION_CHANNELS)) ||
        throw(DimensionMismatch("seed does not match the linked spatial probe axes"))
    projector in (project_linked,project_linked_economical,project_linked_uniform) ||
        throw(ArgumentError("the linked spatial probe requires a built-in projector"))
    isnothing(quadrature) || projector === project_linked ||
        throw(ArgumentError("measured linked quadrature requires the resonance projector"))
    faces = _checked_spatial_faces(faces_nm)
    length(faces) == p.nz+1 ||
        throw(DimensionMismatch("linked spatial faces differ from the active cells"))
    total = dropdims(sum(seed;dims=5);dims=5)
    anchor = dropdims(sum(p.const_by_channel;dims=4);dims=4)
    projected = linked_projected_stage!(similar(total),p,total,anchor;
        projector,order,subdivisions,grading,selected_rows,workers,chunk_workers,quadrature,counter)
    return _linked_spatial_probe(p,projected.occupation,projected.curr,faces)
end

function _spatial_probe_ratios(faces,interface_indices,probe,density_rtol,density_atol,current_rtol,current_atol)
    nc = length(faces)-1
    n,j = probe.density_cm3,probe.current_A_cm2
    size(n) == (nc,2) && size(j) == (nc+1,2) ||
        throw(DimensionMismatch("expected two kinetic components on cells and faces"))
    all(isfinite,n) && all(isfinite,j) ||
        throw(ArgumentError("linked spatial probe contains nonfinite values"))
    density,current = zeros(nc,2),zeros(nc,2)
    density_tested = fill(false,nc)
    widths = diff(faces)
    for cell in 1:nc, c in 1:2
        left,right = j[cell,c],j[cell+1,c]
        current[cell,c] = abs(right-left)/(current_atol+current_rtol*max(abs(left),abs(right)))
    end
    joints = Set(interface_indices)
    for cell in 1:nc-1
        cell+1 in joints && continue
        density_tested[cell] = density_tested[cell+1] = true
        for c in 1:2
            a,b = n[cell,c],n[cell+1,c]
            contrast = abs(b-a)/(density_atol+density_rtol*max(abs(a),abs(b)))
            # Half the cell width times a shared one-sided slope estimated
            # between the centers. On a linear profile the center value is
            # exactly the cell average, including for unequal cell widths.
            for i in cell:cell+1
                ratio = contrast*(widths[i]/(widths[cell]+widths[cell+1]))
                density[i,c] = max(density[i,c],ratio)
            end
        end
    end
    all(isfinite,density) && all(isfinite,current) ||
        throw(ArgumentError("nonfinite linked spatial probe ratio"))
    return density,current,density_tested
end

"""
    select_linked_spatial_target(faces_nm, interfaces_nm, probe, candidate_faces; ...)

Choose a precomputed nested mesh by the unresolved cells it refines at
a fixed period and fixed material interfaces. The two signals are the
estimated density variation from each cell center to its face and the
observed current mismatch across that cell. Ratios are calculated
separately for lesser and greater components with absolute floors.

The density estimate uses adjacent averages in the same material. A layer
with one cell has no density slope observation. The current signal can
reflect solver or basis error. Neither indicator bounds unseen structures
or measures the error introduced by transferring the source to a new basis.
A candidate selects an entire precomputed operator geometry.
"""
function select_linked_spatial_target(faces_nm,interfaces_nm,probe,candidate_faces;
        density_rtol,density_atol,current_rtol,current_atol,max_cells::Integer)
    all(x->isfinite(x) && x>0,(density_rtol,density_atol,current_rtol,current_atol)) ||
        throw(ArgumentError("linked spatial indicator tolerances must be finite and positive"))
    faces = _checked_spatial_faces(faces_nm)
    nc = length(faces)-1
    max_cells >= nc || throw(ArgumentError("linked spatial cell budget is below the active grid"))
    interfaces = Float64.(interfaces_nm)
    all(isfinite,interfaces) && all(>(0),diff(interfaces)) ||
        throw(ArgumentError("material interface coordinates must increase"))
    base_scale = max(maximum(abs,faces),last(faces)-first(faces))
    interface_indices = [_linked_matching_face(faces,face,16eps(Float64)*base_scale) for face in interfaces]
    all(>(0),diff(interface_indices)) ||
        throw(ArgumentError("material interface coordinates must identify distinct faces"))
    density,current,density_tested = _spatial_probe_ratios(
        faces,interface_indices,probe,density_rtol,density_atol,current_rtol,current_atol)
    scores = vec(max.(maximum(density;dims=2),maximum(current;dims=2)))
    flagged = findall(>(1),scores)
    max_score = max(1.0,maximum(scores))
    candidate_index = nothing
    selected_cells = Int[]
    candidate_rejections = Dict{Int,String}()
    best_score = (0,0.0,typemin(Int))
    for (index,input) in enumerate(candidate_faces)
        candidate = _checked_spatial_faces(input)
        tolerance = 16eps(Float64)*max(base_scale,maximum(abs,candidate))
        nested_indices = try
            [_linked_matching_face(candidate,face,tolerance) for face in faces]
        catch error
            error isa ArgumentError || rethrow()
            candidate_rejections[index] = "candidate must retain both seams and every active face"
            continue
        end
        if first(nested_indices)!=1 || last(nested_indices)!=length(candidate) ||
           !all(>(0),diff(nested_indices))
            candidate_rejections[index] = "candidate must retain both seams and every active face"
            continue
        end
        if length(candidate)-1 > max_cells
            candidate_rejections[index] = "candidate exceeds the spatial cell budget"
            continue
        end
        refined = findall(>(1),diff(nested_indices))
        covered = intersect(flagged,refined)
        isempty(covered) && continue
        rank = (length(covered),sum(scores[i]/max_score for i in covered),1-length(candidate))
        if rank > best_score
            best_score = rank
            candidate_index = index
            selected_cells = refined
        end
    end
    uncovered_cells = setdiff(flagged,selected_cells)
    status = isempty(flagged) ? :no_refinement_requested :
        isnothing(candidate_index) ? :no_compatible_candidate :
        isempty(uncovered_cells) ? :candidate_covers_probes : :partial_candidate
    return (;candidate_index,status,flagged_cells=flagged,selected_cells,uncovered_cells,
        probe_ratios=(;density,current),density_tested,candidate_rejections)
end
