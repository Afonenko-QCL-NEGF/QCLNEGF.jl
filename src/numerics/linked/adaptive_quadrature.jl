"""
    LinkedEnergyQuadrature(; relative_tolerance, kinetic_atol, seam_atol, max_depth)

Optional positive panel refinement on the frozen energy band. Absolute
tolerances apply to energy-integrated Green matrices and seam coherences
in linked dimensionless units before radial weighting or normalization.
The error indicator compares two Gauss orders on each accepted panel.
"""
struct LinkedEnergyQuadrature
    relative_tolerance::Float64
    kinetic_atol::Float64
    seam_atol::Float64
    max_depth::Int

    function LinkedEnergyQuadrature(;relative_tolerance,kinetic_atol,seam_atol,max_depth)
        all(x->isfinite(x) && x > 0,(relative_tolerance,kinetic_atol,seam_atol)) &&
            0 < relative_tolerance < 1 && max_depth >= 0 ||
            throw(ArgumentError("invalid linked energy quadrature tolerances or depth"))
        return new(relative_tolerance,kinetic_atol,seam_atol,max_depth)
    end
end

function linked_panel_integrals(results,weights)
    matrices = map((results.gr,results.gl,results.gg)) do field
        matrix = zeros(ComplexF64,size(field,2),size(field,3))
        @views for i in eachindex(weights)
            matrix .+= weights[i].*field[i,:,:]
        end
        return matrix
    end
    return (matrices...,reshape(results.seams,6,:)*weights,results.seam_lesser*weights)
end

function adaptive_linked_rule(ring,tail,h,hops,scan,order,options::LinkedEnergyQuadrature;
        grading,sampler,counter=nothing,accept=nothing)
    ε = ring.geometry.energy
    band = last(ε)-first(ε)
    low, high = gauss_rule(order), gauss_rule(2order)
    ws = TailWorkspace(tail,counter)
    points, weights, cells = Float64[], Float64[], Int[]
    maxima, absolute_errors = zeros(5), zeros(5)
    split = 0
    function refine(lo,hi,depth)
        pole = nearest_panel_pole(scan.poles,lo,hi)
        xc,wc = integrate_panel(lo,hi,pole,low;grading)
        xf,wf = integrate_panel(lo,hi,pole,high;grading)
        coarse = linked_panel_integrals(sample_linked_chunk(sampler,ws,ring,tail,h,hops,xc),wc)
        sampled = sample_linked_chunk(sampler,ws,ring,tail,h,hops,xf)
        fine = linked_panel_integrals(sampled,wf)
        errors = map((actual,previous)->norm(actual-previous),fine,coarse)
        ratios = ntuple(length(errors)) do i
            floor = i <= 3 ? options.kinetic_atol : options.seam_atol
            errors[i] / (floor*(hi-lo)/band + options.relative_tolerance*norm(fine[i]))
        end
        all(isfinite,ratios) || error("nonfinite linked quadrature estimator")
        if maximum(ratios) > 1
            mid = lo+(hi-lo)/2
            depth < options.max_depth && lo < mid < hi ||
                error("linked energy quadrature unresolved on [$lo,$hi] at depth $depth; tolerance ratios $ratios")
            split += 1
            refine(lo,mid,depth+1)
            refine(mid,hi,depth+1)
        else
            for i in eachindex(ratios)
                maxima[i] = max(maxima[i],ratios[i])
                absolute_errors[i] += errors[i]
            end
            append!(points,xf)
            append!(weights,wf)
            mid = lo+(hi-lo)/2
            cell = fill(clamp(searchsortedlast(ε,mid),1,length(ε)-1),length(xf))
            append!(cells,cell)
            # Stream only accepted high-order evaluations. Failed panels must
            # never contribute to the projection or its physical diagnostics.
            isnothing(accept) || accept(sampled,(;points=xf,weights=wf,cell))
        end
        return nothing
    end
    cuts = resonance_panels(scan)
    for (lo,hi) in zip(cuts[1:end-1],cuts[2:end])
        refine(lo,hi,0)
    end
    minimum(weights)>0 && isapprox(sum(weights),band;rtol=32eps(Float64),atol=0) ||
        error("linked energy quadrature changed the measure")
    return (;points,weights,cell=cells,estimator=(;maxima,absolute_errors,splits=split))
end
