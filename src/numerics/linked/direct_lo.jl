# Direct reference for the action on the stored model of the incoming source.
# Keeping the explicit energy arguments here avoids sharing either of the
# work-path transformations (hat projection and finite-volume transfer).
function direct_linked_lo!(destination, p, seed_total, anchor, source_energy, source_support,
        displacement, a, c; selected_rows=false, tile=8, counter=nothing)
    isfinite(displacement) && displacement >= 0 ||
        throw(ArgumentError("direct LO displacement must be finite and nonnegative"))
    q = p.v.coordinate_frame
    radial = p.v.weights_k
    bose = p.v.bose
    rings = map(1:p.nk) do k
        layout = CausalGeometry(source_energy,source_support,anchor[:,:,k],
            p.geo.voltage,maximum(abs,p.geo.offsets))
        CausalRing(layout,unpack_ring(view(seed_total,:,:,:,k),p.r))
    end
    sampler = selected_rows ? observed_sampler(p.geo) : sample_operator!
    workspace = TailWorkspace(p.geo,counter)
    site_fields = zeros(ComplexF64,p.nz,p.nz,p.nk,tile)
    site_sum = zeros(ComplexF64,p.nz,p.nz)
    for (component, transfers) in (
        (1, ((displacement, 1+bose), (-displacement, bose))),
        (2, ((-displacement, 1+bose), (displacement, bose))),
    )
        for energy_indices in Iterators.partition(eachindex(p.en),tile)
            fill!(site_fields,0)
            for (shift, coefficient) in transfers
                iszero(coefficient) && continue
                arguments = p.en[energy_indices] .+ shift
                valid = findall(x -> first(p.en) <= x <= last(p.en), arguments)
                isempty(valid) && continue
                for k in 1:p.nk
                    fields = sample_linked_chunk(sampler,workspace,rings[k],p.geo,
                        view(p.h,:,:,k),view(p.hops,:,k),arguments[valid])
                    for (sample, slot) in enumerate(valid)
                        lesser = -im .* view(fields.gl,sample,:,:)
                        greater = im .* view(fields.gg,sample,:,:)
                        occupation = component == 1 ? a.*lesser .+ c.*greater :
                            (1-a).*lesser .+ (1-c).*greater
                        @views site_fields[:,:,k,slot] .+= coefficient .* (q * occupation * q')
                    end
                end
            end
            for (slot,e) in enumerate(energy_indices), kout in 1:p.nk
                fill!(site_sum,0)
                @views for kin in 1:p.nk
                    site_sum .+= radial[kin] .* p.v.lo_covariance[:,:,kin,kout] .* site_fields[:,:,kin,slot]
                end
                pack_hermitian!(view(destination,:,component,e,kout),q' * site_sum * q)
            end
        end
    end
    return destination
end
