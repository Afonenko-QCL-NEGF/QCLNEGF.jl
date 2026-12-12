# Energy measures used by the packed linked solver.
function energy_hat_weights(energy)
    length(energy) >= 2 && all(isfinite, energy) ||
        throw(ArgumentError("energy requires at least two finite nodes"))
    widths = diff(energy)
    all(w -> isfinite(w) && w > 0, widths) ||
        throw(ArgumentError("energy cells must have finite positive widths"))
    return [first(widths); widths[1:end-1] .+ widths[2:end]; last(widths)] ./ 2
end

# Диагональное умножение сохраняет разреженность. Широковещательное
# w .* T для вектора и SparseMatrixCSC может выделять O(n²) памяти.
function _checked_lo_adjoint(weights,plus,minus)
    W = Diagonal(weights)
    forward = W*plus
    error = norm(forward-(W*minus)')/max(norm(forward),floatmin(Float64))
    error < 1e-12 || throw(ArgumentError("LO shifts lose weighted adjointness: $error"))
    return error
end

"""
    linked_energy_transfers(energy, displacement)

Build the standard finite-volume LO translation on the actual energy nodes.
The reverse translation is its weighted adjoint. Row losses from the
zero-extended band are separate from the causal source edge taper.
"""
function linked_energy_transfers(energy, displacement)
    isfinite(displacement) && displacement >= 0 ||
        throw(ArgumentError("LO displacement must be finite and nonnegative"))
    weights = energy_hat_weights(energy)
    return (;weights,N.build_conservative_shift_pair(energy,weights,displacement)...)
end
