module NextReference
include("../support/common.jl")
const LT = QCLNEGF.LinkedTransport
const components = (:retarded, :lesser, :greater)
# Small Float64 solves. The tolerances include the condition number of
# the damped pencil and accumulation over the Bloch phases (no nonlinear fit).
const block_tolerance = 5e-11
const flux_tolerance = 1e-10
relative(x, y) = norm(x - y) / norm(y)
errors(a, b) = [relative(getproperty(a, k), getproperty(b, k)) for k in components]
block(g, rows) = NamedTuple{components}(Tuple(getproperty(g, k)[rows, rows] for k in components))

# Independent geometry gate. Both sides of every face are checked before
# profiles are sampled. Here every layer boundary is a heterointerface,
# including one (and only one) representation of the periodic seam.
function check_cell(p, s, x, widths, cells)
    edges = [0.; cumsum(ustrip.(u"m", getproperty.(p.layers, :d)) ./ s.L₀_m)]
    interfaces = ustrip.(u"m", p.interfaces) ./ s.L₀_m
    tol = 16eps(Float64) * last(edges)
    length(interfaces) == length(cells) == length(p.layers) &&
        maximum(abs, interfaces .- edges[1:end-1]) <= tol ||
        throw(ArgumentError("mismatched interface passport"))
    target = reduce(vcat, (collect(range(edges[j], edges[j+1]; length=cells[j]+1))[1:end-1]
                           for j in eachindex(cells)))
    push!(target, last(edges))
    all(>(0), widths) && length(x) == length(widths) == sum(cells) &&
        maximum(abs, x .- widths ./ 2 .- target[1:end-1]) <= tol &&
        maximum(abs, x .+ widths ./ 2 .- target[2:end]) <= tol ||
        throw(ArgumentError("misaligned cell faces"))
    return nothing
end

function cell(; rotate=false, copies=1, drop=0.)
    # Synthetic material contrast, not a model of a particular laser.
    barrier = Layer(; d=3.2u"nm", material=:AlGaAs, x_Al=0.1, Eᶜ=85u"meV",
                    mᶻᵣ=0.08, m_parallelᵣ=0.08, εᵣ=12.9)
    well = Layer(; d=7.5u"nm", material=:GaAs, x_Al=0., Eᶜ=0u"meV", doped=true,
                 mᶻᵣ=0.067, m_parallelᵣ=0.067, εᵣ=12.9)
    layers = repeat(rotate ? [well, barrier] : [barrier, well], copies)
    quotas = repeat(rotate ? [3, 2] : [2, 3], copies)
    n = sum(quotas)
    s = ScaleSystem()
    interfaces = [0.0u"m"; cumsum(getproperty.(layers, :d))[1:end-1]]
    field = drop * s.E₀_eV * u"V" / sum(layer.d for layer in layers)
    defaults = reference_parameters(; F_bias=field, Tᴸ=140u"K")
    overrides = (; layers, interfaces)
    p = PhysicalParameters((get(overrides, k, getproperty(defaults, k))
                            for k in fieldnames(PhysicalParameters))...)
    num = NumericalParameters(; N_z=n, N_b=n, P_basis=1, E_min=-0.1u"eV", E_max=0.2u"eV",
        N_E=31, M_E=0.05u"eV", k_max=0.1u"nm^-1", N_k=2, N_φ=4, qz_max=1u"nm^-1",
        N_qz=3, η_seed=0.5u"meV", spatial_layer_cells=quotas)
    g = build_grids(p, num, s)
    check_cell(p, s, g.x, g.wˣ, quotas)
    profiles = build_profiles(p, num, s, g)
    U = -drop .* g.x ./ sum(g.wˣ)
    B = QCLNEGF.build_bdd_hamiltonian(profiles, g, s; U, boundary=:periodic)
    # Open only the off-diagonal link. The diagonal must retain the two
    # half-cell conductances, not the hard-wall ghost-cell values.
    T = zeros(n, n)
    T[end, 1] = B[end, 1]
    H = B - T - T'
    @test profiles.layer_index == reduce(vcat, (fill(j, quotas[j]) for j in eachindex(quotas)))
    # Check the whole quadratic form in the cell metric, not just the seam.
    w, m = g.wˣ, profiles.mᶻᵣ
    D = (circshift(Matrix{Float64}(I, n, n), (-1, 0)) - I) * Diagonal(1 ./ sqrt.(w))
    resistance = (m .* w .+ circshift(m .* w, -1)) ./ 2
    @test B ≈ Diagonal(profiles.Eᶜ + U) + QCLNEGF._C̄(s) * D' * Diagonal(1 ./ resistance) * D rtol=2e-14
    return (; H, T, n, p, s, g, quotas, drop)
end

# Infinite periodic problem at F=0. The independent phase integral uses
# the spectral decomposition and FDT, not cavity iterations or Keldysh solves.
# Shifting the cut by c cells requires a phase for each wrapped row.
function bloch(d, E, η, f; cut=0, phases=256)
    n, H, T = d.n, d.H, d.T
    @assert d.drop == 0
    indices = mod1.(1+cut:n+cut, n)
    wraps = div.(cut:cut+n-1, n)
    blocks = [zeros(ComplexF64, n, n) for _ in components]
    moments = [zero(H) for _ in 0:4]
    currents = zeros(n+1, 2)
    for k in 0:phases-1
        z = cispi(2k / phases)
        h = H + T * z + T' * conj(z)
        λ, V = eigen(Hermitian(h))
        r = 1 ./ (E .- λ .+ im*η)
        a = -2imag.(r)
        U = V[indices, :] .* (z .^ wraps)
        for (c, vals) in enumerate((r, (im*f) .* a, (-im*(1-f)) .* a))
            blocks[c] .+= (U * Diagonal(vals) * U') ./ phases
            c == 1 && continue
            G = V * Diagonal(vals) * V'
            for i in 1:n-1
                currents[i+1, c-1] += 2real(H[i,i+1]*G[i+1,i]) / phases
            end
            currents[1, c-1] += 2real(T[end,1]*z*G[1,end]) / phases
            currents[end, c-1] += 2real(T[end,1]*conj(z)*(-G[end,1])) / phases
        end
        # Moments of the underlying clean measure. Integrating a Lorentzian
        # against E^4 would instead give a divergent integral.
        for j in 0:4
            moments[j+1] .+= real.(U * Diagonal(λ .^ j) * U') ./ phases
        end
    end
    return (; NamedTuple{components}(Tuple(blocks))..., moments, currents)
end

function local_sources(n, η, f)
    Γ = Matrix{ComplexF64}(2η*I, n, n)
    return (; sigma_retarded=-0.5im*Γ, sigma_lesser=im*f*Γ, sigma_greater=-im*(1-f)*Γ)
end

function surface_green(d, E, η, f)
    src = local_sources(d.n, η, f)
    emb = QCLNEGF.periodic_surface_embedding(E, d.H, d.T; src...)
    R = inv(E*I - d.H - src.sigma_retarded - emb.minus.retarded - emb.plus.retarded)
    L = R * (src.sigma_lesser + emb.minus.lesser + emb.plus.lesser) * R'
    G = R * (src.sigma_greater + emb.minus.greater + emb.plus.greater) * R'
    return (; retarded=R, lesser=L, greater=G)
end

function finite(d, E, η, f, P)
    onsite = [d.H - j*d.drop*I for j in -P:P]
    contacts = [local_sources(d.n, η, f(j)) for j in -P:P]
    return QCLNEGF.finite_chain_green(E, onsite, fill(d.T, 2P);
        sigma_retarded=getproperty.(contacts,:sigma_retarded),
        sigma_lesser=getproperty.(contacts,:sigma_lesser),
        sigma_greater=getproperty.(contacts,:sigma_greater))
end

function window(d, P)
    offsets = collect(-P:P)
    forward = diagm(1 => ones(2P))
    base = kron(I(2P+1), d.H) - kron(Diagonal(d.drop .* offsets), I(d.n))
    links = kron(forward, d.T)
    rows = (P*d.n+1):((P+1)*d.n)
    return base + links + links', rows
end

@testset "Analytic chain and a deliberately wrong bulk closure" begin
    t = 0.7
    differences = Float64[]
    for η in (0.25, 0.125, 0.0625), E in (-2.0, -2t, 0., 0.5, 2t, 2.)
        z = E + im*η
        exact = 1 / (sqrt(z-2t) * sqrt(z+2t))
        g = QCLNEGF.chain_surface_green(z, t)
        @test inv(z - 2t^2*g) ≈ exact rtol=3e-14
        phased = sum(inv(z - 2t*cospi(2k/1024)) for k in 0:1023) / 1024
        @test phased ≈ exact rtol=1e-13
        # full_cell_resolvent at its fixed point, G=1/(z-2t²G).
        wrong = QCLNEGF.chain_surface_green(z, sqrt(2)*t)
        @test wrong ≈ inv(z - 2t^2*wrong) rtol=3e-14
        iszero(E) && push!(differences, abs(wrong/exact-1))
    end
    @test minimum(differences) > 0.2
    @test sum((2cospi(2k/32))^4 for k in 0:31)/32 ≈ 6.
    @info "Chain |G_bulk/G_exact−1| at band centre" differences
end

@testset "BDD Bloch, cut, doubling and surface Schur complement" begin
    d, rotated, double = cell(), cell(; rotate=true), cell(; copies=2)
    altered = copy(d.g.x)
    altered[2] += 1e-6
    @test_throws ArgumentError check_cell(d.p, d.s, altered, d.g.wˣ, d.quotas)
    lo, hi = (eigmin(Symmetric(d.H + s*(d.T+d.T'))) for s in (1, -1))
    E, f = (lo+hi)/2, 0.37
    h, rows = window(d, 2)
    for η in ((hi-lo)/4, (hi-lo)/8)
        @test η > 0
        base = bloch(d, E, η, f)
        @test maximum(abs, base.currents) < flux_tolerance
        @test base.greater - base.lesser ≈ base.retarded - base.retarded' rtol=block_tolerance
        A = Hermitian(im*(base.retarded - base.retarded'))
        @test eigmin(A) >= -block_tolerance
        @test base.lesser ≈ im*f*A rtol=block_tolerance
        for j in 0:4
            @test base.moments[j+1] ≈ (h^j)[rows,rows] rtol=block_tolerance
        end
        cut = bloch(rotated, E, η, f)
        moved = bloch(d, E, η, f; cut=2)
        doubled = bloch(double, E, η, f)
        cut_error = errors(cut, moved)
        doubled_error = errors(block(doubled, 1:d.n), base)
        @test maximum(cut_error) < block_tolerance
        @test maximum(doubled_error) < block_tolerance
        @test maximum(errors(block(doubled, d.n+1:2d.n), base)) < block_tolerance
        @test maximum(abs, cut.currents) < flux_tolerance
        @test maximum(abs, doubled.currents) < flux_tolerance
        length_errors = [maximum(errors(finite(d, E, η, _->f, P), base)) for P in (2, 16, 96)]
        @test last(length_errors) < block_tolerance
        @test last(length_errors) < first(length_errors)
        surface_errors = errors(surface_green(d, E, η, f), base)
        @test maximum(surface_errors) < block_tolerance
        @info "BDD, E₀=100 meV, order R/< />" E η lengths=Tuple(length_errors) cut=Tuple(cut_error) doubled=Tuple(doubled_error) surface=Tuple(surface_errors)
    end
end

# Positive direction is toward increasing z. Before summation over k, spin,
# and dE/(2π), the spectral flux 2 Re(H[i,i+1] G<[i+1,i]) is dimensionless.
function faces(h, rows, g)
    return [2real(h[i,i+1]*g[i+1,i]) for i in first(rows)-1:last(rows)]
end

function outflow(Σ, g)
    return real(tr(Σ.greater * g.lesser - Σ.lesser * g.greater))
end

@testset "Finite biased BDD, independent inversion and local continuity" begin
    d = cell(; drop=0.1)
    E, η, P = 0.32, 0.04, 2
    # Finite diagonal baths, same shifted source for the recursion and
    # full inverse. This is not a self-consistent field-driven occupation.
    f(j) = inv(1 + exp((E + j*d.drop - 0.30)/0.12))
    h, rows = window(d, P)
    F = Diagonal(repeat(f.(-P:P); inner=d.n))
    R = inv((E+im*η)*I - h)
    L = 2im*η * R * F * R'
    G = -2im*η * R * (I-F) * R'
    exact = block((; retarded=R, lesser=L, greater=G), rows)
    schur = finite(d, E, η, f, P)
    block_errors = errors(schur, exact)
    @test maximum(block_errors) < block_tolerance
    @test schur.greater - schur.lesser ≈ schur.retarded - schur.retarded' rtol=block_tolerance
    @test eigmin(Hermitian(-im * schur.lesser)) > 0
    @test eigmin(Hermitian(im * schur.greater)) > 0
    J = faces(h, rows, L)
    from_centre = [-outflow(schur.minus, schur);
        2real.(diag(d.H, 1) .* diag(schur.lesser, -1)); outflow(schur.plus, schur)]
    @test maximum(abs, J) > 1e-4
    @test maximum(abs, J - from_centre) < flux_tolerance
    σ = local_sources(d.n, η, f(0))
    source = real.(diag(σ.sigma_lesser * schur.greater - σ.sigma_greater * schur.lesser))
    balance = maximum(abs, diff(J) - source)
    @test balance < flux_tolerance
    @info "Biased finite chain, spectral particle flux" errors=Tuple(block_errors) flux=Tuple(J) balance
end

# Take the same set of physical sites from a longer unshifted window.
# An offset of a layer changes the energy origin by +eFδz. The source must
# keep its original period labels, including on the two sides of the new cut.
function recut_errors(original, new, E, η, shift)
    h, rows = window(original, 3)
    a = first(rows) + shift
    sites = (a-new.n):(a+2new.n-1)
    offsets = fld.(sites .- first(rows), original.n)
    F = Diagonal(1 ./ (1 .+ exp.((E .+ offsets .* original.drop .- 0.30) ./ 0.12)))
    R = inv((E+im*η)*I - h[sites,sites])
    L, G = 2im*η * R * F * R', -2im*η * R * (I-F) * R'
    exact = block((; retarded=R, lesser=L, greater=G), new.n+1:2new.n)
    onsite = [new.H - j*new.drop*I for j in -1:1]
    chunks = [j*new.n+1:(j+1)*new.n for j in 0:2]
    less = [2im*η * Matrix(F[inds,inds]) for inds in chunks]
    greater = [x - 2im*η*I for x in less]
    function run(energy)
        QCLNEGF.finite_chain_green(energy, onsite, fill(new.T,2);
            sigma_retarded=fill(Matrix(-im*η*I,new.n,new.n),3),
            sigma_lesser=less, sigma_greater=greater)
    end
    delta = original.drop * sum(original.g.wˣ[1:shift]) / sum(original.g.wˣ)
    return errors(run(E+delta),exact), errors(run(E-delta),exact)
end

@testset "Finite biased BDD, shifted origin and doubled cell" begin
    base = cell(; drop=0.1)
    shifted = cell(; drop=0.1, rotate=true)
    double = cell(; drop=0.2, copies=2)
    cut, wrong = recut_errors(base, shifted, 0.32, 0.04, 2)
    twice, _ = recut_errors(base, double, 0.32, 0.04, 0)
    @test maximum(cut) < block_tolerance
    @test maximum(twice) < block_tolerance
    @test minimum(wrong) > 0.01
    @info "Biased finite chain, R/< />" shifted=Tuple(cut) double=Tuple(twice) wrong_sign=Tuple(wrong)
end

# Exact integration of R Σ< R† over a finite energy window for a constant
# local bath. For Im(p)≠0 the principal log(E−p) stays on one continuous path.
function exact_lesser(h, F, η, lo, hi)
    λ, V = eigen(Symmetric(h))
    log_difference(p) = log(hi-p) - log(lo-p)
    poles = λ .- im*η
    integral = [(log_difference(p) - log_difference(conj(q))) / (p-conj(q))
                for p in poles, q in poles]
    return V * ((2im*η * (V' * F * V)) .* integral) * V'
end

function gauss_panels(lo, hi, panels)
    i = collect(1:11)
    x, V = eigen(SymTridiagonal(zeros(12), i ./ sqrt.(4i.^2 .- 1)))
    step = (hi-lo) / panels
    nodes = [lo + step*(j+(1+t)/2) for j in 0:panels-1 for t in x]
    return nodes, repeat(step .* V[1,:].^2, panels)
end

# Use the production observer for both projections. Only the local rows
# change, the seam rows are always full and the Dyson solve is identical.
function projected_profile(q, g, hops, weights)
    n, rank = size(q)
    p = (; v=(; coordinate_frame=q), we=weights, current_scale=1., nz=n,
         r=rank, ne=length(weights), hops=reshape(hops, :, 1))
    moments = zeros(ComplexF64, rank, rank, 3, p.ne)
    for (c, a) in enumerate((g.gr, g.gl, g.gg)), e in eachindex(weights)
        moments[:,:,c,e] = q' * a[e,:,:] * q
    end
    seams = g.seams .* reshape(weights, 1, 1, :)
    return LT.projected_bond_profile(p, (; moments, seams), 1, 1.)
end

@testset "Linked observations at fixed G, spatial and energy errors" begin
    d = cell(; drop=0.1)
    h, rows = window(d, 1)
    lo, hi, η = -0.10, 0.70, 0.04
    occupations = [0.8, 0.5, 0.2]
    F = Diagonal(repeat(occupations; inner=d.n))
    exact = faces(h, rows, exact_lesser(h, F, η, lo, hi))
    q = Matrix{ComplexF64}(I, d.n, d.n)
    reduced = eigen(Symmetric(d.H)).vectors[:, 1:d.n-1]
    modes = Matrix{ComplexF64}(I, size(h)...)
    geo = LT.TailGeometry(modes, q, d.n, [-1,0,1], d.drop, 1)
    hops = diag(h, 1)[first(rows)-1:last(rows)]
    fields = ntuple(_ -> zeros(ComplexF64, 3, 1, d.n, d.n), 3)
    for j in 1:3
        σ = local_sources(d.n, η, occupations[j])
        for (c, m) in enumerate(σ)
            fields[c][j,1,:,:] = m
        end
    end
    source = QCLNEGF.SelfEnergyFamily(fields...)
    quadrature_errors, projection_errors = Float64[], Float64[]
    for panels in (1, 4, 16)
        nodes, weights = gauss_panels(lo, hi, panels)
        # Each bath has fixed population. The map is deliberately constant
        # on each period, independently of the integration nodes.
        remap = [fill([j=>1.0], length(nodes)) for j in 1:3]
        args = (geo, nodes, h, hops, source, remap)
        base = LT.sample_operator!(LT.TailWorkspace(geo), args...)
        selected = LT.observed_sampler(geo)(LT.TailWorkspace(geo), args...)
        for k in (:gr, :gl, :gg, :seams)
            @test getproperty(selected,k) ≈ getproperty(base,k) rtol=block_tolerance
        end
        full = projected_profile(q, base, hops, weights)
        approximate = projected_profile(reduced, base, hops, weights)
        @test full[[1,end],:] == approximate[[1,end],:]
        push!(quadrature_errors, maximum(abs, full[:,1] - exact))
        push!(projection_errors, maximum(abs, full - approximate))
    end
    # Errors refer to the unscaled flux integral d(E/E₀), with no spin,
    # radial measure or 1/(2π). The rank defect must remain detectable even
    # when the energy integration is well resolved.
    @test quadrature_errors[end] < flux_tolerance
    @test all(<(0), diff(quadrature_errors))
    @test projection_errors[end] > 1000flux_tolerance
    @test projection_errors[end] > 1000quadrature_errors[end]
    @info "Linked GL12 × (1,4,16), rank 4 vs 5" flux=Tuple(exact) quadrature=Tuple(quadrature_errors) projection=Tuple(projection_errors)
end
end # module
