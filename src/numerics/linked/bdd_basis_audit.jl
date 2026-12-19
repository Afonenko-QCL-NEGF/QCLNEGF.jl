export linked_bdd_basis_audit

# Прямой контроль открытой цепи. При ненулевой Σ блоки уже не
# трёхдиагональные. Сохраняем обе поправки только на внешних торцах.
function _bdd_audit_system(chain,periods,k,z,U,Σ)
    nz = length(U)
    d = repeat(chain.diagonal[:,k],periods)
    d[1] += chain.left
    d[end] += chain.right
    h = repeat([chain.links;chain.hop],periods)
    pop!(h)
    A = Tridiagonal(complex.(-h),z .- d .- repeat(U,periods),complex.(-h))
    if !isnothing(Σ)
        A = Matrix(A)
        for i in 0:periods-1
            rows = i*nz .+ (1:nz)
            view(A,rows,rows) .-= Σ
        end
    end
    return (;A,H=SymTridiagonal(d,h),centre=(periods÷2)*nz .+ (1:nz))
end

function _bdd_audit_block(system)
    (;A,centre) = system
    source = zeros(ComplexF64,size(A,1),length(centre))
    for (j,i) in enumerate(centre)
        source[i,j] = 1.
    end
    X = A \ source
    return X[centre,:],norm(A*X-source)/norm(source)
end

function _bdd_audit_loss(D,scale)
    # −Im Gᵢᵢ/π в координатах с корнем ширины, на одно кольцо и спин.
    profile = -imag.(diag(D)) ./ π
    return (;relative=norm(D)/scale,profile,signed=sum(profile),L1=sum(abs,profile))
end

"""
    linked_bdd_basis_audit(chain,geo; ring,energy,potential,max_bytes,self_energy=nothing)

Сравнить центральные блоки резольвенты в нулевом поле на одном кольце
`ring` от единицы, при фиксированных `energy` в верхней полуплоскости,
`potential` по ячейкам и необязательной локальной `self_energy` в раме
`chain.frame`. Все три величины заданы в E₀, Σ и U повторяются по периодам.
Входы получают из [`linked_bdd_chain`](@ref) и [`linked_reference_geometry`](@ref).

В `length_effect` сравниваются полные цепь и окно БДД, в `discarded` —
полное окно и модальный ответ, в `projection` — модальный ответ до и после
локальной проекции. Везде вычитается второй ответ из первого. Для каждой
разности `relative` нормирована на норму Фробениуса полного блока цепи.
В `profile` даны вклады в спектральную плотность на одну ячейку, одно
кольцо и спин, в единицах 1/E₀. Это контроль представления при заданной Σ.
При нехватке бюджета на основные массивы возвращается `status=:budget`.
"""
function linked_bdd_basis_audit(chain,geo; ring::Int,energy::Number,potential,
        max_bytes::Int,self_energy=nothing)
    (;periods,frame,diagonal,links,hop,left,right) = chain
    (;modes,hamiltonian,block_width,offsets) = geo
    nz,nk = size(diagonal)
    r,m,window = size(frame,2),size(modes,2),length(offsets)
    z = ComplexF64(energy)
    1 <= ring <= nk && isfinite(z) && imag(z) > 0 && max_bytes >= 0 &&
        periods isa Int && periods > 0 && isodd(periods) && window >= 3 && isodd(window) &&
        offsets == -(window÷2):window÷2 && iszero(geo.voltage) ||
        throw(ArgumentError("неверное кольцо, энергия, бюджет или число периодов БДД"))
    1 <= block_width <= r <= nz && size(frame,1) == nz && length(links) == nz-1 &&
        size(modes,1) == nz*window && m == block_width*window && size(hamiltonian) == (m,m,nk) &&
        potential isa AbstractVector{<:Real} && length(potential) == nz ||
        throw(DimensionMismatch("оси цепи, мод и потенциала БДД не согласованы"))
    isnothing(self_energy) || size(self_energy) == (r,r) ||
        throw(DimensionMismatch("для Σ нужна матрица размера ранга Q"))
    all(isfinite,(hop,left,right)) && all(isfinite,view(diagonal,:,ring)) &&
        all(a->all(isfinite,a),(links,frame,modes,potential)) && isreal(frame) && isreal(modes) ||
        throw(ArgumentError("неверные входы проверки базиса БДД"))

    # Оператор и его факторизация, правые части и решения, сжатие W,
    # малые системы, центральные блоки и временные массивы их сравнения.
    extent = big(nz)*max(periods,window)
    window_cells = big(nz)*window
    dense = !isnothing(self_energy)
    systems = dense ? 4extent^2 : 16extent
    bytes = sizeof(ComplexF64)*(systems + 6extent*nz + 6window_cells*m + 6big(m)^2 + 24big(nz)^2)
    plan = (;ring,energy=z,periods,window,modes_per_period=block_width,rank=r,
        cells=nz,max_bytes,required_bytes=bytes)
    bytes <= max_bytes || return (;status=:budget,plan)

    norm(frame'*frame-I,Inf) <= 1e-12 && norm(modes'*modes-I) <= 1e-10 ||
        throw(ArgumentError("неортонормированные моды или Q"))
    losses = _bdd_mode_losses(modes,frame,window)
    all(k->abs(getproperty(losses,k)-getproperty(chain,k)) <= 1e-12,keys(losses)) ||
        throw(ArgumentError("потери мод не соответствуют раме собранной цепи БДД"))
    Σ = if dense
        σ = ComplexF64.(self_energy)
        _matsubara_reciprocity!(similar(σ),σ)
        frame*σ*frame'
    end
    U = Float64.(potential)
    b = _bdd_audit_system(chain,window,ring,z,U,Σ)
    isapprox(modes'*(b.H*modes),view(hamiltonian,:,:,ring);rtol=64eps(Float64)*nz*window) ||
        throw(ArgumentError("моды и цепь построены для разных гамильтонианов БДД"))
    full_window,rw = _bdd_audit_block(b)
    full_chain,rc = periods == window ? (full_window,rw) :
        _bdd_audit_block(_bdd_audit_system(chain,periods,ring,z,U,Σ))

    # Удержанные моды не меняются при добавлении U или Σ. Проецируем
    # уже вычисленный ответ, чтобы не смешать две причины потери.
    C = view(modes,b.centre,:)
    M = modes'*(b.A*modes)
    X = M \ C'
    rm = norm(M*X-C')/norm(C)
    retained = C*X
    P = frame*frame'
    projected = P*retained*P
    length_delta = full_chain-full_window
    dropped = full_window-retained
    local_delta = retained-projected
    delta = full_chain-projected
    scale = norm(full_chain)
    residual = max(rc,rw,rm)
    closure = norm(delta-length_delta-dropped-local_delta)/scale
    isfinite(closure) && isfinite(residual) && isfinite(scale) && scale > 0 ||
        error("нечисловая резольвента в контроле базиса БДД")
    status = residual <= 1e-10 && closure <= 1e-12 ? :ok : :unresolved
    return (;status,plan,residual,closure,losses...,
        blocks=(;full_chain,full_window,retained,projected),
        length_effect=_bdd_audit_loss(length_delta,scale),discarded=_bdd_audit_loss(dropped,scale),
        projection=_bdd_audit_loss(local_delta,scale),total=_bdd_audit_loss(delta,scale))
end
