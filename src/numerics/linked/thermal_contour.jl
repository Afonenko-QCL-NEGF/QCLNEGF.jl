# Поднятие энергии относится только к интегрированию при общей температуре.
# На каждом из двух контуров заново решается уравнение для Σᴿ.
export linked_contour_grid

"""
    linked_contour_grid(lo_steps, phonon_energy, thermal_energy; contour_span=nothing)

Размер двух контрольных квадратур над вещественной осью. Энергии в E₀.
Целое уточнение оставляет все оптические и акустические сдвиги точными.
Вся сетка, включая двусторонний запас, сдвигается на одну и ту же высоту.
Целое `contour_span` задаёт число фононных интервалов с каждой стороны
отрезка, содержащего μ. Увеличение оставляет узлы старого окна на месте.
Сужение относительно автоматического окна запрещено.
"""
function linked_contour_grid(lo_steps, phonon_energy, thermal_energy; contour_span=nothing)
    lo_steps isa Int && lo_steps>0 || throw(ArgumentError("неверный сдвиг LO"))
    Ω,θ = _matsubara_real_input(phonon_energy),_matsubara_real_input(thermal_energy)
    min(Ω,θ)>0 || throw(ArgumentError("нужны положительные Ω и kT"))
    scale = 4Ω/(lo_steps*θ)
    scale<typemax(Int) || throw(ArgumentError("непредставимый шаг контура"))
    stride = max(1,ceil(Int,scale))
    pad = Base.checked_mul(stride,lo_steps)
    step = Ω/pad
    reach = (40θ+144step)/Ω
    0<step && reach<typemax(Int) || throw(ArgumentError("непредставимая ширина контура"))
    span = max(7,ceil(Int,reach))
    if !isnothing(contour_span)
        contour_span isa Int && contour_span>=span ||
            throw(ArgumentError("contour_span должен быть Int не меньше $span"))
        span = contour_span
    end
    n = Base.checked_mul(Base.checked_add(Base.checked_mul(2,span),1),pad)
    Base.checked_add(n,Base.checked_mul(2,pad))
    return (;step,pad,stride,span,length=n)
end

function _thermal_contour_grid(thermal,p,kT,Ω)
    contour_span = hasproperty(thermal,:contour_span) ? thermal.contour_span : nothing
    return linked_contour_grid(_thermal_stride(p,kT,Ω),Ω,kT;contour_span)
end

function _contour_rule(grid,μ,Ω,i)
    (;pad,step,span) = grid
    j = Base.checked_mul(Base.checked_sub(floor(Int,μ/Ω),span),pad)
    Base.checked_sub(j,pad)
    Base.checked_add(Base.checked_add(j,grid.length),pad)
    phase,y,offset = i==1 ? (.5,5.75,144) : (0.,5.25,136)
    return (;first=j,grid.length,pad,step,phase,y,cut=Base.checked_add(j,offset)*step,tau=4step)
end

# Обе половины частот при одном и том же z. Взятие вещественной части
# только положительной половины корректно исключительно на вещественной оси.
function _contour_regular(G,μ,omega,moment,z)
    r,c,nw,nk = size(G)
    r==c || throw(DimensionMismatch("ожидались квадратные матрицы G"))
    nw==length(omega)==length(moment) || throw(DimensionMismatch("частоты Мацубары"))
    A = [moment[j]/(2*(e-μ-im*omega[j])) for j in 1:nw, e in z]
    real_line = all(isreal,z)
    B = real_line ? nothing : [moment[j]/(2*(e-μ+im*omega[j])) for j in 1:nw, e in z]
    H = Array{ComplexF64}(undef,r,r,length(z),nk)
    negative = real_line ? nothing : Array{ComplexF64}(undef,r,r,nw)
    for k in 1:nk
        X = reshape(view(G,:,:,:,k),r*r,nw)
        Y = reshape(view(H,:,:,:,k),r*r,length(z))
        mul!(Y,X,A)
        # На действительной оси B = conj(A), и вклад второй ветви
        # в точности равен Y†. Складываем пару в таком виде, чтобы
        # антиэрмитово округление не стало источником ширины в хвосте.
        # Мнимые недиагональные элементы для комплексного H сохраняются.
        if real_line
            for e in eachindex(z),j in 1:r
                H[j,j,e,k] = 2real(H[j,j,e,k])
                for i in 1:j-1
                    h = H[i,j,e,k]+conj(H[j,i,e,k])
                    H[i,j,e,k],H[j,i,e,k] = h,conj(h)
                end
            end
            continue
        end
        # G(μ−iω) = G(μ+iω)†. Меняются местами только матричные индексы.
        for j in 1:nw
            copyto!(view(negative,:,:,j),adjoint(view(G,:,:,j,k)))
        end
        mul!(Y,reshape(negative,r*r,nw),B,1.,1.)
    end
    all(isfinite,H) || error("нечисловая термическая разность")
    return H
end

@inline function _contour_fermi(x)
    a = exp(real(x)>0 ? -x : x)
    return (real(x)>0 ? a : one(a))/(1+a)
end

# Пространственные пары храним в одном треугольнике. Перестановка
# индексов не сопрягает запаздывающую матрицу. Группу нулевого сдвига
# сразу складываем с рассеянием на примесях и сплаве.
function _contour_plan(op,rule,z,μ,kT;workrows=length(z))
    (;pad,step) = rule
    n,nk,ng = rule.length,length(op.wk),length(op.shifts)
    nz = size(op.frame,1)
    pairs = [(i,j) for j in 1:nz for i in 1:j]
    C = Array{Float64}(undef,ng*nk,nk,length(pairs))
    B = get(op,:interface_covariance,nothing)
    if !isnothing(B)
        size(B)==(nz,nz) && isempty(op.probes) ||
            throw(ArgumentError("локальная IFR несовместима с амплитудными зондами"))
    end
    for (a,(i,j)) in enumerate(pairs), ko in 1:nk, ki in 1:nk
        pair = _la_pair(ki,ko)
        ix = (ki-1)*ng
        for g in 1:ng
            C[ix+g,ko,a] = op.wk[ki]*op.covariance[i,j,g,pair]
        end
        C[ix+1,ko,a] += op.wk[ki]*(op.covariance[i,j,ng+1,pair]+(i==j ? op.alloy[i] : 0.))
        if !isnothing(B)
            C[ix+1,ko,a] += op.wk[ki]*op.interfaces[ki,ko]*B[i,j]
        end
    end
    shifts = round.(Int,op.shifts./step)
    maximum(shifts)==pad && first(shifts)==0 &&
        isapprox(shifts.*step,op.shifts;rtol=1e-12) ||
        throw(ArgumentError("сдвиги фононов не кратны шагу контура"))
    plus = Matrix{ComplexF64}(undef,n,ng)
    minus = similar(plus)
    t = tanh.(op.shifts./(2kT))
    f = _contour_fermi.((z.-μ)./kT)
    for g in 1:ng, j in 1:n
        plus[j,g] = .5+t[g]*(f[pad+j+shifts[g]]-.5)
        minus[j,g] = .5-t[g]*(f[pad+j-shifts[g]]-.5)
    end
    plan = (;C,pairs,shifts,plus,minus,t,Q=complex.(op.frame),P=complex.(op.probes),
        work=Array{ComplexF64}(undef,workrows,nk,length(pairs)))
    hasproperty(op,:observe_scatter) && op.observe_scatter(plan)
    return plan
end

@views function _contour_lift!(plan,G,workers)
    (;Q,pairs,work) = plan
    nz,r = size(Q)
    ne,nk = size(work,1),size(work,2)
    # Каждая пара (кольцо, энергия) записывает только свою строку.
    # Внутри диапазона энергии смежны, рабочие матрицы общие для диапазона.
    slots = _matsubara_resolvent_workers(workers,nk*ne)
    N._production_worker_ranges!(nk*ne,slots;nested=true) do _,lo,hi
        tmp = Matrix{ComplexF64}(undef,nz,r)
        block = Matrix{ComplexF64}(undef,nz,nz)
        for row in lo:hi
            k,e = cld(row,ne),mod1(row,ne)
            mul!(tmp,Q,G[:,:,e,k])
            mul!(block,tmp,transpose(Q))
            @inbounds for a in eachindex(pairs)
                i,j = pairs[a]
                work[e,k,a] = (block[i,j]+block[j,i])/2
            end
        end
    end
end

# Сначала считываем все сдвинутые пары для данного (i,j). Только затем
# переиспользуем первые n строк под результат свёртки. Параметр regular
# выбирает слагаемые ±t R, постоянные на протяжении всех итераций.
@views function _contour_shift!(plan,regular,workers)
    (;work,shifts,plus,minus,t,C) = plan
    n,ng = size(plus)
    _,nk,nt = size(work)
    pad = maximum(shifts)
    N._production_worker_ranges!(nt,min(nt,workers);nested=true) do _,lo,hi
        B = Matrix{Float64}(undef,2n,ng*nk)
        Y = Matrix{Float64}(undef,2n,nk)
        X = reshape(reinterpret(ComplexF64,vec(B)),n,ng*nk)
        for a in lo:hi
            @inbounds for k in 1:nk, g in 1:ng
                h = shifts[g]
                b = (k-1)*ng+g
                if g==1
                    for j in 1:n
                        X[j,b] = regular ? 0. : work[pad+j,k,a]
                    end
                elseif regular
                    @simd for j in 1:n
                        X[j,b] = t[g]*(work[pad+j+h,k,a]-work[pad+j-h,k,a])
                    end
                else
                    @simd for j in 1:n
                        X[j,b] = plus[j,g]*work[pad+j+h,k,a]+minus[j,g]*work[pad+j-h,k,a]
                    end
                end
            end
            mul!(Y,B,C[:,:,a])
            @inbounds for k in 1:nk, j in 1:n
                work[j,k,a] = complex(Y[2j-1,k],Y[2j,k])
            end
        end
    end
end

# Ниже снимается только один треугольник. В нуле проверяем ту же
# взаимность, что в _matsubara_reciprocity!, до усреднения по кольцам.
# Сам регулярный член на комплексной линии не обязан быть диссипативным.
function _contour_triangle_check(G)
    r,c,ne,nk = size(G)
    r==c || throw(DimensionMismatch("матрицы на тепловой линии не квадратные"))
    Base.require_one_based_indexing(G)
    for k in 1:nk,e in 1:ne
        scale,delta = 1.,0.
        for j in 1:r,i in 1:j
            x,y = G[i,j,e,k],G[j,i,e,k]
            scale = max(scale,abs(x),abs(y))
            delta = max(delta,abs(x-y))
        end
        isfinite(scale) && delta<=1.e-10*scale ||
            throw(ArgumentError("упаковка треугольника требует симметрии на тепловой линии"))
    end
    return nothing
end

@views function _contour_scatter!(S,plan,op,G,regular,workers)
    _contour_triangle_check(G)
    if get(op,:reduced,false)
        _contour_scatter!(view(S,:,:,:,1:1),_single_plan(plan,op),_single_op(op),
            _radial_sum(G,op.wk),regular,workers)
        return _replicate_radial!(S)
    end
    _contour_lift!(plan,G,workers)
    _contour_shift!(plan,regular,workers)
    (;Q,P,pairs,work) = plan
    nz,r = size(Q)
    n,nk = size(S,3),size(S,4)
    pad = maximum(plan.shifts)
    N._production_worker_ranges!(n,min(n,workers);nested=true) do _,lo,hi
        tmp = zeros(ComplexF64,nz,r)
        block = zeros(ComplexF64,nz,nz)
        probe = similar(P)
        faces = zeros(ComplexF64,size(P,1),nk)
        for e in lo:hi
            if !regular
                for k in 1:nk
                    mul!(probe,P,G[:,:,e+pad,k])
                    for j in axes(P,1)
                        faces[j,k] = op.wk[k]*dot(P[j,:],probe[j,:])
                    end
                end
            end
            for k in 1:nk
                @inbounds for a in eachindex(pairs)
                    i,j = pairs[a]
                    block[i,j] = block[j,i] = work[e,k,a]
                end
                V = S[:,:,e,k]
                mul!(tmp,block,Q)
                mul!(V,transpose(Q),tmp)
                if !regular && !isempty(P)
                    for j in axes(P,1)
                        v = dot(op.interfaces[:,k],faces[j,:])
                        probe[j,:] .= v.*P[j,:]
                    end
                    mul!(V,transpose(P),probe,1.,1.)
                end
                for j in 1:r, i in 1:j-1
                    V[i,j] = V[j,i] = (V[i,j]+V[j,i])/2
                end
            end
        end
    end
    return S
end
