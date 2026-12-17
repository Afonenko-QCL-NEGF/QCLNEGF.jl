# Нулевое поле. Все энергии ниже измеряются в E₀. В локальной Q уже
# учтены корни объёмов ячеек. На швах соседних периодов одна связь hop.
struct _MatsubaraBare
    energy::Vector{Float64}
    weights::Matrix{Float64}
end

struct _MatsubaraCell
    energy::Vector{Float64}
    vectors::Matrix{ComplexF64}
    overlap::Matrix{ComplexF64}
    weights::Matrix{Float64}
end

function _matsubara_resolvent_workers(workers,jobs)
    workers isa Int && workers>0 || throw(ArgumentError("ожидается положительное число исполнителей"))
    return min(workers,jobs,Threads.nthreads(:default))
end

function _matsubara_real_input(x)
    x isa Real && !(x isa Bool) && isfinite(Float64(x)) ||
        throw(ArgumentError("ожидается конечное вещественное число"))
    return Float64(x)
end

# При почти кратных собственных значениях полной цепи используем
# divide-and-conquer. Для кэша достаточно строк центрального периода.
function _matsubara_spectrum(d,h,rows)
    all(isfinite,d) || throw(ArgumentError("нечисловая диагональ БДД"))
    H = Symmetric(Matrix(SymTridiagonal(d,h)))
    E,V = eigen!(H;alg=LinearAlgebra.DivideAndConquer())
    residual = 0.
    for j in eachindex(E), i in eachindex(d)
        x = (d[i]-E[j])*V[i,j]
        i>1 && (x += h[i-1]*V[i-1,j])
        i<length(d) && (x += h[i]*V[i+1,j])
        residual = max(residual,abs(x))
    end
    residual<=1e-10 || error("не пройдена проверка собственных пар БДД")
    centre = V[rows,:]
    closure = maximum(abs,centre*transpose(centre)-I)
    closure<=1e-11 || error("нарушена полнота центральной меры БДД")
    return (;energy=E,centre,residual,closure)
end

"""
    _matsubara_chain(chain,U;workers=1)

Подготовить одну фиксированную U для всех колец. На концах всей цепи
к диагонали H добавляются left и right. Свободный спектр всей цепи
и локальная резольвента одного периода имеют разные граничные условия.
Кэш не использует ссылки на изменяемые массивы входа.
"""
function _matsubara_chain(chain,U;workers=1)
    (;diagonal,links,hop,left,right,frame,periods) = chain
    diagonal isa AbstractMatrix{Float64} && frame isa AbstractMatrix{Float64} &&
        links isa AbstractVector{Float64} && U isa AbstractVector{Float64} ||
        throw(ArgumentError("геометрия БДД и потенциал должны быть вещественными Float64"))
    Base.require_one_based_indexing(diagonal,links,frame,U)
    nz,nk = size(diagonal)
    r = size(frame,2)
    nz>0 && nk>0 && 1<=r<=nz && size(frame,1)==nz && length(U)==nz &&
        length(links)==nz-1 || throw(DimensionMismatch("несогласованная геометрия БДД"))
    periods isa Int && periods>0 && isodd(periods) ||
        throw(ArgumentError("требуется положительное нечётное число периодов"))
    all(x->all(isfinite,x),(diagonal,frame,U,links)) &&
        all(x->x isa Float64 && isfinite(x),(hop,left,right)) && isfinite(hop^2) ||
        throw(ArgumentError("недопустимые параметры БДД"))
    n = Base.checked_mul(nz,periods)
    Base.checked_mul(n,n,sizeof(Float64))
    slots = _matsubara_resolvent_workers(workers,nk)
    Q = copy(frame)
    frame_error = maximum(abs,transpose(Q)*Q-I)
    frame_error<=1e-12 || throw(ArgumentError("требуется ортонормальная Q"))
    V = zeros(nz,r+2)
    V[:,1:r] .= Q
    V[1,r+1] = V[end,r+2] = 1.
    radius = periods÷2
    middle = radius*nz .+ (1:nz)
    h = repeat([links;hop],periods)
    pop!(h)
    bare = Vector{_MatsubaraBare}(undef,nk)
    cells = Vector{_MatsubaraCell}(undef,nk)
    residual,closure = zeros(nk),zeros(nk)
    N._production_worker_ranges!(nk,slots;nested=true) do _,lo,hi
        for k in lo:hi
            block = diagonal[:,k]+U
            local_modes = _matsubara_spectrum(block,links,1:nz)
            W = local_modes.centre
            cells[k] = _MatsubaraCell(local_modes.energy,W,transpose(W)*V,abs2.(W))
            d = repeat(block,periods)
            d[1] += left
            d[end] += right
            full = _matsubara_spectrum(d,h,middle)
            bare[k] = _MatsubaraBare(full.energy,abs2.(full.centre))
            residual[k] = max(local_modes.residual,full.residual)
            closure[k] = max(local_modes.closure,full.closure)
        end
    end
    check = (;frame_error,eigen_residual=maximum(residual),centre_error=maximum(closure))
    return (;frame=Q,bare,cells,radius,hop2=hop^2,left,right,check)
end

# Доля на ячейку и кольцо без множителей спина, радиальной меры и дозы.
function _matsubara_bare(ctx,mu,kT)
    μ = _matsubara_real_input(mu)
    t = _matsubara_real_input(kT)
    t>0 || throw(ArgumentError("требуется положительная температура"))
    occupancy = Matrix{Float64}(undef,size(ctx.frame,1),length(ctx.bare))
    f = similar(first(ctx.bare).energy)
    for (k,b) in enumerate(ctx.bare)
        for i in eachindex(f)
            x = (b.energy[i]-μ)/t
            a = exp(-abs(x))
            f[i] = (x>0 ? a : 1.)/(1+a)
        end
        mul!(view(occupancy,:,k),b.weights,f)
    end
    return occupancy
end

function _matsubara_resolvent_buffers(nz,r)
    m = r+2
    mat(a,b) = Matrix{ComplexF64}(undef,a,b)
    return (;scaled=mat(nz,m),psi=mat(nz,m),local_diagonal=zeros(ComplexF64,nz),
        C=mat(m,m),B=mat(m,m),X=mat(m,m),system=mat(m,m),factors=mat(m,m),
        tmp=mat(m,m),response=mat(m,m),change=mat(nz,m),loss=mat(r,r))
end

# R=(zI−H₁)⁻¹, ψ=RV, C=VᵀRV для V=[Q,e₁,eₙ]. Столбцы V могут
# зависеть линейно. В частности, первый интерфейс может уже входить в Q.
function _matsubara_cell!(w,cell,z)
    fill!(w.local_diagonal,0.)
    for j in eachindex(cell.energy)
        pole = inv(z-cell.energy[j])
        isfinite(pole) || throw(ArgumentError("полюс за пределами численного диапазона"))
        for i in axes(cell.overlap,2)
            w.scaled[j,i] = pole*cell.overlap[j,i]
        end
        for i in eachindex(w.local_diagonal)
            w.local_diagonal[i] += pole*cell.weights[i,j]
        end
    end
    mul!(w.psi,cell.vectors,w.scaled)
    mul!(w.C,transpose(cell.overlap),w.scaled)
    all(isfinite,w.C) && all(isfinite,w.psi) || error("нечисловая локальная резольвента")
end

# Решаем (I−CB)X=C. Для контроля потери точности сравниваем оценку
# 1/‖(I−CB)⁻¹‖ с 1+‖C‖‖B‖, включая сокращение в самой разности.
function _matsubara_reduced!(w)
    (;C,B,X,system,factors,tmp) = w
    mul!(system,C,B)
    system .*= -1
    for i in axes(system,1)
        system[i,i] += 1
    end
    scale = opnorm(system,1)
    isfinite(scale) && scale>0 || throw(ArgumentError("недопустимая система Дайсона"))
    F = lu!(copyto!(factors,system);check=false)
    issuccess(F) || throw(ArgumentError("вырожденная система Дайсона"))
    rcond = LinearAlgebra.LAPACK.gecon!('1',F.factors,scale)
    margin = (rcond*scale)/(1+opnorm(C,1)*opnorm(B,1))
    isfinite(margin) && margin>64eps(Float64) ||
        throw(ArgumentError("потеря точности в знаменателе Дайсона"))
    ldiv!(F,copyto!(X,C))
    mul!(tmp,system,X)
    tmp .-= C
    denom = opnorm(C,1)+scale*opnorm(X,1)
    isfinite(denom) && denom>0 || error("неопределённая норма уравнения Дайсона")
    residual = opnorm(tmp,1)/denom
    residual<=1e-11 && all(isfinite,X) || error("велика невязка локального обращения Дайсона")
    return (;margin,residual)
end

# При переносе левого конца l — первая координата, h — последняя.
# У правого конца они меняются местами. В произведении нет сопряжения.
function _matsubara_end(ctx,A,gain,l,h)
    margin = 1.
    for _ in 1:ctx.radius
        t = gain*A[l,l]
        den = 1-t
        margin = min(margin,abs(den)/(1+abs(t)))
        margin>64eps(Float64) || throw(ArgumentError("потеря точности при исключении периода"))
        gain = ctx.hop2*(A[h,h]+A[l,h]*A[h,l]*(gain/den))
        isfinite(gain) || throw(ArgumentError("нечисловой вклад соседнего периода"))
    end
    return gain,margin
end

# В Σ нет межпериодных связей. Один и тот же блок рассеивает во всех
# периодах. Сначала вычисляем его отклик без соседей, затем добавляем
# два независимых вклада соседних цепей и пересчитываем центральный блок.
function _matsubara_centre!(w,ctx,diagonal,source)
    (;B,C,X,psi,local_diagonal,tmp,response,change) = w
    r = size(ctx.frame,2)
    fill!(B,0)
    if isnothing(source)
        A = C
        inner = (;margin=1.,residual=0.)
    else
        B[1:r,1:r] .= source
        inner = _matsubara_reduced!(w)
        A = X
    end
    l,h = r+1,r+2
    B[l,l],ml = _matsubara_end(ctx,A,complex(ctx.left),l,h)
    B[h,h],mh = _matsubara_end(ctx,A,complex(ctx.right),h,l)
    outer = _matsubara_reduced!(w)
    # diag(R+ψ(B+BXB)ψᵀ). Полное обращение nz×nz не требуется.
    mul!(tmp,X,B)
    mul!(response,B,tmp)
    response .+= B
    mul!(change,psi,response)
    copyto!(diagonal,local_diagonal)
    for j in axes(psi,2), i in eachindex(diagonal)
        diagonal[i] += change[i,j]*psi[i,j]
    end
    all(isfinite,diagonal) && maximum(imag,diagonal)<=1e-10 ||
        error("нарушена диссипация координатной резольвенты")
    return (;boundary=min(ml,mh),margin=min(inner.margin,outer.margin),
        residual=max(inner.residual,outer.residual))
end

function _matsubara_reciprocity!(loss,A)
    all(isfinite,A) || throw(ArgumentError("нечисловой матричный блок"))
    delta = 0.
    for j in axes(A,2), i in axes(A,1)
        delta = max(delta,abs(A[i,j]-A[j,i]))
        loss[i,j] = 0.5im*(A[i,j]-conj(A[j,i]))
    end
    gap = delta/max(1.,maximum(abs,A))
    gap<=1e-10 || throw(ArgumentError("нарушена комплексная симметрия в нулевом поле"))
    all(isfinite,loss) || throw(ArgumentError("нечисловая антиэрмитова часть"))
    floor = minimum(eigvals!(Hermitian(loss)))
    floor>=-1e-10 || throw(ArgumentError("нарушена диссипация на положительной частоте"))
    return gap,floor
end

"""
    _matsubara_dyson(ctx,mu,omega,S;workers=1)

Для положительных частот ω и Σ с осями (r,r,ω,k) при z=μ+iω вернуть
проекцию G=QᵀR₀₀Q, диагонали R₀₀ и свободной R₀₀ при той же U и том же
числе периодов, а также численные проверки. Здесь R — полная резольвента
конечной цепи на всех координатах, 00 обозначает центральный период.
Частоты различны. Сохраняется их входной порядок, в том числе при
разделении опорных и отложенных узлов.
"""
function _matsubara_dyson(ctx,mu,omega,S;workers=1)
    μ = _matsubara_real_input(mu)
    omega isa AbstractVector{Float64} && S isa AbstractArray{ComplexF64,4} ||
        throw(ArgumentError("ожидаются частоты Float64 и четырёхмерная Σ типа ComplexF64"))
    Base.require_one_based_indexing(omega,S)
    nw,nk = length(omega),length(ctx.cells)
    nz,r = size(ctx.frame)
    nw>0 && all(x->isfinite(x) && x>0,omega) && allunique(omega) ||
        throw(ArgumentError("нужны различные положительные частоты"))
    size(S)==(r,r,nw,nk) || throw(DimensionMismatch("ожидается Σ с осями (r,r,ω,k)"))
    slots = _matsubara_resolvent_workers(workers,nk*nw)
    G = Array{ComplexF64}(undef,size(S))
    diagonal = Array{ComplexF64}(undef,nz,nw,nk)
    free = similar(diagonal)
    metrics = Matrix{Float64}(undef,6,nw*nk)
    N._production_worker_ranges!(nw*nk,slots;nested=true) do _,lo,hi
        w = _matsubara_resolvent_buffers(nz,r)
        for j in lo:hi
            i,k = mod1(j,nw),cld(j,nw)
            σ = view(S,:,:,i,k)
            g = view(G,:,:,i,k)
            d = view(diagonal,:,i,k)
            f = view(free,:,i,k)
            gapS,minS = _matsubara_reciprocity!(w.loss,σ)
            _matsubara_cell!(w,ctx.cells[k],complex(μ,omega[i]))
            a = _matsubara_centre!(w,ctx,f,nothing)
            if iszero(σ)
                copyto!(d,f)
                b = a
            else
                b = _matsubara_centre!(w,ctx,d,σ)
            end
            g .= view(w.X,1:r,1:r)
            gapG,minG = _matsubara_reciprocity!(w.loss,g)
            metrics[:,j] .= (min(a.boundary,b.boundary),min(a.margin,b.margin),
                max(a.residual,b.residual),max(gapS,gapG),minS,minG)
        end
    end
    check = (;min_boundary=minimum(view(metrics,1,:)),min_system=minimum(view(metrics,2,:)),
        solve_residual=maximum(view(metrics,3,:)),reciprocity=maximum(view(metrics,4,:)),
        min_S=minimum(view(metrics,5,:)),min_G=minimum(view(metrics,6,:)))
    return (;G,diagonal,free,check)
end
