# Пары (значение, вариация) нужны только в двух рекурсиях для торцов.
# Обход классов, внешних периодов и обеих границ окна остаётся общим
# с _modular_diagonal_green.
struct _ModularDiagonalJet{T}
    value::T
    delta::T
end

const _ModularTangentEnd = _ModularDiagonalJet{_ModularDiagonalEnd}
const _MODULAR_TANGENT_ZERO = _ModularDiagonalEnd(0.,0.,0.,0.)
_modular_tangent_end(y::_ModularDiagonalEnd) = _ModularTangentEnd(y,_MODULAR_TANGENT_ZERO)
_modular_tangent_end(y::_ModularTangentEnd) = y

struct _ModularTangentSources{T,A<:AbstractArray{ComplexF64,3},B<:AbstractArray{ComplexF64,3}}
    sigma::A
    delta::B
    direction::T
end

# В H уже включено исходное U. Вариация U входит на каждом периоде,
# в том числе вне окна обеих инжекций и за последним центром Σ.
@inline function _modular_diagonal_source(S::_ModularTangentSources,n,p,i,e,k,pad)
    v = S.direction
    a,b,c = _modular_diagonal_source(S.sigma,n,p,i,e,k,pad)
    da,db,dc = _modular_diagonal_source(S.delta,v.n,v.p,i,e,k,pad)
    return _ModularDiagonalJet(a,da+v.U[i]),_ModularDiagonalJet(b,db),_ModularDiagonalJet(c,dc)
end

# В общем обходе локальный знаменатель равен (E-H)−Σ.
@inline Base.:-(a::Real,b::_ModularDiagonalJet{ComplexF64}) =
    _ModularDiagonalJet(a-b.value,-b.delta)

@inline _modular_delta_abs2(x,dx) = 2real(conj(x)*dx)

# Производная в однородных координатах не требует деления на v.
# Общий ненулевой множитель c у (u,v) и |c|² у (n,p) не меняет
# физического состояния поверхности. Поэтому нормируем вариацию тем же
# масштабом и снимаем с неё общий множитель, включая фазу. Производная
# выбора максимума в нормировке при этом не нужна даже при равенстве модулей.
@inline function _modular_diagonal_extend(y,a::_ModularDiagonalJet{ComplexF64},t2,
        n::_ModularDiagonalJet{Float64},p::_ModularDiagonalJet{Float64})
    s = _modular_tangent_end(y)
    z,dz = s.value,s.delta
    out = _modular_diagonal_extend(z,a.value,t2,n.value,p.value)
    u = z.v
    v = a.value*u-t2*z.u
    scale = max(abs(real(u)),abs(imag(u)),abs(real(v)),abs(imag(v)))
    du = dz.v/scale
    dv = (a.delta*u+a.value*dz.v-t2*dz.u)/scale
    w,dw = abs2(u),_modular_delta_abs2(u,dz.v)
    dn = ((n.delta*w+n.value*dw+t2*dz.n)/scale)/scale
    dp = ((p.delta*w+p.value*dw+t2*dz.p)/scale)/scale
    c = (conj(out.u)*du+conj(out.v)*dv)/(abs2(out.u)+abs2(out.v))
    delta = _ModularDiagonalEnd(du-c*out.u,dv-c*out.v,
        dn-2real(c)*out.n,dp-2real(c)*out.p)
    return _ModularTangentEnd(out,delta)
end

# После соединения остаются именно производные L,P. Базовые значения
# нужны для правила частного и проверки полюса полной цепи.
@inline function _modular_diagonal_join(left::_ModularTangentEnd,right,t2)
    s = _modular_tangent_end(right)
    l,dl = left.value,left.delta
    r,dr = s.value,s.delta
    L,P = _modular_diagonal_join(l,r,t2)
    h = l.v*r.v-t2*l.u*r.u
    dh = dl.v*r.v+l.v*dr.v-t2*(dl.u*r.u+l.u*dr.u)
    d,dd = abs2(h),_modular_delta_abs2(h,dh)
    a,da = abs2(r.v),_modular_delta_abs2(r.v,dr.v)
    b,db = t2*abs2(l.u),t2*_modular_delta_abs2(l.u,dl.u)
    return (da*l.n+a*dl.n+db*r.n+b*dr.n-L*dd)/d,
        (da*l.p+a*dl.p+db*r.p+b*dr.p-P*dd)/d
end

# Основные массивы на шаге, сверх входов. Учитываем обе Σ, удвоенную
# ленту, выход свёртки и окаймлённую задачу. БПФ проверяет свой пик
# до выделения ленты, с вычетом сохранённой первой Σ.
function _modular_diagonal_tangent_bytes(q)
    (;nz,nk,M,slots,counts) = q.line
    sigma = sizeof(ComplexF64)*big(nz)*(M+2big(q.pad))*nk
    extra = sizeof(_ModularDiagonalEnd)*big(nz)*maximum(counts)*slots
    outputs = 2sizeof(Float64)*big(nz)*M*nk
    poisson = sizeof(Float64)*big(nz+1)*(5nz+16)
    return 2sigma+_modular_diagonal_bytes(q)+extra+outputs+poisson
end

function _modular_diagonal_tangent_green(q,x,v)
    (;line,pad,workers,max_bytes) = q
    (;nz,nk,M) = line
    _modular_diagonal_tangent_bytes(q)<=max_bytes ||
        throw(ArgumentError("недостаточно памяти для вариации диагонального шага"))
    for y in (x,v)
        y isa NamedTuple && all(s->hasproperty(y,s),(:n,:p,:U)) ||
            throw(ArgumentError("для состояния и направления нужны n,p,U"))
        size(y.n)==size(y.p)==(nz,M,nk) && y.U isa AbstractVector{Float64} &&
            length(y.U)==nz || throw(DimensionMismatch("оси состояния или направления"))
    end
    sigma = _modular_diagonal_sigma(x.n,x.p;pad,workers,max_bytes)
    delta = _modular_diagonal_sigma(v.n,v.p;pad,workers,max_bytes=max_bytes-sizeof(sigma),
        signed=true)
    return _modular_diagonal_tangent_chain(q,x,v,sigma,delta)
end

# Фазы используют ту же рекурсию, но обе дисперсии получают со всей
# энергофазовой сетки до выбора фазы и сдвига центров всей цепи.
function _modular_diagonal_tangent_chain(q,x,v,sigma,delta)
    (;line,pad) = q
    (;nz,nk,M,d,slots,spaces,counts,voltage) = line
    _modular_diagonal_check(q,sigma,x.n,x.p,x.U)
    _modular_diagonal_check(q,delta,v.n,v.p,v.U)
    S = _ModularTangentSources(sigma,delta,v)
    H = [_modular_open_hamiltonian(space,k,x.U,voltage) for space in spaces,k in 1:nk]
    L = fill(NaN,nz,M,nk)
    P = copy(L)
    N._production_worker_ranges!(d*nk,slots;nested=true) do _,lo,hi
        tape = Vector{_ModularTangentEnd}(undef,nz*maximum(counts))
        for index in lo:hi
            lane,k = mod1(index,d),cld(index,d)
            _modular_diagonal_class!(L,P,tape,line,H,S,x.n,x.p,pad,lane,k)
        end
    end
    all(isfinite,L) && all(isfinite,P) || error("неполная или нечисловая вариация отклика")
    return (;L,P)
end

# Окаймление и метрика как в RefOps.solve_periodic_poisson. Доноры
# фиксированы, поэтому в правой части только вариация электронной плотности.
# Компонента полного числа остаётся у множителя окаймления.
function _modular_tangent_poisson(q,profile)
    (;profiles,grids,scales) = q.el
    w = grids.wˣ
    L = RefOps.build_poisson_matrix(profiles,grids)
    b = scales.λ_P .* ((q.units.target_dimless .* profile)./w)
    uniform = all(==(first(w)),w)
    root = uniform ? ones(length(w)) : sqrt.(w)
    A = uniform ? L : Diagonal(root)*L*Diagonal(inv.(root))
    scale = maximum(sum(abs,A;dims=2))
    v = root/norm(root)
    bordered = [A./scale v; v' 0.]
    rhs = vcat(root .* b ./ scale,0.)
    solution = bordered \ rhs
    return solution[1:end-1] ./ root
end

"""
    _modular_diagonal_tangent(q,x,v)

Действие якобиана сырой диагональной подстановки при фиксированных
сетках, поле, торцах и ядрах. Состояние x и направление v задаются
независимыми вещественными диагоналями n,p в E₀ и U в E₀. Поле mu
не участвует. Возвращаются вариации свежих n,p, выхода Пуассона U,
профиля в долях донорного листа и прямого числа I. Смешивание,
подбор числа и вычитание входного направления не выполняются.
"""
function _modular_diagonal_tangent(q,x,v)
    (;L,P) = _modular_diagonal_tangent_green(q,x,v)
    profile = _modular_charge(q,L)
    I = sum(profile)
    U = _modular_tangent_poisson(q,profile)
    isfinite(I) && all(isfinite,U) || error("неконечная вариация числа или потенциала")
    src = _modular_diagonal_scatter(q.op,L,P;workers=q.workers)
    return (;src.n,src.p,U,profile,I)
end
