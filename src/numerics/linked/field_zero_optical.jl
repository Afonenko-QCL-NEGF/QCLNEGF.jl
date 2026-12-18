# При V=0 передаём Γ из двух использованных источников до сборки S.
# Если |Im r|≫‖Γ‖, вычитание S−S† может потерять часть ширины ещё
# до обращения цепи. Сохраняем также прямой скачок и его обусловленность.
_zero_jump_start() = (;residual=0.,backward=0.,relative=0.,rcond=Inf)

function _zero_jump_check(old,Z,A)
    J = im .* (Z .- Z')
    d = norm(J-A)
    t = max(2norm(Z),floatmin(Float64))
    m = max(norm(A),norm(J),floatmin(Float64))
    # d/2 есть минимальная поправка к Z в норме Фробениуса, при
    # которой i(Z−Z†)=A. rcond — обратная обусловленность вычитания.
    return (;residual=max(old.residual,d/max(1.,m)),
        backward=max(old.backward,d/t),relative=max(old.relative,d/m),
        rcond=min(old.rcond,norm(A)/t))
end

function _zero_optical_failures(q)
    out = Symbol[]
    q.replay<=1e-10 || push!(out,:optical_replay)
    q.reciprocity<=1e-10 || push!(out,:optical_reciprocity)
    q.identity<=1e-8 || push!(out,:optical_identity)
    max(q.jump.residual,q.width.residual)<=1e-8 || push!(out,:optical_jump)
    max(q.jump.backward,q.width.backward)<=1e-10 || push!(out,:optical_backward)
    return out
end

@views function _zero_optical_report(data,A,gamma,G2,P2)
    (;G,S,L,P) = data
    all(x->size(x)==size(G),(S,L,P,A,gamma,G2,P2)) && !isempty(G) ||
        throw(DimensionMismatch("матрицы оптической проверки нуля"))
    replay = reciprocity = identity = 0.
    jump,width = _zero_jump_start(),_zero_jump_start()
    for k in axes(G,4), e in axes(G,3)
        g,s = G[:,:,e,k],S[:,:,e,k]
        a,b = A[:,:,e,k],gamma[:,:,e,k]
        l,p = L[:,:,e,k],P[:,:,e,k]
        replay = max(replay,_zero_rel(g,G2[:,:,e,k]),_zero_rel(p,P2[:,:,e,k]))
        reciprocity = max(reciprocity,_zero_rel(a,transpose(a)),_zero_rel(b,transpose(b)))
        identity = max(identity,_zero_rel(a,l+p))
        jump = _zero_jump_check(jump,g,a)
        width = _zero_jump_check(width,s,b)
    end
    all(isfinite,(replay,reciprocity,identity,values(jump)...,values(width)...)) ||
        error("нечисловая оптическая проверка нуля")
    q = (;replay,reciprocity,identity,jump,width)
    return (;passed=isempty(_zero_optical_failures(q)),q...)
end

function _field_zero_optical(ctx,state)
    (;chain,basis,w,workers) = ctx
    iszero(w.stride) && iszero(w.voltage) ||
        throw(ArgumentError("оптическая проверка равновесия требует нулевого поля"))
    (;data,used) = state
    size(used.n)==size(used.p)==size(data.S) ||
        throw(DimensionMismatch("ширина на входе оптической проверки"))
    gamma = used.n+used.p
    # Первый канал распространяет Γ со всеми контактными инжекциями.
    # Второй повторяет исходный P при том же G и том же потенциале.
    sources = _field_sources((;n=gamma,used.p),w)
    repeat = _field_chain(chain,basis,w.lower,data.S,used.U,w.step,0,workers;
        sources,projected_only=true)
    central(X) = view(X,:,:,w.centre,:)
    A = central(repeat.kinetics[1].green)
    report = _zero_optical_report(data,A,gamma,central(repeat.green),
        central(repeat.kinetics[2].green))
    return (;A,gamma),report
end
