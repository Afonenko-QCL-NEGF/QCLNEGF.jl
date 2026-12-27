# Классы обрабатываются последовательно. Помимо общего списка нужны
# три физических источника, произведения с рамой, плотный пучок,
# собственные векторы, обратная матрица и проверка невязки. Входы и
# кэши библиотек в оценку дополнительной памяти не входят.
function _modular_radial_pole_bytes(nz,width,periods,total)
    z,p = big(nz),big(periods)
    r = p*width
    return sizeof(ComplexF64)*(big(total)+3z^2*p+2z*p*r+20r^2+256r+8z^2+256z)
end

_modular_radial_incomplete(reason,maximum_rank,residual=Inf) =
    (;poles=ComplexF64[],complete=false,reason,maximum_rank,residual)

# В координатах D положительна и диагональна. В Ванье это R† D R.
# Сводим A v = t D v к обычной задаче конгруэнцией. Остаток проверяем
# на исходном пучке, включая обе половины вычисленной проекции D.
function _modular_radial_spectrum(A,D,lo,hi)
    n = size(A,1)
    n>0 && size(A)==size(D)==(n,n) || throw(DimensionMismatch("матрицы радиального пучка"))
    0<=lo<hi<Inf || throw(ArgumentError("неверные грани кольца в κ²"))
    fail(reason,residual=Inf) = _modular_radial_incomplete(reason,n,residual)
    all(isfinite,A) && all(isfinite,D) || return fail(:nonfinite)
    try
        R = if D isa Diagonal
            all(d->isreal(d) && real(d)>0,D.diag) || return fail(:slope)
            Diagonal(sqrt.(real.(D.diag)))
        else
            opnorm(D-D',Inf)<=128eps(Float64)*n*opnorm(D,Inf) || return fail(:slope)
            F = cholesky(Hermitian(D);check=false)
            issuccess(F) || return fail(:slope)
            F.U
        end
        C = (R'\A)/R
        all(isfinite,C) || return fail(:nonfinite)
        eig = eigen(C)
        poles = ComplexF64.(eig.values)
        length(poles)==n && all(isfinite,poles) && all(isfinite,eig.vectors) ||
            return fail(:spectrum)
        Y = R\eig.vectors
        B = D*Y
        err = opnorm(A*Y-B.*transpose(poles),Inf)
        dnorm,ynorm = opnorm(D,Inf),opnorm(Y,Inf)
        scale = max(opnorm(A,Inf),dnorm*maximum(abs,poles))*ynorm
        residual = err/max(scale,floatmin(Float64))
        isfinite(scale) && isfinite(residual) || return fail(:nonfinite)
        residual<=1.e-11 || return fail(:residual,residual)

        # B⁻¹ A Y = Λ + B⁻¹ (A Y − B Λ). Нормы дают общую оценку
        # радиусов кругов Гершгорина. Пороги обратной ошибки и потери
        # цифр взяты из _annular_resolvent. Здесь верхняя оценка
        # обусловленности учитывает и метрику. Оставляем запас на
        # округление обоих произведений даже при нулевом остатке.
        inverse = opnorm(inv(B),Inf)
        inverse*dnorm*ynorm*eps(Float64)<1.e-7 || return fail(:defective,residual)
        radius = max(128eps(Float64)*hi,inverse*max(err,8n*eps(Float64)*scale))
        for z in poles
            imag(z)>=-128eps(Float64)*max(1.,abs(z)) || return fail(:noncausal,residual)
            lo<=real(z)<=hi && imag(z)<=0 && return fail(:unresolved,residual)
            abs(z-clamp(real(z),lo,hi))>radius || return fail(:unresolved,residual)
        end
        # У жордановой пары расщепление порядка √ε иногда проходит
        # проверку обратной ошибки. При перекрытии кругов требуем,
        # чтобы определитель Грама различал два направления в метрике D.
        # Само совпадение полюсов допустимо, кратности не удаляем.
        for j in 2:n, i in 1:j-1
            abs(poles[i]-poles[j])<=2radius || continue
            a,b = view(eig.vectors,:,i),view(eig.vectors,:,j)
            scale2 = real(dot(a,a))*real(dot(b,b))
            scale2-abs2(dot(a,b))>128eps(Float64)*n*scale2 ||
                return fail(:defective,residual)
        end
        return (;poles,complete=true,reason=:ok,maximum_rank=n,residual)
    catch e
        e isa LinearAlgebra.SingularException && return fail(:defective)
        e isa LinearAlgebra.LAPACKException && e.info>0 && return fail(:spectrum)
        rethrow()
    end
end

# Один оператор для обеих кинетик. Повторно берём физические торцы,
# положение ячейки и падение поля из той же цепи, что в резольвенте.
# Строим H при t=0 напрямую, без вычитания tₖD из диагонали кольца.
function _modular_radial_pencil(space,radial,U,voltage,energy,S)
    (;nz,periods,plan) = space
    geometry = (;space.geometry...,diagonal=reshape(radial.base,:,1))
    H = _modular_open_hamiltonian((;space...,geometry),1,U,voltage)
    if hasproperty(space,:W)
        W = space.W
        A = energy*I-W'*(H*W)-_modular_project(space,S,nothing,nz)
        D = W'*(repeat(radial.slope,periods).*W)
        return A,D
    end
    ops = _modular_band_operators(space,energy,H,S,nothing,nothing,nothing,false)
    if iszero(plan.modes)
        A = Matrix{ComplexF64}(energy*I-H)
        for j in 1:periods
            rows = (j-1)*nz+1:j*nz
            view(A,rows,rows) .-= view(ops.Σ,:,:,j)
        end
        return A,Diagonal(repeat(radial.slope,periods))
    end
    # Полосная рама R до QR не ортонормирована. В A уже присутствует
    # E R†R, включая стыки, а в D сохраняем все пересечения хвостов.
    (;rank,block,count) = plan
    A = zeros(ComplexF64,rank,rank)
    block_rows(i) = (i-1)*block+1:min(i*block,rank)
    for i in 1:count, j in max(1,i-1):min(i+1,count)
        view(A,block_rows(i),block_rows(j)) .= _modular_band_retarded(ops,i,j)
    end
    D = zeros(ComplexF64,rank,rank)
    for j in 1:periods
        cols,R = _modular_band_rows(space,j)
        view(D,cols,cols) .+= R'*(radial.slope.*R)
    end
    return A,D
end

# Сверяем скачок Σᴿ с обеими текущими инжекциями. Во внешних периодах
# они нулевые, но эрмитова дисперсия из pad остаётся в пучке.
function _modular_radial_sources_match(S,B,C)
    tol = 64eps(Float64)*size(S,1)
    for j in axes(S,3)
        s,b,c = view(S,:,:,j),view(B,:,:,j),view(C,:,:,j)
        all(X->all(isfinite,X),(s,b,c)) || return false
        norm(b-b',Inf)<=tol*norm(b,Inf) && norm(c-c',Inf)<=tol*norm(c,Inf) ||
            return false
        norm(im*(s-s')-b-c,Inf)<=2tol*max(norm(s,Inf),norm(b,Inf),norm(c,Inf)) ||
            return false
    end
    return true
end

# При заданных U, Σᴿ и паре n,p на одном родительском кольце ищем
# все полюса по t=(k∥ L₀)². Энергии и матрицы заданы в E₀. Мера
# dt/(4π) на спин относится к последующей квадратуре. Включаем каждый
# энергетический класс ровно раз, сохраняем кратности и внешние корни.
# Неполный набор любого класса запрещает полюсное правило всего кольца.
function _modular_radial_poles(q,x,sigma,k;max_rank::Int=256,max_bytes::Int=q.max_bytes)
    (;line,pad,radial) = q
    (;nz,nk,N,M,shift,d,h,counts,spaces) = line
    k isa Int && 1<=k<=nk || throw(ArgumentError("неверный индекс исходного кольца"))
    pad>=0 && size(sigma)==(nz,nz,big(N)+2big(pad),nk) &&
        size(x.n)==size(x.p)==(nz,nz,N,nk) && length(x.U)==nz &&
        eltype(sigma)==eltype(x.n)==eltype(x.p)==ComplexF64 ||
        throw(DimensionMismatch("оси Σ, n,p и U радиального пучка"))
    d==(iszero(shift) ? M : abs(shift)) && M==N+2line.margin &&
        length(spaces)==length(counts) && counts==unique([fld(M,d),cld(M,d)]) &&
        line.voltage==line.step*shift && length(line.z)==M ||
        throw(ArgumentError("несогласованные энергетические классы"))
    width = first(spaces).plan.width
    for (s,c) in zip(spaces,counts)
        s.nz==nz && s.periods==c+2h && s.offsets==(-fld(c,2)-h:cld(c,2)-1+h) &&
            s.plan.width==width && s.plan.rank==big(width)*s.periods &&
            s.geometry.base==radial.base ||
            throw(ArgumentError("изменена длина класса, рама или диагональ БДД"))
    end
    maximum_rank = maximum(s->s.plan.rank,spaces)
    fail(reason) = _modular_radial_incomplete(reason,maximum_rank)
    maximum_rank<=max_rank || return fail(:rank)
    periods = last(counts)+2h
    total = (big(M)+2big(h)*d)*width
    _modular_radial_pole_bytes(nz,width,periods,total)<=max_bytes || return fail(:memory)
    length(radial.faces)==nk+1 && length(radial.slope)==length(radial.base)==nz &&
        all(v->isfinite(v) && v>0,radial.slope) || return fail(:slope)
    lo,hi = radial.faces[k],radial.faces[k+1]
    poles = Vector{ComplexF64}(undef,Int(total))
    used,residual = 0,0.
    for r in 1:d
        (;origin,centres) = _modular_class(M,shift,r)
        space = spaces[length(centres)-first(counts)+1]
        S,B,C = _modular_class_sources(line,space,origin,k,sigma,x.n,x.p,pad)
        _modular_radial_sources_match(S,B,C) || return fail(:sources)
        A,D = _modular_radial_pencil(space,radial,x.U,line.voltage,line.z[origin],S)
        result = _modular_radial_spectrum(A,D,lo,hi)
        residual = max(residual,result.residual)
        result.complete || return _modular_radial_incomplete(result.reason,maximum_rank,residual)
        copyto!(poles,used+1,result.poles,1,length(result.poles))
        used += length(result.poles)
    end
    used==total || return fail(:coverage)
    return (;poles,complete=true,reason=:ok,maximum_rank,residual)
end
