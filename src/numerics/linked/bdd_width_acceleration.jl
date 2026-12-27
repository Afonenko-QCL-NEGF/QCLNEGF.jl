# Андерсон в метрике полной полосы и кольцевых весов. Сохраняем
# невязки и приращения в коротком формате, сами состояния в Float64.
function _width_history(W,U,m)
    m isa Int && m>=1 || throw(ArgumentError("неверная глубина памяти"))
    rows=[(;r=similar(W,Float32),dx=similar(W,Float32),u=similar(U)) for i in 1:m]
    return (;rows,size=Ref(0),gram=zeros(m,m),candidate=similar(W))
end

function _width_pair(A,B,p)
    x=0.
    for k=1:p.nk
        a=0
        for j in 1:p.r,i in 1:j
            a+=1
            s=0.
            @inbounds @simd for e in axes(A,1)
                s+=Float64(A[e,a,k])*Float64(B[e,a,k])
            end
            x+=p.wk[k]*(i==j ? 1 : 2)*s
        end
    end
    return x
end

function _width_extrapolate(g::Matrix{Float64})
    m=size(g,1)
    fallback=[zeros(m-1);1.]
    m==1 && return fallback
    scale=maximum(abs,g)
    if iszero(scale) || !isfinite(scale)
        return fallback
    end
    # Минимум cᵀGc при сумме c, равной единице.
    for exponent in -13:0
        v=try
            Symmetric(g/scale+10.0^exponent*I)\ones(m)
        catch e
            # При потере ранга продолжаем прежний ряд регуляризаций.
            _field_singular(e) || rethrow()
            continue
        end
        total=sum(v)
        isfinite(total) && !iszero(total) || continue
        c=v/total
        all(isfinite,c) && norm(c,1)<=16 && return c
    end
    return fallback
end

function _width_positive(W,r)
    Z=zeros(r,r)
    for k in axes(W,3),e in axes(W,1)
        a=0
        @inbounds for j in 1:r,i in 1:j
            a+=1
            Z[i,j]=W[e,a,k]
        end
        issuccess(cholesky!(Symmetric(Z);check=false)) || return false
    end
    return true
end

function _width_anderson!(history,state,trial,update,p,alpha;control=nothing,guard=nothing)
    (;rows,gram,candidate)=history
    W,U=state.width,state.U
    if history.size[]==length(rows)
        push!(rows,popfirst!(rows))
        gram[1:end-1,1:end-1].=gram[2:end,2:end]
    else
        history.size[]+=1
    end
    m=history.size[]
    lastrow=rows[m]
    @. lastrow.r=trial-W
    @. lastrow.u=U+alpha*(update.U-U)
    if isnothing(control)
        for i=1:m
            gram[i,m]=gram[m,i]=_width_pair(rows[i].r,lastrow.r,p)
        end
        G=gram[1:m,1:m]
    else
        G=_width_joint_gram!(control.joint,rows,m,control.d,control.energy,control.kT,p)
    end
    c=_width_extrapolate(G)
    extra=any(!iszero,view(c,1:m-1))
    accepted=false
    backtracks=0
    if extra
        @. candidate=W+alpha*c[m]*(trial-W)
        cs=0.
        for j in 1:m-1
            row=rows[j]
            cs+=c[j]
            @. candidate+=alpha*c[j]*row.r-cs*row.dx
        end
        # Уменьшаем только экстраполяцию. Каждый раз и Γ, и веса
        # потенциалов сдвигаются на полпути к последнему прямому шагу.
        # Исходные W и trial остаются доступны до принятия решения.
        while all(isfinite,candidate)
            if _width_positive(candidate,p.r)
                accepted=true
                break
            end
            backtracks==4 && break
            backtracks+=1
            @. candidate=.5*candidate+.5*((1-alpha)*W+alpha*trial)
            c .*= .5
            c[m]+=.5
        end
    end
    if !accepted
        fill!(c,0.)
        c[m]=1.
        @. candidate=(1-alpha)*W+alpha*trial
    end
    @. lastrow.dx=candidate-W
    Unew=extra && !accepted ? (1-alpha)*U+alpha*update.U : sum(c[i]*rows[i].u for i in 1:m)
    audit=(;)
    if !isnothing(guard)
        reference=Float64[]
        proposal=Float64[]
        if accepted
            # Обе пробы стартуют с одним μ. После построения двух входов
            # W свободен для результата подстановки, trial хранит прямой шаг.
            @. trial=(1-alpha)*W+alpha*trial
            direct=(1-alpha)*U+alpha*update.U
            reference=guard((;width=trial,U=direct,update.mu),W)
            proposal=guard((;width=candidate,U=Unew,update.mu),W)
            all(v->v isa Vector{Float64} && length(v)==7 &&
                all(x->isfinite(x) && x>=0,v),(reference,proposal)) ||
                error("неверные невязки проверки Андерсона")
            if any(proposal .> reference)
                accepted=false
                fill!(c,0.)
                c[m]=1.
                copyto!(candidate,trial)
                Unew=direct
                # Прямое приращение в точности истории. Состояние
                # восстанавливается из прямой пробы Float64 без округления.
                @. lastrow.dx=alpha*lastrow.r
            end
        end
        audit=(;guard_reference=reference,guard_proposal=proposal)
    end
    copyto!(W,candidate)
    return (;width=W,U=Unew,update.mu),(;c,extra,accepted,audit...),backtracks
end
