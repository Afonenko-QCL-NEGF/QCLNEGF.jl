# Для каждого остатка по |s| все центры видят одну конечную цепь.
# В сумме через все классы надо обработать m внутренних энергий и
# offset внешних с одной стороны. Вне полосы источников нет инжекций.
function _field_shared_contacts(chain,cache,m,stride,pad,sources,nkin,slots,parts=nothing)
    d = abs(stride)
    offset = d*(chain.periods÷2)
    r,nk = size(cache,2)-2,size(cache,4)
    0<d<=m && size(cache,3)==m+2offset ||
        throw(DimensionMismatch("цепь с общими границами БДД"))
    if !isnothing(parts)
        n = m-2pad
        nkin==2 && !isnothing(sources) && n>d && size(sources.n,3)==n &&
            size(parts)==(fld(n-1,d),2,m,nk) ||
            throw(DimensionMismatch("источники производной цепи"))
    end
    tails = Array{ComplexF64}(undef,2,m,nk)
    feeds = Array{Float64}(undef,nkin,2,m,nk)
    # Отдельная задача на каждую сторону каждого класса и кольца.
    # Граничный отклик сохраняется до включения собственного периода.
    jobs = 2d*nk
    N._production_worker_ranges!(jobs,min(slots,jobs);nested=true) do _,lo,hi
        tape = zeros(nkin)
        weights = isnothing(parts) ? nothing : zeros(size(parts,1))
        trial = Vector{ComplexF64}(undef,r)
        for job in lo:hi
            block,lane = fldmod(job-1,d)
            k,side = fld(block,2)+1,mod(block,2)+1
            src = isnothing(sources) ? nothing :
                (;n=view(sources.n,:,:,:,k),p=view(sources.p,:,:,:,k),sources.f,sources.fb)
            δ = side==1 ? stride : -stride
            first = δ>0 ? 1+lane-offset : m-lane+offset
            last = δ>0 ? m : 1
            g = complex(side==1 ? chain.left : chain.right)
            fill!(tape,0.)
            isnothing(weights) || fill!(weights,0.)
            for e in first:δ:last
                if 1<=e<=m
                    if !isnothing(parts)
                        copyto!(view(parts,:,side,e,k),weights)
                    end
                    tails[side,e,k] = g
                    copyto!(view(feeds,:,side,e,k),tape)
                end
                # Последний узел не передаёт отклик внутри группы.
                (δ>0 ? e+δ>m : e+δ<1) && break
                G = view(cache,:,:,e+offset,k)
                # Первый элемент относится к ближайшему источнику.
                # Сдвиг списка должен предшествовать присоединению G.
                if !isnothing(weights)
                    for i in length(weights):-1:2
                        weights[i] = weights[i-1]
                    end
                    weights[1] = 0.
                end
                g = _field_feed_step!(tape,src,chain,G,e-pad,side,trial,g,weights,1)
            end
        end
    end
    return (;tails,feeds)
end

_field_shared(ctx) = get(ctx,:drive_boundary,:window) in (:shared,:shared_paired)
_field_paired(ctx) = get(ctx,:drive_boundary,:window) in (:window_paired,:shared_paired)

function _bdd_drive_boundary(mode,driven,verify,previous)
    mode isa Symbol && mode in (:window,:shared,:window_paired,:shared_paired) ||
        throw(ArgumentError("неизвестные граничные условия БДД"))
    (mode===:window || (driven && verify)) ||
        throw(ArgumentError("вариант границ требует проверяемого полевого шага"))
    if previous isa NamedTuple
        if hasproperty(previous,:drive_shift)
            get(previous,:drive_boundary,:window)===mode ||
                throw(ArgumentError("изменены границы поля при рестарте"))
        elseif hasproperty(previous,:drive_boundary)
            throw(ArgumentError("границы поля в нулевой опоре"))
        end
    end
    return nothing
end

# На новой причинной мере дисперсия восстанавливается из Γ. Исключаем
# внешние переходы только при сборке свежих n,p. Исходная нижняя линия
# остаётся целой для профиля, потока и контроля краёв.
function _field_rate_input(G,centre,paired)
    paired || return G
    out = zero(G)
    copyto!(view(out,:,:,centre,:),view(G,:,:,centre,:))
    return out
end
