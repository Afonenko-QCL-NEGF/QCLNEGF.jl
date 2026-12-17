# Энергии считываются в тех же единицах, что и kT. Перенос строится
# в переменных x=(ε−μ)/kT, y=(2n+1)π и d=Ω/kT, без данных решателя.
function _matsubara_mesh(h,power)
    indices = collect(0:6)
    for j in 0:h*power
        n = round(Int,exp2(j/h)-1)
        n>last(indices) && push!(indices,n)
    end
    return indices
end

"""
    _matsubara_control_indices(indices)

Пять опорных номеров из рабочей сетки, затем 28 дополнительных
из более плотной сетки Мацубары. Порядок разделяет две группы контроля.
"""
function _matsubara_control_indices(indices::AbstractVector)
    n = _matsubara_indices(indices)
    length(n)≥21 && issorted(n) || throw(ArgumentError("неподходящая исходная сетка"))
    extra = setdiff(_matsubara_mesh(17,17),n)
    length(extra)≥28 || throw(ArgumentError("недостаточно дополнительных частот"))
    anchor = n[[1,3,7,length(n)÷3+1,end]]
    chosen = round.(Int,range(0,length(extra)-1;length=28)) .+ 1
    return [anchor;extra[chosen]]
end

function _matsubara_grid(grid, control)
    if grid === :standard
        h, power, domain, tolerance, count = 7, 17, 2.0^15, 4e-15, 460
    elseif grid === :refined
        h, power, domain, tolerance, count = 9, 20, 2.0^17, 2e-15, 550
    else
        throw(ArgumentError("неизвестная сетка частот Мацубары"))
    end
    if control
        domain, tolerance, count = max(domain,exp2(16.5)), 2e-15, 719
    end
    indices = _matsubara_mesh(h,power)
    x = [0.; exp.(range(log(.01),log(domain);length=count))]
    x[end] = domain
    return (;indices,x,domain,tolerance,count)
end

# Нормированный отклик единичной линии. У нечётной по x вещественной
# и чётной мнимой частей разные коэффициенты переноса. Множитель 1+2nB
# относится к ковариации, включая конечный акустический предел при d=0.
function _matsubara_response!(R,I,x,y,d)
    size(R)==size(I)==(length(y),length(x)) || throw(DimensionMismatch("оси отклика"))
    t = tanh(d/2)
    for l in eachindex(x)
        p = .5-.5*tanh(x[l]/2)*t
        a, b = x[l]-d, x[l]+d
        for i in eachindex(y)
            u, v = a/y[i], b/y[i]
            w, z = p/(1+u*u), (1-p)/(1+v*v)
            R[i,l] = -(u*w+v*z)
            I[i,l] = -(w+z)
        end
    end
    return nothing
end

function _matsubara_svd(B,tolerance)
    F = svd(B;alg=LinearAlgebra.QRIteration())
    rank = count(>(tolerance*first(F.S)),F.S)
    U = F.U[:,1:rank]
    H = F.Vt[1:rank,:] ./ F.S[1:rank]
    return (;B,U,H,rank)
end

function _matsubara_buffers(f,rows,probes)
    n,m = size(f.B)
    return (;target=zeros(rows,m), residual=zeros(rows,m), work=zeros(rows,f.rank),
        coef=zeros(rows,n), values=zeros(rows,probes))
end

# Двукратное уточнение уменьшает ошибку, внесённую проекцией на почти
# линейно зависимые спектральные ядра. Одна факторизация для всех Ω.
function _matsubara_project!(a,f)
    mul!(a.work,a.target,transpose(f.H))
    mul!(a.coef,a.work,transpose(f.U))
    for _ in 1:2
        mul!(a.residual,a.coef,f.B)
        @. a.residual = a.target-a.residual
        mul!(a.work,a.residual,transpose(f.H))
        mul!(a.coef,a.work,transpose(f.U),1.,1.)
    end
    return a.coef
end

# Отложенные энергии и обе стороны каждого сдвига. Коэффициенты для
# обычных частот и для независимых проверочных частот считаются вместе.
function _matsubara_probes(d,domain,indices,dest)
    x = [exp.(range(log(.0001),log(domain);length=999)); d; d.+1e-10;
         max.(0.,d.-1e-10); -d; -sqrt(2.); -domain]
    unique!(sort!(x))
    n = Int[dest;indices[1:7:end];0:11;24;146;1530;7619;76211;355760;1594521]
    unique!(n)
    return x,n
end

# Независимая запись через f и exp(−Ω/kT), без вычитания двух больших
# бозевских чисел при Ω≈0. Оцениваем ошибку уже для возвращаемых карт.
function _matsubara_error(R,I,x,y,d)
    e = exp(-d)
    integral = response = 0.
    for l in eachindex(x)
        u = exp(-abs(x[l]))
        f = (x[l]<0 ? 1. : u)/(1+u)
        p = (f+e*(1-f))/(1+e)
        for i in eachindex(y)
            z = complex(-x[l],y[i])
            direct = p/(z+d)+(1-p)/(z-d)
            error = abs(complex(R[i,l],I[i,l])-direct)
            integral = max(integral,error)
            response = max(response,y[i]*error)
        end
    end
    return response,integral
end

function _matsubara_indices(dest)
    dest isa AbstractVector && !isempty(dest) || throw(ArgumentError("нужны номера частот"))
    # Для представления нечётного 2n+1 без округления в Float64.
    all(n -> n isa Integer && !(n isa Bool) && 0≤n≤(2^52-1),dest) && allunique(dest) ||
        throw(ArgumentError("ожидались различные неотрицательные номера частот"))
    return collect(Int,dest)
end

"""
    _matsubara_transfer(kT, shifts; grid=:standard, dest_indices=nothing)

Равновесная свёртка единичной спектральной линии для вещественного базиса.
Частоты положительны, номер первой равен нулю. Энергии фононов в тех же
единицах, что и положительное kT. Первая группа имеет нулевой сдвиг.
Входная ось — indices, выходная — dest_indices. При явном списке назначения
применяется второе правило аппроксимации с расширенной областью проверки.

Для каждой группы a матрицы realmap[:,:,a] и imagmap[:,:,a] действуют
слева на Re G и Im G. Множители ωⱼ/ωᵢ учтены. При нулевом сдвиге
получается перенос самой G. Занятость единичной спектральной массы
равна 1/2 + real(G)⋅moment. Спин, мера колец и общий множитель
излучения и поглощения не включены. Контроль на отложенных линиях
ограничен указанной областью и не подтверждает сходимость решателя.
"""
function _matsubara_transfer(kT,shifts;grid=:standard,dest_indices=nothing)
    kT isa Real && !(kT isa Bool) && isfinite(Float64(kT)) && Float64(kT)>0 ||
        throw(ArgumentError("kT должно быть положительным и конечным"))
    kt = Float64(kT)
    shifts isa AbstractVector && !isempty(shifts) &&
        all(s -> s isa Real && !(s isa Bool) && isfinite(s),shifts) &&
        iszero(first(shifts)) && all(>(0),Iterators.drop(shifts,1)) ||
        throw(ArgumentError("первый сдвиг должен быть нулевым, остальные положительными"))
    d = collect(Float64,shifts) ./ kt
    all(isfinite,d) || throw(ArgumentError("непредставимый сдвиг Ω/kT"))
    control = !isnothing(dest_indices)
    params = _matsubara_grid(grid,control)
    (;indices,x,domain,tolerance) = params
    dest = control ? _matsubara_indices(dest_indices) : copy(indices)
    probes,rows = _matsubara_probes(d,domain,indices,dest)
    y = (2. .* indices .+ 1) .* π
    target = (2. .* rows .+ 1) .* π
    omega = kt .* y
    dest_omega = kt .* target[1:length(dest)]
    all(isfinite,omega) && all(isfinite,dest_omega) ||
        throw(ArgumentError("непредставимая энергия Мацубары"))

    B = zeros(length(y),length(x))
    C = similar(B)
    _matsubara_response!(B,C,x,y,0.)
    re = _matsubara_svd(B,tolerance)
    im = _matsubara_svd(C,tolerance)
    q = _matsubara_buffers(re,1,0)
    @. q.target[1,:] = -.5*tanh(x/2)
    moment = vec(_matsubara_project!(q,re)) .* omega

    # Здесь вход уже без множителя y. Ошибка интеграла измеряется в
    # единицах kT G, ошибка функции — в единицах y kT G.
    G = [inv(complex(-v,u)) for u in y,v in probes]
    input_r, input_i = real.(G), imag.(G)
    observed = transpose(input_r)*(moment ./ kt)
    moment_error = maximum(abs.(observed .+ .5 .* tanh.(probes ./ 2)))
    a = _matsubara_buffers(re,length(rows),length(probes))
    b = _matsubara_buffers(im,length(rows),length(probes))
    realmap = zeros(length(dest),length(y),length(d))
    imagmap = similar(realmap)
    function_error = integral_error = row_norm = 0.
    for k in eachindex(d)
        _matsubara_response!(a.target,b.target,x,target,d[k])
        for (buf,fit,input,out) in ((a,re,input_r,realmap),(b,im,input_i,imagmap))
            coef = _matsubara_project!(buf,fit)
            if iszero(d[k])
                # На общих частотах нет причины терять даже точность округления.
                for (i,n) in pairs(rows)
                    j = searchsortedfirst(indices,n)
                    if j≤length(indices) && indices[j]==n
                        coef[i,:] .= 0.
                        coef[i,j] = 1.
                    end
                end
            end
            row_norm = max(row_norm,opnorm(coef,Inf))
            for j in eachindex(y), i in eachindex(target)
                coef[i,j] *= y[j]/target[i]
            end
            @views out[:,:,k] .= coef[1:length(dest),:]
            mul!(buf.values,coef,input)
        end
        ef,ei = _matsubara_error(a.values,b.values,probes,target,d[k])
        function_error = max(function_error,ef)
        integral_error = max(integral_error,ei)
    end
    check = (;moment_error,function_error,integral_error,ranks=(re.rank,im.rank),
        domain,svd_tolerance=tolerance,sample_count=params.count,control,
        ntest=length(probes),nfrequencies=length(rows),row_norm,moment_norm=norm(q.coef,1))
    moment_error<1e-13 && integral_error<1e-12 && isfinite(function_error) && isfinite(row_norm) ||
        throw(ArgumentError("перенос по частотам Мацубары не прошёл контроль: $check"))
    return (;indices,omega,dest_indices=dest,dest_omega,moment,realmap,imagmap,samples=x,check)
end
