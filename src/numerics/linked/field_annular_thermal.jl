# На обеих тепловых опорах и Мацубаре нет сдвига между периодами.
# При произвольном комплексном t = κ² достаточно одного обращения
# и двух строк контактов, общих для всех периодов.
function _annular_thermal_point!(work,c,M,d,t)
    (;A,Y,rhs,small) = work
    (;left,right,hop,periods) = c
    _annular_block!(A,M,t,d)
    ldiv!(lu!(A),copyto!(Y,rhs))
    mul!(small,transpose(rhs),Y)
    function tail(i,j,wall)
        g = complex(wall)
        for _ in 1:periods÷2
            # Не захватывать a из системы для двух торцов ниже.
            reflection = g*small[j,i]/(1-small[i,i]*g)
            g = hop^2*(small[j,j]+reflection*small[i,j])
        end
        return g
    end
    l,r = tail(1,2,left),tail(2,1,right)
    # (I - C G_торцов)⁻¹ C, в том числе при нулевом контакте.
    a,b = 1-l*small[1,1],-l*small[1,2]
    h,u = -r*small[2,1],1-r*small[2,2]
    den = a*u-b*h
    q = view(small,3:size(small,1),3:size(small,1))
    for j in 3:size(small,2)
        x,y = l*small[1,j],r*small[2,j]
        v,w = (u*x-b*y)/den,(a*y-h*x)/den
        for i in 3:size(small,1)
            small[i,j] += small[i,1]*v+small[i,2]*w
        end
    end
    return q
end

# Граница нормы обратной матрицы при t на конце интервала. Для полной
# матрицы I⊗B + P C Pᵀ используем R = inv(B), S = R P₀ и T = P₀ᵀ R.
# P₀ выбирает два торца периода, P — торцы всех периодов. Выражение
# I⊗R − (I⊗S) X (I⊗T) проверяем с учётом невязок обоих решений.
function _annular_thermal_endpoint(c,M,d,t)
    (;periods,left,right,hop) = c
    B = _annular_block!(similar(M),M,t,d)
    R = inv(B)
    S,T = R[:,[1,end]],R[[1,end],:]
    C = zeros(ComplexF64,2periods,2periods)
    C[1,1],C[end,end] = -left,-right
    for i in 2:2:2periods-2
        C[i,i+1] = C[i+1,i] = -hop
    end
    F = I+C*kron(Matrix(I,periods,periods),T[:,[1,end]])
    X = F\C
    delta = norm(B*R-I)*(1+norm(X)*norm(T))+norm(F*X-C)*norm(T)
    delta<.1 || throw(ArgumentError("не подтверждена резольвента на грани кольца"))
    return (norm(R)+norm(S)*norm(X)*norm(T))/(1-delta)
end

function _annular_thermal_order(scale,ρ,atol)
    n = 2
    err = 4scale*ρ^(-3)/(ρ-1)
    while err>atol
        n += 1
        n<=128 || throw(ArgumentError("недостаточный порядок тепловой квадратуры"))
        err /= ρ^2
    end
    return n,err
end

# Среднее QᵀGQ либо весь центральный блок G для профиля заряда.
# Даже для полного блока S задана в раме Q. Оставляем проверку её
# пассивности в этой раме, без нулевых мод ортогонального дополнения.
# Если на вещественной оси есть полюсы, интегрируем
# предел +i0 по контуру в нижней полуплоскости t. Сопряжённых функций
# внутри интеграла нет. Это правило неприменимо к матрицам G N G†.
function _annular_homogeneous(c,U,d,z,S,lo,hi;panel_atol=2.e-13,projected_only::Bool=true)
    (;frame,diagonal,links,left,right,hop,periods) = c
    m,r = size(frame)
    m>=2 && m==length(U)==length(d)==size(diagonal,1) && length(links)==m-1 &&
        r>0 && (isnothing(S) || size(S)==(r,r)) ||
        throw(DimensionMismatch("матрицы тепловой опоры"))
    0<=lo<hi && 0<panel_atol<=1.e-10 && imag(z)>=0 &&
        periods isa Int && periods>=3 && isodd(periods) &&
        all(isfinite,(lo,hi,z,left,right,hop)) && all(isreal,(left,right,hop)) &&
        all(x->eltype(x)<:Real,(U,d,links,frame,diagonal)) &&
        all(>(0),d) && all(x->all(isfinite,x),(U,d,links,frame,view(diagonal,:,1))) &&
        (isnothing(S) || all(isfinite,S)) ||
        throw(ArgumentError("неверная тепловая опора"))
    Q = frame
    err = norm(Q'*Q-I)
    err<=1.e-11 || throw(ArgumentError("нарушена ортогональность рамы"))
    q2 = 1+err
    top = isnothing(S) ? 0. : max(0.,eigmax(Hermitian((S-S')/(2im))))
    gap = imag(z)-top*q2
    gap>=0 || throw(ArgumentError("не подтверждена пассивность тепловой опоры"))
    M = Matrix{ComplexF64}(z*I-SymTridiagonal(diagonal[:,1]+U,links))
    isnothing(S) || (M .-= Q*S*Q')
    nout = projected_only ? r : m
    rhs = zeros(ComplexF64,m,nout+2)
    rhs[1,1] = rhs[end,2] = 1
    if projected_only
        rhs[:,3:end] = Q
    else
        for i in 1:m
            rhs[i,i+2] = 1
        end
    end
    work = (;rhs,A=similar(M),Y=similar(rhs),small=similar(M,nout+2,nout+2))
    green = zeros(ComplexF64,nout,nout)
    a,b = extrema(d)
    h = hi-lo
    calls = depth = 0
    bound = 0.
    # На каждом отрезке используем точность Гаусса до степени 2n−1
    # и остаток ряда Чебышёва в эллипсе Бернштейна с параметром ρ.
    # Граница относится к квадратуре, без округления при решении систем.
    function panel(u,v,ρ,limit)
        n,e = _annular_thermal_order(q2*limit*abs(v-u)/h,ρ,panel_atol)
        bound += e
        calls += n
        rule = gauss_rule(n)
        for (x,w) in zip(rule.nodes,rule.weights)
            t = u+(v-u)*((x+1)/2)
            B = _annular_thermal_point!(work,c,M,d,t)
            green .+= (w*(v-u)/(2h)).*B
        end
    end
    if gap>=.3h*b
        ρ = exp(asinh(gap/(h*b)))
        panel(lo,hi,ρ,2/gap)
    else
        panel(lo-.5im*h,hi-.5im*h,2.,inv(gap+a*h/8))
        for t in (lo,hi)
            β = try
                _annular_thermal_endpoint(c,M,d,t)
            catch ex
                ex isa LinearAlgebra.SingularException || rethrow()
                throw(ArgumentError("полюс на грани кольца или вырожденный блок"))
            end
            y = h/2
            count = 0
            while y*b*β>.25
                count += 1
                count<=60 || throw(ArgumentError("не разрешена окрестность грани кольца"))
                u,v = t-im*y/2,t-im*y
                panel(t==lo ? u : v,t==lo ? v : u,4.,inv(gap+7a*y/32))
                y /= 2
            end
            depth = max(count,depth)
            u,v = t,t-im*y
            panel(t==lo ? u : v,t==lo ? v : u,3.,2β)
        end
    end
    all(isfinite,green) && isfinite(bound) && bound<=1.e-10 ||
        throw(ArgumentError("не подтверждено среднее тепловой опоры"))
    return (;green,calls,depth,bound)
end
