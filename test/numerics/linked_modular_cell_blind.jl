module LinkedModularCellBlindTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

# Малый электронный оператор. ΔE=1, ячейки [-1,0] и [0,1].
# Второй узел даёт широкое направление вне резонанса. Связи
# строго отрицательны. Рассеяние и самосогласование здесь не нужны.
function edge_problem(shift,delta,gamma)
    hop = -2.0^(-130)
    widths,centres = [.5,.5],[.25,.75]
    spatial = (;widths,centres)
    nodes,weights = [0.,1.],[.25,.75]./(4π)
    slope = fill(2.0^(-100),2)
    base = [delta-shift*(.5-centres[1]),1024.]
    radial = (;nodes,weights,base,slope,faces=[0.,.25,1.])
    diagonal = base .+ slope .* transpose(nodes.^2)
    chain = (;diagonal,links=[hop],hop,left=-hop,right=-hop,periods=3,
        x=centres,radial,spatial)
    en = [-.5,.5]
    op = LT.LinkedModularKernels(2,2,2,centres,widths,nodes,en,weights,.2,1.,1,
        (),Int[],:elastic_cutoff,:diagonal,1,1,Int[],LT._ModularTerm[])
    line = LT.linked_modular_line(chain,en,1.,shift;periods=3,backend=:band,max_bytes=2^25)
    model = LT.linked_modular_model(:E0;representation=:bdd_coordinates)
    q = (;op,line,model,dispersion=:causal,pad=abs(shift),workers=1,
        storage=(;required_bytes=2^23),max_bytes=2^26)
    n = zeros(ComplexF64,2,2,2,2)
    p = zero(n)
    n[1,1,:,:] .= gamma
    p[2,2,:,:] .= .125
    return q,(;n,p,U=zeros(2),mu=0.)
end

function real_response(q,x,rule)
    data = (;G=zero(x.n),L=zero(x.n),P=zero(x.n))
    for (phase,w) in zip(rule.nodes,rule.weights)
        s = LT.linked_modular_cell_phase(q,x,phase;balance=true)
        for key in keys(data)
            data[key] .+= w .* s[key]
        end
    end
    return data
end

@testset "Пик между вещественными узлами при Γ ранга один" begin
    q,x = edge_problem(0,.271,0.)
    ctl = LT._modular_cell_guard_pair(q,x,24)
    @test ctl.guard.weak==ctl.guard.empty_rings==0
    @test real(ctl.high.mass[1,1,2,1])>.99
    data = real_response(q,x,LT._modular_cell_fejer(5))
    @test real(data.L[1,1,2,1]+data.P[1,1,2,1])<1e-12
    measured = LT._modular_cell_mass_error(q,data,ctl.high,ctl.guard.scale)
    @test :kinetic_mass in LT._modular_cell_gates(ctl.guard,measured)
end

@testset "Согласные дуги делят узкий пик у грани пополам" begin
    gamma = 2.0^(-72)
    # На интервале delta±100γ дисперсия первой компоненты
    # γ log((1+E)/(1−E))/(2π) по модулю меньше 10⁻⁸γ. Центральный
    # G₁₁ отличается от изолированного не более чем на 12|hop|/γ²
    # по резольвентному тождеству. Член γ|G₁₁|² входит в L без знака.
    tol = 1.e-8
    ratio = 12*101*2.0^(-130)/gamma
    bound = (1-ratio)^2*(2/π)*(atan(2*(100+tol))-atan(2tol))
    @test bound>.996
    for shift in (-1,0,1), side in (-1,1)
        delta = side*2.0^(-51)
        e = side<0 ? 1 : 2
        q,x = edge_problem(shift,delta,gamma)
        ctl = LT._modular_cell_guard_pair(q,x,12)
        @test ctl.guard.weak==ctl.guard.empty_rings==0
        @test ctl.guard.guard_error<1e-5
        for rule in (ctl.low,ctl.high)
            @test all(v->abs(v-.5)<4e-6,rule.mass[1,1,:,1])
            @test bound-real(rule.mass[1,1,e,1])>.49
        end
        # Знак и обе ориентации поля. Полный пропуск на вещественной
        # оси здесь всё же должен быть виден по сумме L+P.
        for rule in (LT._modular_cell_fejer(5),LT._modular_cell_shifted(5))
            data = real_response(q,x,rule)
            measured = LT._modular_cell_mass_error(q,data,ctl.high,ctl.guard.scale)
            @test real(data.L[1,1,e,1])/(2π)<1e-12
            failures = LT._modular_cell_gates(ctl.guard,measured)
            @test !(:contour in failures)
            @test :kinetic_mass in failures && :green_mass in failures
        end
        # Уже первая точка дуги справа от грани распознаёт массу
        # на своей высоте. Нужна положительная форма −η Im G.
        g = LT.gauss_rule(24)
        u,_ = LT._modular_cell_guard_arc(first(g.nodes),first(g.weights),1.)
        s = gamma*(log(1+u)-log(u-1))/(2π)
        @test -imag(u)*imag(inv(u-delta-s))>.99
    end
end

@testset "Скалярный фильтр дуги и положительное ядро Пуассона" begin
    g = LT.gauss_rule(12)
    for t in (-3.,-1.,-.9999,-.31,0.,.51,1.,1.00001,2.)
        v = abs(1-t^2)/(1+t^2)
        mass = f = 0.
        for (x,a) in zip(g.nodes,g.weights)
            u,w = LT._modular_cell_guard_arc(x,a,2.)
            z = 2u-1
            mass -= 2imag(w/(z-t)+conj(w)/(-conj(z)-t))
            s,c = imag(z)^2,real(z)^2
            D = s+v^2*c
            alpha = 1.5a*((1+x)/2)^2
            f += alpha*(v*c-s)/D
            poisson = s*(inv(abs2(z-t))+inv(abs2(-conj(z)-t)))
            @test poisson ≈ (abs(t)<=1 ? 1+v : 1-v)*s/D atol=1e-9
        end
        if abs(t)==1
            @test mass ≈ .5 atol=1e-8
        else
            @test abs(mass-(abs(t)<1)) ≈ .5*(1-v)*abs(f) atol=1e-9
        end
    end
end

# Контрпример достаточности суммарной массы на одном физическом
# срезе. Конечный эрмитов H задан спектром и весами наблюдаемого
# вектора v. Γ=γI, n=γvv†, p=γ(I−vv†) постоянны в [-2,2].
# Измеряем центральную ячейку [-1/2,1/2]. Это тест интегрирования
# отдельного блока, без утверждения о периодическом материале.
function spectral_fixture(rules)
    gamma = BigFloat(2)^(-78)
    twopi = 2BigFloat(π)
    nodes = unique(BigFloat.(vcat((rule.nodes for rule in rules)...)))
    target = BigFloat(11)/100
    principal(e) = gamma*log((2+e)/(2-e))/twopi
    levels = [target;nodes]
    levels .-= principal.(levels)
    small = twopi*gamma/4
    weights = [1-length(nodes)*small;fill(small,length(nodes))]
    # Точная дисперсия на всём непрерывном окне. Обе ориентации
    # логарифма берутся в верхней полуплоскости.
    function resolvent(z)
        C = (log(z+2)-log(z-2))/twopi
        a = (z-gamma*C) .- levels
        g = inv.(a)
        spectator = inv(z-8-C)
        return (;g,G=sum(weights .* g),spectator,defect=maximum(abs,a .* g .- 1))
    end
    function real_rule(rule)
        L = P = G = S = moment = zero(Complex{BigFloat})
        for (phase,w) in zip(rule.nodes,rule.weights)
            d = resolvent(complex(BigFloat(phase)))
            l = gamma*abs2(d.G)
            p = gamma*sum(weights .* abs2.(d.g .- d.G))
            L += w*l
            P += w*p
            G += w*d.G
            S += w*d.spectator
            moment += 2phase*w*(l+p)/twopi
        end
        # Отдельная широкая компонента с n=p=Γ/2.
        block(a,b) = reshape(ComplexF64[a,0,0,b],2,2,1,1)
        data = (;G=block(G,S),L=block(L,-imag(S)),P=block(P,-imag(S)))
        return (;data,moment=Float64(real(moment)))
    end
    function curved(order)
        rule = LT.gauss_rule(order)
        M = S = moment = defect = zero(BigFloat)
        for (node,weight) in zip(rule.nodes,rule.weights)
            u,w = LT._modular_cell_guard_arc(node,weight,1.)
            z = Complex{BigFloat}(u)-BigFloat(.5)
            for (p,c) in ((z,w),(-conj(z),conj(w)))
                d = resolvent(p)
                M -= 2imag(c*d.G)
                S -= 2imag(c*d.spectator)
                moment -= 2imag(2p*c*d.G)
                defect = max(defect,d.defect)
            end
        end
        mass = reshape(ComplexF64[M,0,0,S],2,2,1,1)
        return (;mass,points=2order,dyson=Float64(defect),moment=Float64(moment))
    end
    # На |E−target|≤100γ разность двух значений E−ReΣ по модулю
    # не больше |E−target|. Остальные полюса отстоят более чем на
    # gap/2 и меняют амплитуду не более чем на 2(1−weights[1])/gap.
    gap = minimum(abs,nodes .- target)
    @test gap>1e-5
    R = weights[1]-202gamma*(1-weights[1])/gap
    lower = R^2*(2/π)*atan(200.)
    return (;gamma=Float64(gamma),real_rule,curved,lower)
end

@testset "Точная сумма L+P не устанавливает отдельные кинетики" begin
    setprecision(BigFloat,192) do
        rules = (LT._modular_cell_fejer(4),LT._modular_cell_fejer(5),LT._modular_cell_shifted(5))
        s = spectral_fixture(rules)
        @test s.lower>.996
        low,high = s.curved(24),s.curved(48)
        # На вход оценки передаётся только измеряемая матрица 2×2.
        space = (;nz=2,offsets=-1:1,plan=(;modes=0,))
        q = (;op=(;ne=1,nk=1,nz=2,step=1.),line=(;spaces=[space],))
        block(a,b) = reshape(ComplexF64[a,0,0,b],2,2,1,1)
        x = (;n=block(s.gamma,.5),p=block(0.,.5))
        guard = LT._modular_cell_guard_summary(q,low,high,x)
        @test guard.guard_error<1e-8 && guard.weak==0 && guard.empty_rings==0
        @test real(high.mass[1,1,1,1]) ≈ 1. atol=1e-8
        @test high.moment>.2
        for rule in rules
            (;data,moment) = s.real_rule(rule)
            measured = LT._modular_cell_mass_error(q,data,high,guard.scale)
            # Ожидаемый отрицательный контроль текущей проверки массы.
            # Это не утверждение об остальных условиях свободного шага.
            @test isempty(LT._modular_cell_gates(guard,measured))
            @test real(data.L[1,1,1,1])/(2π)<1e-10
            @test real(data.P[1,1,1,1])/(2π)>.999
            @test abs(moment)<1e-10 && abs(moment-high.moment)>.2
        end
    end
end
end
