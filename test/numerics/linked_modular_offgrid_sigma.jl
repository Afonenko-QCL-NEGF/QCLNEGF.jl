module LinkedModularOffgridSigmaTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

const TOL = 2.e-12 # Тот же допуск, что в linked_modular_sigma.jl.
phase(r,s) = (r-(s+1)÷2)/s

# Прямой интеграл Γ(ε) dε / (2π(E+i0−ε)) на реальных гранях в E₀.
# Шаг исходной оси 15/64 даёт точно представимые грани при s=3 и 5.
# Скачок следует из ветви комплексного логарифма. Таблица лагов Solver,
# БПФ и отдельное добавление −iΓ/2 здесь не используются.
@views function integral(n,p,s,pad)
    nz,_,ne,nk = size(n)
    left,h = -13/32,15/(64s)
    edges = [left+j*h for j in 0:ne]
    Γ = n+p
    result = zeros(ComplexF64,nz,nz,ne+2s*pad,nk)
    for row in axes(result,3)
        E = left+(row-pad*s-.5)*h
        primitive(t) = log(complex(E-t,0.))/(2π)
        for j in 1:ne
            c = primitive(edges[j])-primitive(edges[j+1])
            result[:,:,row,:] .+= c.*Γ[:,:,j,:]
        end
    end
    return result
end

function sources(s)
    n = zeros(ComplexF64,2,2,5,2)
    p = similar(n)
    for k in 1:2,e in 1:5
        u = [1+.125im*k,.25*e-.125im]
        v = [.125*k+.25im,1-.0625im*e]
        n[:,:,e,k] .= .25I+(u*u')/8
        p[:,:,e,k] .= .5I+(v*v')/4
    end
    fine(x) = repeat(x;inner=(1,1,s,1))
    a,b = fine(n),fine(p)
    # Меняем заполнения между подцентрами при неизменной Γ.
    for j in axes(a,3)
        δ = (mod1(j,s)-(s+1)÷2)/64
        a[1,1,j,:] .+= δ
        b[1,1,j,:] .-= δ
    end
    @test a+b==fine(n+p)
    return n,p,a,b
end

# Три центра исходного класса 1,3,5 с двумя внешними периодами справа
# и слева. Для обоих знаков поля перенос на 2s сохраняет подфазу r.
# На внешних периодах дисперсия доходит до самых дальних строк pad*s.
function check_classes(n,p,S,ref,s,k)
    space = (;periods=7,offsets=-3:3)
    for shift in (-2s,2s),r in 1:s
        line = (;nz=2,N=5s,shift,margin=0)
        origin = 2s+r
        A,B,C = LT._modular_class_sources(line,space,origin,k,S,n,p,4s)
        ids = origin .+ shift .* space.offsets
        @test A≈ref[:,:,ids .+ 4s,k] rtol=TOL
        @test B[:,:,3:5]==n[:,:,ids[3:5],k] && C[:,:,3:5]==p[:,:,ids[3:5],k]
        @test all(j->iszero(B[:,:,j]) && iszero(C[:,:,j]) &&
            ishermitian(A[:,:,j]) && !iszero(A[:,:,j]),(1,2,6,7))
    end
end

@testset "Общая причинная дисперсия всех подцентров, s=$s, pad=$pad" for s in (3,5),pad in (0,4)
    n,p,a,b = sources(s)
    base = LT._modular_sigma(a,b;pad=pad*s)
    @test size(base)==(2,2,(5+2pad)*s,2)
    @test base≈integral(a,b,s,pad) rtol=TOL
    for r in 1:s
        fixed = LT._modular_sigma(n,p;pad,phase=phase(r,s))
        @test base[:,:,r:s:end,:]≈fixed rtol=TOL
    end

    # Перенос ширины между крайними подцентрами сохраняет среднюю Γ
    # и обе инжекции в центре. Дисперсия в центре всё равно меняется.
    D = [1 .25+.25im;.25-.25im .5]/8
    moved_n,moved_p = copy(a),copy(b)
    moved_n[:,:,2s+1,1] .+= D
    moved_p[:,:,3s,1] .-= D
    total(x,y) = sum((x+y)[:,:,2s+1:3s,1];dims=3)
    @test total(moved_n,moved_p)==total(a,b)
    moved = LT._modular_sigma(moved_n,moved_p;pad=pad*s)
    @test moved≈integral(moved_n,moved_p,s,pad) rtol=TOL
    centre = (pad+2)*s+(s+1)÷2
    @test moved[:,:,centre,1]-base[:,:,centre,1]≈(log(s/(s-2))/π).*D rtol=TOL

    # Первый либо последний подцентр третьей ячейки. Один сосед
    # принадлежит другой исходной ячейке. Меняем n и p по отдельности.
    for (j,k) in ((2s+1,1),(3s,2))
        x,y = copy(a),copy(b)
        source = k==1 ? x : y
        source[:,:,j,k] .+= D
        S = LT._modular_sigma(x,y;pad=pad*s)
        ref = integral(x,y,s,pad)
        @test S≈ref rtol=TOL
        @test S[:,:,:,3-k]≈base[:,:,:,3-k] rtol=TOL
        row = j+pad*s
        response(d) = S[:,:,row+d,k]-base[:,:,row+d,k]
        @test response(0)≈-.5im.*D rtol=TOL
        @test response(1)≈(log(3)/(2π)).*D rtol=TOL
        @test response(-1)≈(-log(3)/(2π)).*D rtol=TOL
        if pad>0
            check_classes(x,y,S,ref,s,k)
            for edge in (1,size(S,3))
                d = edge-row
                @test response(d)≈(log((d+.5)/(d-.5))/(2π)).*D rtol=TOL
            end
        end

        # Отдельная свёртка каждой фазы получает правильный локальный
        # скачок, но теряет изменение дисперсии от других подъячеек.
        for r in 1:s
            nr,pr = x[:,:,r:s:end,:],y[:,:,r:s:end,:]
            isolated = LT._modular_sigma(nr,pr;pad,phase=phase(r,s))
            actual = S[:,:,r:s:end,k]
            for e in 1:5
                Γ = nr[:,:,e,k]+pr[:,:,e,k]
                for A in (actual[:,:,pad+e],isolated[:,:,pad+e,k])
                    @test im*(A-A')≈Γ rtol=TOL
                end
            end
            @test norm(actual-isolated[:,:,:,k])>1.e-5*norm(actual)
            if r!=mod1(j,s)
                @test isolated[:,:,:,k]≈base[:,:,r:s:end,k] rtol=TOL
            end
        end
    end
end
end
