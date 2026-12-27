module LinkedModularCellCandidatesTests
include("../support/common.jl")
import QCLNEGF.LinkedTransport as LT

function arc(nz=1,ne=1,nk=1)
    mass = zeros(ComplexF64,nz,nz,ne,nk)
    return (;mass,m1=zero(mass),m2=zero(mass),edge=zeros(ne,nk),edge_height=2.0^-30)
end

function atom!(a,t,v=ComplexF64[1.];e=1,k=1)
    w = v*v'
    a.mass[:,:,e,k] .+= w
    a.m1[:,:,e,k] .+= t.*w
    a.m2[:,:,e,k] .+= t^2 .* w
    return a
end

function predict(high,low=high;scale=1.,step=1.)
    nz,_,ne,nk = size(high.mass)
    q = (;op=(;nz,ne,nk,step))
    return LT._modular_cell_candidates(q,(;low,high,guard=(;scale,)))
end

@testset "Полные матричные моменты и общие фазы" begin
    # Неортогональные комплексные профили. Диагонали отдельно дают
    # ложное положение первой линии. Изменяем только второе кольцо.
    a = arc(2,3,2)
    atom!(a,-.5,[1.,0.];e=2,k=2)
    atom!(a,.625,[.5im,1.];e=2,k=2)
    r = predict(a;scale=2.)
    @test r==predict(a;scale=2.)
    s,c = r.summary,r.candidates
    @test s.cells==6 && s.status==0 && s.invalid==s.ambiguous==s.edge==0
    @test s.count==s.retained==2 && iszero(s.dropped)
    @test s.top==c && s.score_max==c[1].score
    @test all(x->x.kind===:line && x.e==x.k==2 && 0<x.spread<=.5,c)
    @test [x.phase for x in c]≈[.3125,-.25] atol=1.e-13
    @test [x.score for x in c]≈[.625*1.25/2,.5/2] atol=1.e-13
    @test s.score_sum≈sum(x->x.score,c)
    panels = LT._modular_cell_panels(c;max_nodes=127)
    @test sort(panels.chosen)==[1,2] && !panels.coverage_verified
    # Тот же массив на следующей сборке. Изменение M₁,M₂ с
    # сохранением M₀ должно сдвинуть список без скрытой истории.
    a.m1 .*= -1
    shifted = predict(a;scale=2.)
    @test [x.phase for x in shifted.candidates]≈[-.3125,.25] atol=1.e-13
    @test c==s.top

    b = atom!(arc(3),.25,[1.,0.,0.])
    atom!(b,.25+64eps(Float64),[0.,2.,0.])
    atom!(b,-.75,[0.,0.,2.0^-30])
    u = predict(b)
    @test u.summary.excluded_mass≈2.0^-60
    @test only(u.candidates).phase≈.125 atol=128eps(Float64)
    @test only(u.candidates).score≈5*(1-3*.25^2)/2 atol=1.e-12
end

@testset "Одинаковый профиль, разброс и фон" begin
    # Две неразделимые линии. Вторая пара смещается к правой грани.
    for (μ,v) in ((0.,.25),(.875,.0625))
        a = arc()
        a.mass[1],a.m1[1],a.m2[1] = 1.,μ,μ^2+v
        r = predict(a)
        @test r.summary.ambiguous==1 && r.summary.status==2
        centre = only(filter(x->x.kind===:line,r.candidates))
        pair = filter(x->x.kind===:split,r.candidates)
        @test (centre.phase,centre.spread)==(μ/2,sqrt(v)/2)
        @test length(pair)==2 && all(c->-.5<c.phase<.5 && c.score>0,pair)
        for (j,m) in enumerate((1.,μ,μ^2+v))
            @test sum(c->c.score*(2c.phase)^(j-1),pair)≈centre.score*m atol=1.e-14
        end
    end
    a = arc()
    @test isempty(predict(a).candidates)
    a.mass[1],a.m2[1] = 1.,1/3
    @test isempty(predict(a).candidates)
    @test predict(a).summary.ambiguous==1
end

# Самостоятельная верхняя дуга для Gᴿ=1/(E−0.625+iΓ/2) на [0,1].
# Контроль положения известен аналитически, φ=0.125 при Γ=0.
function pole_arc(Γ,order)
    a = arc()
    rule = LT.gauss_rule(order)
    height = 0.
    for (i,(x,b)) in enumerate(zip(rule.nodes,rule.weights))
        u,w = LT._modular_cell_guard_arc(x,b,1.)
        i==1 && (height=imag(u))
        for (z,v) in ((u,w),(1-conj(u),conj(w)))
            G = inv(z-.625+.5im*Γ)
            a.mass[1] -= 2imag(v*G)
            a.m1[1] -= 2imag(v*G*(2z-1))
            a.m2[1] -= 2imag(v*G*(2z-1)^2)
            i==1 && (a.edge[1]-=height*imag(G))
        end
    end
    return (;a...,edge_height=height)
end

@testset "Нулевая и малая ширина, расхождение дуг" begin
    for Γ in (0.,2.0^-72)
        high,low = pole_arc(Γ,64),pole_arc(Γ,32)
        p = predict(high,low)
        @test p.summary.invalid==0
        line = only(p.candidates)
        @test line.phase≈.125 atol=1.e-10
        @test 0<line.spread<.01
        low.mass[1] += .001
        changed = predict(high,low)
        @test changed.summary.arc_difference≈.001 atol=1.e-9
        @test (changed.summary.status & 16)==16
        @test only(changed.candidates).spread>line.spread
    end
end

@testset "Краевая масса и недопустимые матрицы" begin
    a = arc(1,2,1)
    a.mass .= a.m2 .= .5
    a.m1[1],a.m1[2] = .5,-.5
    a.edge .= 1.
    r = predict(a;step=.25)
    @test r.summary.status==4 && r.summary.edge==2
    h = a.edge_height/.25
    for e in 1:2
        c = filter(x->x.e==e && x.kind===:edge,r.candidates)
        @test [x.phase for x in c]==[-.5+h,.5-h]
        @test all(x->x.spread==h,c)
    end
    for (m0,m1,m2) in ((-1.,0.,0.),(1.,.75,.25),(1.,0.,1.1))
        b = arc()
        b.mass[1],b.m1[1],b.m2[1] = m0,m1,m2
        u = predict(b)
        @test isempty(u.candidates) && u.summary.status==u.summary.invalid==1
    end
    b = arc(2)
    b.mass[:,:,1,1] .= [1. 0.;0. 1.]
    b.m1[:,:,1,1] .= [0. .75im;-.75im 0.]
    b.m2[:,:,1,1] .= [0.25 0.;0. .25]
    @test predict(b).summary.invalid==1
    b.m1[2,1,1,1] = .75im
    b.edge[1] = 1.
    u = predict(b)
    @test u.summary.status==5 && length(u.candidates)==2
    @test all(x->x.kind===:edge,u.candidates)
    b.m2[1] = NaN
    @test_throws ArgumentError predict(b)
    @test_throws DimensionMismatch predict(arc(),arc(2))
    @test_throws ArgumentError predict(arc();scale=0.)
    @test_throws ArgumentError predict(arc();step=Inf)
end

@testset "Ёмкость, равные оценки и детерминированная отсечка" begin
    plan = LT.linked_modular_cell_candidates_plan
    @test plan(2,3,4).capacity==96
    p = plan(11,3585,4)
    @test p.capacity==4096 && p.extra_bytes>plan(2,3,4).extra_bytes
    @test_throws ArgumentError plan(0,1,1)
    @test_throws ArgumentError plan(typemax(Int),1,1)
    @test_throws ArgumentError plan(2,typemax(Int),typemax(Int))
    # 8195 отметок. Предварительная отсечка происходит до последней
    # ячейки. Её краевая пара сильнее ранее отобранных отметок.
    a = arc(1,1639,1)
    a.mass .= 1.
    a.m2 .= .25
    a.edge .= 1.
    a.edge[end] = 2.
    r = predict(a)
    s,c = r.summary,r.candidates
    @test s.count==8195 && s.retained==length(c)==4096 && s.dropped==4099
    @test s.status==2+4+8 && s.top==c[1:8]
    @test [x.e for x in s.top]==[1639,1639,1,2,3,4,5,6]
    @test issorted(c;by=x->(-x.score,x.phase,x.spread,x.e,x.k,x.kind))
    @test s.score_sum>sum(x->x.score,c)
end
end
