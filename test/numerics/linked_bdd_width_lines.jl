module LinkedBDDWidthLinesTests
using LinearAlgebra, Random, Test
import QCLNEGF.LinkedTransport as LT

function sample(n)
    rng=MersenneTwister(78)
    W=zeros(ComplexF64,4,4,n)
    for j in 1:n
        B=randn(rng,ComplexF64,4,5)
        # У соседних матриц различны собственные векторы и масштабы.
        W[:,:,j].=Hermitian((B*B'+I)*(isodd(j) ? .02 : .8))
    end
    return W
end

triangle(W)=hcat([W[i,j,:] for j in axes(W,1) for i in 1:j]...)

# Прямая квадратура по носителю каждого узла. На нижней линии
# вычитаем константу на всём носителе и добавляем её интеграл PV.
function direct(W,D,F,height,shift)
    R,H,A=zero(W),zero(W),zero(W)
    rule=LT.gauss_rule(48)
    for j in axes(W,3)
        w,d,f=(X[:,:,j] for X in (W,D,F))
        function value(v)
            t=abs(v)
            return (1-t)^3*((1+3t+6t^2)*w+v*(1+3t)*d+(.5v^2)*f)
        end
        for i in axes(W,3)
            u=(i-j)+shift
            c=abs(u)<1 ? value(u) : zero(w)
            A[:,:,i].+=c
            if abs(u)<1
                R[:,:,i].+=(log((1+u)/(1-u))/(2π)).*c
            end
            for side in (-1,1),(x,t) in zip(rule.nodes,rule.weights)
                v=side*(x+1)/2
                B=value(v)
                R[:,:,i].+=(t/(4π*(u-v))).*(B.-c)
                H[:,:,i].+=(t/(4π*complex(u-v,height))).*B
            end
        end
    end
    return (;R,H,A)
end

function compare(W,source;stencil=7,limiter=:continuous,refine=false,check=false,block=3)
    r,_,n=size(W)
    height=5.75
    entries=[(i,j) for j in 1:r for i in 1:j]
    g=LT._area_lattice([(;phase=0.,weight=1.)],stencil)
    fft=LT._area_lattice_fft(g,n;block=4)
    shifts=refine ? (-.25,.25) : (0.,)
    out=Dict(δ=>(;R=zero(W),H=zero(W),A=zero(W),seen=zeros(Int,length(entries))) for δ in shifts)
    result=LT.linked_bdd_width_lines(source,height;area_stencil=stencil,limiter,refine,block,
            workers=2) do row
        (;columns,shift,width,R,H,Hji)=row
        pairs=row.entries
        pairs==entries[columns] || error("порядок столбцов")
        dest=out[shift]
        dest.seen[columns].+=1
        for (c,(i,j)) in enumerate(pairs)
            dest.R[i,j,:].=R[:,c]
            dest.R[j,i,:].=conj.(R[:,c])
            dest.H[i,j,:].=H[:,c]
            dest.H[j,i,:].=Hji[:,c]
            dest.A[i,j,:].=width[:,c]
            dest.A[j,i,:].=conj.(width[:,c])
        end
    end
    (;D,F,factors)=LT._area_derivatives(W,g;limiter)
    @test result.factors==factors
    @test any(<(1),factors)
    for δ in shifts
        z=out[δ]
        K=refine ? LT._area_shift_kernel(n,height,δ) : LT._area_lattice_kernel(g,n,height)
        full=LT._area_lattice_lines(W,g,K,fft,1;limiter)
        A=similar(W)
        LT._area_width!(A,W,D,F,δ)
        @test all(==(1),z.seen)
        @test z.A==A
        @test norm(z.R-full.R,Inf)<1e-12
        @test norm(z.H-full.H,Inf)<1e-12
        if check
            d=direct(W,D,F,height,δ)
            @test norm(z.A-d.A,Inf)<1e-12
            @test norm(z.R-d.R,Inf)<1e-10
            @test norm(z.H-d.H,Inf)<1e-11
        end
    end
end

@testset "Обе линии Коши по столбцам с общим ограничителем" begin
    W=sample(7)
    original=copy(W)
    compare(W,W;check=true)
    compare(W,triangle(W);refine=true,check=true)
    @test W==original
    V=complex.(real.(sample(11)))
    compare(V,real.(triangle(V));stencil=5,limiter=:dyadic,block=4)
    # Три ячейки из 24 исходных позиций. При двух исполнителях
    # граница работы проходит внутри второй ячейки.
    P=sample(3*24)
    compare(P,triangle(P);refine=true,block=1)
    # Строго нулевая матрица требует вырожденной ветви ограничителя.
    P[:,:,end].=0.
    compare(P,P;block=5)
end

@testset "Блочное чтение, границы участков и данные между проходами" begin
    W=sample(139)
    B=triangle(W)
    log=Tuple{Int,Int}[]
    function load!(dst,energies,columns)
        push!(log,size(dst))
        copyto!(dst,view(B,energies,columns))
    end
    source=(;rank=4,length=139,read! = load!)
    compare(W,source;refine=true,block=2)
    @test all((e<=38 && c==10) || (e==139 && c<=2) for (e,c) in log)
    @test count(==((139,2)),log)==5
    function changed!(dst,e,c)
        load!(dst,e,c)
        length(e)==139 && (dst[1]+=.001)
    end
    run(X;kwargs...)=LT.linked_bdd_width_lines(identity,X,5.75;kwargs...)
    @test_throws ArgumentError run((;source...,read! = changed!))
    @test_throws ArgumentError run((;source...,read! = (d,e,c)->nothing))
    @test_throws DimensionMismatch run(B[:,1:end-1])
    @test_throws ArgumentError run(W;block=0)
    @test_throws ArgumentError run(W;area_stencil=9)
    @test_throws ArgumentError run(W;limiter=:none)
    B[1,1]+=im
    @test_throws ArgumentError run(B)
    W[2,1,1]+=im
    @test_throws ArgumentError run(W)
    W[2,1,1]=conj(W[1,2,1])
    W[2,2,1]=-2.
    @test_throws ArgumentError run(W)
end

@testset "Память на одном кольце без выделения больших массивов" begin
    a=LT.linked_bdd_width_storage(72,1920*48)
    b=LT.linked_bdd_width_storage(72,1920*24;refine=true)
    @test a.buffers==94215744 && b.buffers==62881344
    @test a.columns==2628 && a.block==2
    @test a.input.complex_triangle==16*2628*1920*48
    @test a.input.real_triangle==b.input.complex_triangle
    @test_throws ArgumentError LT.linked_bdd_width_storage(1,typemax(Int))
end
end
