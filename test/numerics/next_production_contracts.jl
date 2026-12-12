module NextProductionContracts
include("../support/common.jl")
include("../support/native_physics_fixture.jl")

@testset "Conservative phonon and field shifts in the direct constructor" begin
    fixture=native_physics_fixture(;energy_nodes=65)
    (;physical,numerical,scales,scattering)=fixture.problem
    algorithms=AlgorithmOptions(energy_shift=:conservative_pair)
    options=ProductionOptions(;algorithms,worker_count=1)
    direct=build_problem_production(;physical,numerical,scattering,scales,
        production_options=options,validate_static=false).problem
    ref=retarget_problem(fixture.problem;energy_shift=:conservative_pair)
    @test direct.energy_shift_discretization==:finite_volume_piecewise_constant
    for field in (:W₊ᴱᵖ,:W₋ᴱᵖ,:W₊ᴸᴼ,:W₋ᴸᴼ)
        @test getproperty(direct,field) ≈ getproperty(ref,field)
    end
    @test build_production_cache(direct;options) !== nothing
end

@testset "Optical mask has no concurrent packed writes" begin
    f=native_physics_fixture(;energy_nodes=65)
    for count in (63,64,65)
        energies=range(0.1,100.;length=count).*u"meV"
        calc(threads)=bare_bubble_optical_response(f.problem,f.scba.green,energies;
            threaded=threads,edge_tolerance=0.999)
        serial=calc(false)
        @test any(serial.trusted) && !all(serial.trusted)
        parallel=calc(true)
        @test parallel.trusted==serial.trusted
        @test parallel.gain==serial.gain
        @test peak_gain(parallel).index==peak_gain(serial).index
    end
end
end
