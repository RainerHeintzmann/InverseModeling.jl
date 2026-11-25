using Random

# a Poisson sample without the Distributions/Noise packages (inversion of the CDF)
function _poisson_sample(m)
    u = rand(); k = 0; p = exp(-m); c = p
    while u > c && k < 10_000
        k += 1; p *= m / k; c += p
    end
    return k
end

@testset "Continued losses" begin
    ε = 1e-3
    for (name, l) in (("Poisson", PoissonContinued(ε)), ("Anscombe", AnscombeContinued(3 / 8, ε)))
        @testset "$name" begin
            # finite for every model value, including ≤ 0, for bins with and without counts
            for y in (0.0, 1.0, 7.0), μ in (-2.0, -1e-6, 0.0, 1e-7, 5e-4, ε, 2ε, 0.3, 4.0)
                @test isfinite(l([y], [μ]))
                g = Zygote.gradient(f -> l([y], f), [μ])[1]
                @test all(isfinite, g)
                # the explicit adjoint agrees with finite differences (away from the kinks)
                abs(μ - ε) > 1e-5 && abs(μ) > 1e-5 &&
                    @test g[1] ≈ central_fdm(5, 1; max_range=1e-7)(m -> l([y], [m]), μ) rtol=1e-3 atol=1e-6
            end
            # value and slope continuous at the threshold ε
            for y in (0.0, 1.0, 7.0)
                @test l([y], [ε - 1e-9]) ≈ l([y], [ε + 1e-9]) rtol=1e-6 atol=1e-7
            end
        end
    end
    # exact Poisson deviance above ε: zero at μ = y, and μ for zero counts
    @test loss_poisson_cont([3.0], [3.0]) ≈ 0 atol=1e-12
    @test loss_poisson_cont([0.0], [0.25]) ≈ 0.25
    @test poisson_deviance([3.0 0.0], [3.0 0.25]; dims=2)[1] ≈ 0.5
    # bounded below for zero counts (the continuation pulls a negative model back)
    @test loss_poisson_cont([0.0], [-1.0]) > loss_poisson_cont([0.0], [-1e-4])
    # background argument and Float32
    @test loss_poisson_cont(Float32[2, 0], Float32[1, 1], 1f0) isa Float32
end

@testset "Bounded parameters and VMLMB" begin
    # bounded least squares with an active bound: x = argmin ‖A x - y‖² with x ≥ 0
    A = Float32[2 0 0; 0 2 0; 0 0 2]
    x_unc = Float32[1.0, -0.5, 0.25]
    y = A * x_unc
    fwd_model(g) = A * g(:x)
    start_val = (x=NonNeg(fill(0.5f0, 3)), c=Fixed(1f0))
    fit_params, _, _, _, _ = create_forward(fwd_model, start_val)
    lo, hi = get_bounds(start_val, fit_params)
    @test all(lo.x .== 0) && all(isinf, hi.x)
    res, trace = optimize_model(start_val, fwd_model, y, loss_gaussian; optimizer=VMLMB(), iterations=50)
    @test res.x ≈ Float32[1.0, 0.0, 0.25] atol=1e-4
    @test trace[end] <= trace[1]
    # a start value outside the bounds is clamped
    @test create_forward(fwd_model, (x=NonNeg(Float32[-1, 2, 3]),))[1].x == Float32[0, 2, 3]
    # scalar and array bounds on a ComponentVector, callback stops the run
    lf(p) = sum(abs2, p.a .- 3) + abs2(p.b + 2)
    start = ComponentArray(a=zeros(4), b=0.0)
    lower = ComponentArray(a=fill(-Inf, 4), b=-1.0)
    upper = ComponentArray(a=[Inf, 1.0, Inf, 2.0], b=Inf)
    r = InverseModeling.optimize_model(lf, start; optimizer=VMLMB(), lower=lower, upper=upper, iterations=100)
    @test r.minimizer.a ≈ [3, 1, 3, 2] atol=1e-6
    @test r.minimizer.b ≈ -1 atol=1e-8
    n = Ref(0)
    r2 = InverseModeling.optimize_model(lf, start; optimizer=VMLMB(), iterations=100,
                                        callback=s -> (n[] = s.iteration; s.iteration >= 2))
    @test r2.stopped && n[] == 2

    # two-exponential Poisson decay with many zero-count bins: non-negative amplitudes by bounds
    Random.seed!(7)
    t = Float32.(0:63)
    model(g) = sum(g(:a)' .* exp.(-t ./ g(:τ)'), dims=2)[:, 1] .+ g(:off)
    truth = (a=Float32[3, 0], τ=Float32[4, 20], off=0.02f0)
    μ = model(k -> truth[k])
    data = Float32.(_poisson_sample.(μ))
    s = (a=NonNeg(Float32[1, 1]), τ=Fixed(Float32[4, 20]), off=NonNeg(0.1f0))
    res2, _ = optimize_model(s, model, data, loss_poisson_cont; optimizer=VMLMB(), iterations=200)
    @test all(res2.a .>= 0) && res2.off >= 0
    @test isapprox(res2.a[1], 3; rtol=0.5)
end
