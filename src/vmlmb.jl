# Bound-constrained L-BFGS (VMLMB: variable metric, limited memory, bounds; Thiébaut,
# Proc. SPIE 4847, 2002), ported from DeconvOptim. Pure array code (broadcasts, `dot`,
# `maximum`): runs on CPU and GPU arrays and on ComponentArrays, keeps the element type of the
# variables; scalars in Float64.

export VMLMB, VMLMBResult, vmlmb_minimize, vmlmb_optimizer

"""
    VMLMB(; m=10, gtol=1e-8, ftol=0, c1=1e-4, max_backtracks=20, scaling=true, scale_floor=0.01)

Bound-constrained limited-memory BFGS. Use it as `optimizer=VMLMB()` in [`optimize_model`](@ref):
the bounds come from the [`Bounded`](@ref)/[`NonNeg`](@ref) parameters (see [`get_bounds`](@ref)),
or `lower`/`upper` keywords in the low-level `optimize_model(loss_fct, start; ...)`.

Each iteration computes the L-BFGS direction on the *free* variables (all but those on a bound
with the gradient pushing outwards), steps along the projected path
`clamp.(x .+ α d, lower, upper)` with Armijo backtracking (plus an approximate Wolfe test that is
robust to the rounding error of large sums), and updates the curvature memory with the free part
of the gradient change. Without a usable direction it restarts from projected steepest descent.

# Arguments
- `m=10`: number of stored correction pairs (two arrays of the size of the variables each).
- `gtol=1e-8`: stop when the largest projected gradient component is below `gtol`.
- `ftol=0`: stop when the relative decrease of the objective in one iteration is below `ftol`.
- `c1=1e-4`: Armijo constant; `max_backtracks=20` trial steps per iteration.
- `scaling=true`: diagonal scaling by the distance to the nearest bound (a Richardson-Lucy-like
  metric), used only if all lower or all upper bounds are finite.
"""
Base.@kwdef struct VMLMB
    m::Int = 10
    gtol::Float64 = 1e-8
    ftol::Float64 = 0.0
    c1::Float64 = 1e-4
    max_backtracks::Int = 20
    scaling::Bool = true
    scale_floor::Float64 = 0.01
end

"""
    VMLMBResult

Result of [`VMLMB`](@ref): fields `minimizer`, `minimum` (objective), `iterations`, `f_calls`
(objective + gradient evaluations), `converged` (`gtol`/`ftol` reached or no descent left),
`stopped` (by the callback) and `history` (objective after each iteration, `history[1]`: initial).
`Optim.minimizer`, `Optim.minimum`, `Optim.iterations` and `Optim.converged` work on it.
"""
struct VMLMBResult{A}
    minimizer::A
    minimum::Float64
    iterations::Int
    f_calls::Int
    converged::Bool
    stopped::Bool
    history::Vector{Float64}
end

Optim.minimizer(r::VMLMBResult) = r.minimizer
Optim.minimum(r::VMLMBResult) = r.minimum
Optim.iterations(r::VMLMBResult) = r.iterations
Optim.converged(r::VMLMBResult) = r.converged

# a bound in the element type of the variables (numbers) or as given (arrays)
_bound(b::Real, ::Type{T}) where {T} = T(b)
_bound(b::AbstractArray, ::Type{T}) where {T} = b

# free variables: 1, variables held by a bound (on it, gradient pointing outwards): 0
function _vmlmb_freemask!(w, x, g, lo, hi)
    T = eltype(w)
    w .= ifelse.(((x .<= lo) .& (g .> 0)) .| ((x .>= hi) .& (g .< 0)), zero(T), one(T))
end

# L-BFGS two-loop recursion on the free variables: d = -W H W g (memory oldest first)
function _vmlmb_direction!(d, g, w, S, Y, ρ, a, γ, D)
    T = eltype(d)
    d .= w .* g
    k = length(S)
    for i in k:-1:1
        a[i] = ρ[i] * Float64(dot(S[i], d))
        d .-= T(a[i]) .* Y[i]
    end
    # initial inverse Hessian H₀ = γ D (D: diagonal scaling or 1)
    if D === nothing
        k > 0 && (d .*= T(γ))
    else
        d .*= T(k > 0 ? γ : 1.0) .* D
    end
    for i in 1:k
        b = ρ[i] * Float64(dot(Y[i], d))
        d .+= T(a[i] - b) .* S[i]
    end
    d .= .-w .* d
    return d
end

"""
    vmlmb_minimize(fg, x0, opt::VMLMB; lower=0, upper=Inf, iterations=100, callback=nothing)

Minimizes `f` subject to `lower ≤ x ≤ upper` (numbers or arrays of the size of `x0`), starting
from `clamp.(x0, lower, upper)`. `fg(G, x)` returns `f(x)` and writes the gradient into `G`.
Returns a [`VMLMBResult`](@ref).
"""
function vmlmb_minimize(fg, x0::AbstractArray, opt::VMLMB; lower=0, upper=Inf,
                        iterations=100, callback=nothing)
    T = eltype(x0)
    lo = _bound(lower, T)
    hi = _bound(upper, T)
    m = max(opt.m, 1)
    x = clamp.(x0, lo, hi)
    g, xn, gn, d, s, w = (similar(x) for _ in 1:6)
    S = typeof(x)[]; Y = typeof(x)[]; ρ = Float64[]   # correction pairs, oldest first
    a = zeros(Float64, m)
    γ = 1.0
    ε_f = 64 * eps(T)   # relative rounding error allowed in f by the approximate Wolfe test
    # diagonal scaling D = distance to the nearest bound + floor (≈ x for x ≥ 0), the metric of
    # Richardson-Lucy / scaled gradient projection; only with finite bounds on at least one side
    D = (opt.scaling && (all(isfinite, lo) || all(isfinite, hi))) ? similar(x) : nothing
    function update_D!()
        D === nothing && return
        D .= min.(x .- lo, hi .- x)
        D .+= T(opt.scale_floor * Float64(sum(D)) / length(D))
    end
    update_D!()

    f = Float64(fg(g, x))
    fcalls = 1
    history = [f]
    _vmlmb_freemask!(w, x, g, lo, hi)
    pg_norm() = (d .= w .* g; Float64(maximum(abs, d)))
    pgn = pg_norm()
    converged = pgn <= opt.gtol
    stopped = callback !== nothing &&
              callback((iteration=0, x=x, f_x=f, g_x=g, g_norm=pgn, dx=0.0)) === true
    it = 0
    while !converged && !stopped && it < iterations
        it += 1
        _vmlmb_direction!(d, g, w, S, Y, ρ, a, γ, D)
        dg = Float64(dot(d, g))
        if !(dg < 0)   # no descent direction (or NaN): projected steepest descent, forget the memory
            empty!(S); empty!(Y); empty!(ρ)
            D === nothing ? (d .= .-w .* g) : (d .= .-w .* D .* g)
            dg = Float64(dot(d, g))
            dg < 0 || (converged = true; break)
        end
        # first step without curvature information: with the scaling α = 1 (for the Poisson
        # loss a Richardson-Lucy step; projection keeps it feasible), else at most the largest |x|
        α = if isempty(S) && D === nothing
            dmax = Float64(maximum(abs, d)); xmax = Float64(maximum(abs, x))
            min(1.0, (xmax > 0 ? xmax : 1.0) / dmax)
        else
            1.0
        end
        accepted = false
        fn = f
        for _ in 1:opt.max_backtracks
            xn .= clamp.(x .+ T(α) .* d, lo, hi)
            fn = Float64(fg(gn, xn))
            fcalls += 1
            s .= xn .- x
            gs = Float64(dot(g, s))    # directional derivative along the projected step
            if isfinite(fn) && gs < 0 && fn <= f + opt.c1 * gs
                accepted = true
                break
            end
            # Near the minimum the decrease drops below the rounding error of f (a sum over all
            # pixels, in Float32), so the Armijo test fails on noise. Approximate Wolfe condition
            # (Hager & Zhang 2005): accept if f did not rise beyond that error and the slope
            # along the step, which stays accurate, fell from gs into [σ gs, (1 - 2δ) |gs|].
            if isfinite(fn) && gs < 0 && fn <= f + ε_f * abs(f)
                gns = Float64(dot(gn, s))
                if 0.9 * gs <= gns <= -0.8 * gs
                    accepted = true
                    break
                end
            end
            if isfinite(fn) && gs < 0
                # minimum of the quadratic through f, slope gs/α at 0 and fn at α
                den = 2 * (fn - f - gs)
                α = clamp(den > 0 ? -gs * α / den : 0.5α, 0.1α, 0.5α)
            else
                α *= isfinite(fn) ? 0.5 : 0.1
            end
        end
        if !accepted
            # no decrease along this direction: retry with steepest descent, or give up
            isempty(S) && (converged = true; break)
            empty!(S); empty!(Y); empty!(ρ)
            continue
        end
        # curvature pair on the free variables (s is zero for the variables that stay on a bound)
        d .= w .* (gn .- g)
        sy = Float64(dot(s, d))
        yy = Float64(dot(d, d))
        if sy > eps(T) * yy && yy > 0
            if length(S) == m
                sb = popfirst!(S); yb = popfirst!(Y); popfirst!(ρ)
            else
                sb = similar(x); yb = similar(x)
            end
            sb .= s; yb .= d
            push!(S, sb); push!(Y, yb); push!(ρ, 1 / sy)
            if D === nothing
                γ = sy / yy
            else
                s .= D .* d
                γ = sy / Float64(dot(d, s))
            end
        end
        df = f - fn
        x, xn = xn, x
        g, gn = gn, g
        f = fn
        push!(history, f)
        _vmlmb_freemask!(w, x, g, lo, hi)
        update_D!()
        pgn = pg_norm()
        converged = pgn <= opt.gtol || (opt.ftol > 0 && abs(df) <= opt.ftol * abs(f))
        if callback !== nothing
            stopped = callback((iteration=it, x=x, f_x=f, g_x=g, g_norm=pgn, dx=α)) === true
        end
    end
    return VMLMBResult(x, f, it, fcalls, converged, stopped, history)
end

# value and gradient of `loss_fct` by Zygote, in the form `fg(G, x)` that `vmlmb_minimize` takes
function _zygote_fg(loss_fct)
    return function (G, x)
        val, pb = Zygote.pullback(loss_fct, x)
        G .= pb(one(eltype(x)))[1]
        return val
    end
end

"""
    vmlmb_optimizer(; lower=-Inf, upper=Inf, callback=nothing, opt=VMLMB())

A custom optimizer for the low-level [`optimize_model`](@ref)`(loss_fct, start; optimize=...)`:
runs [`vmlmb_minimize`](@ref) with the given bounds (numbers or arrays shaped like the start
values) and `iterations` from the options. `callback(state)` gets
`(iteration, x, f_x, g_x, g_norm, dx)` after every iteration and stops the run by returning `true`.
Returns a named tuple with `minimizer`, `minimum`, `iterations`, `converged`, `stopped` and
`trace` (a vector of `(value=f,)`, the initial value first), as the other custom optimizers.
"""
function vmlmb_optimizer(; lower=-Inf, upper=Inf, callback=nothing, opt=VMLMB())
    return function (od, start_vals, optimizer, optim_options, loss_fct)
        r = vmlmb_minimize(_zygote_fg(loss_fct), start_vals, opt; lower=lower, upper=upper,
                           iterations=optim_options.iterations, callback=callback)
        return (minimizer=r.minimizer, minimum=r.minimum, iterations=r.iterations,
                converged=r.converged, stopped=r.stopped, f_calls=r.f_calls,
                trace=[(value=v,) for v in r.history])
    end
end
