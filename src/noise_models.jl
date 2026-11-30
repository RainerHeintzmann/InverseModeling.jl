export loss_gaussian, loss_poisson, loss_anscombe, loss_poisson_pos, loss_anscombe_pos, loss_sqrt_anscombe

logmul_safe(dat, val) = ifelse.(val == zero(eltype(val)) && dat == zero(eltype(dat)), zero(eltype(val)), dat*log(val))
clip_pos(val) = max(zero(eltype(val)), val)

"""
    loss_gaussian(data, fwd, bg=0) = sum(abs2.(data.-fwd))

Calculate the Gaussian loss assuming constant variance between `data` and `fwd`, with an optional background value `bg`. Note that `bg` is here only for compatibililty reasons and has no effect.

+ Arguments
    - `data`: The observed data.
    - `fwd`: The forward model prediction.
    - `bg`: is ignored
"""
loss_gaussian(data, fwd, bg=0) = sum(abs2.(data.-fwd))

"""
    loss_poisson(data, fwd, bg=eltype(data)(0)) = sum((fwd.+bg) .- logmul_safe.(data.+bg,fwd.+bg))

Calculate the Poisson loss between `data` and `fwd`, with an optional background value `bg` to avoid numerical issues.
The background value is added to both `data` and `fwd` before the calculation.
+ Arguments
    - `data`: The observed data.
    - `fwd`: The forward model prediction.
    - `bg`: A background value to avoid numerical issues, defaulting to zero.
"""
loss_poisson(data, fwd, bg=eltype(data)(0)) = sum((fwd.+bg) .- logmul_safe.(data.+bg,fwd.+bg))

"""
    loss_poisson_pos(data, fwd, bg=eltype(data)(0.01)) = sum(clip_pos.(fwd) .- logmul_safe.(clip_pos.(data), clip_pos.(fwd)))   

Calculate the Poisson loss between `data` and `fwd`, ensuring that both are non-negative by clipping them to zero before the calculation.
The background value `bg` is added to both `data` and `fwd` before the calculation to avoid numerical issues.
+ Arguments
    - `data`: The observed data.
    - `fwd`: The forward model prediction.
    - `bg`: A background value to avoid numerical issues, defaulting to 0.01.
"""
loss_poisson_pos(data, fwd, bg=eltype(data)(0.01)) = sum(clip_pos.(fwd).+bg .- logmul_safe.(clip_pos.(data).+bg, clip_pos.(fwd).+bg))

"""
    loss_anscombe(data, fwd, bg=eltype(data)(0)) = sum(abs2.(sqrt.(data.+bg) .- sqrt.(fwd.+bg)))

Calculate the Anscombe loss between `data` and `fwd`, with an optional background value `bg` to avoid numerical issues.
+ Arguments
    - `data`: The observed data.
    - `fwd`: The forward model prediction.
    - `bg`: A background value to avoid numerical issues, defaulting to zero.
"""
loss_anscombe(data, fwd, bg=eltype(data)(0)) = sum(abs2.(sqrt.(data.+bg) .- sqrt.(fwd.+bg)))

"""
    loss_sqrt_anscombe(data, fwd, bg=eltype(data)(0)) = sum(abs2.(sqrt.(data.+bg) .- sqrt.(fwd.+bg)))

Calculate the Squareroot of the Anscombe loss between `data` and `fwd`, with an optional background value `bg` to avoid numerical issues.
The squareroot was investigated by R. Koch indicating potential speed advances
+ Arguments
    - `data`: The observed data.
    - `fwd`: The forward model prediction.
    - `bg`: A background value to avoid numerical issues, defaulting to zero.
"""
loss_sqrt_anscombe(data, fwd, bg=eltype(data)(0)) = sqrt(sum(abs2.(sqrt.(data.+bg) .- sqrt.(fwd.+bg))))

"""
    loss_anscombe_pos(data, fwd, bg=eltype(data)(0.01)) = sum(abs2.(sqrt.(clip_pos.(data).+bg) .- sqrt.(clip_pos.(fwd).+bg)))

Calculate the Anscombe loss between `data` and `fwd`, ensuring that both are non-negative by clipping them to zero before the calculation.
The background value `bg` is added to both `data` and `fwd` before the calculation to avoid numerical issues.
+ Arguments
    - `data`: The observed data.
    - `fwd`: The forward model prediction.
    - `bg`: A background value to avoid numerical issues, defaulting to 0.01.
"""
loss_anscombe_pos(data, fwd, bg=eltype(data)(0.01)) = sum(abs2.(sqrt.(clip_pos.(data).+bg) .- sqrt.(clip_pos.(fwd).+bg)))


# ---------------------------------------------------------------------------------------------
# Losses that stay well defined when the model approaches (or crosses) zero counts.
#
# The plain Poisson / Anscombe losses are undefined for a model μ ≤ 0 (log, √) and their
# gradient diverges for μ → 0 at bins with counts; the `_pos` variants clip at zero instead, so
# the gradient vanishes there (a dead zone in which a parameter can get stuck). The continued
# losses below are exact for μ above a small threshold `ε` and continue the loss below `ε` by
# its second-order Taylor polynomial at `ε` (value, slope and curvature match), so the loss is
# finite, C¹ and convex for every real μ. For bins without counts (y = 0) the Poisson loss is
# the linear function μ; it is continued below zero by μ + μ²/(2ε), which keeps it bounded
# (minimum -ε/2 at μ = -ε) and pulls the model back towards zero.
# The losses come with an explicit adjoint (rrule), which is fast on CPU and GPU.
# ---------------------------------------------------------------------------------------------
export PoissonContinued, AnscombeContinued, loss_poisson_cont, loss_anscombe_cont, poisson_deviance

# Poisson deviance term μ - y + y log(y/μ) (≥ 0, zero at μ = y), continued below ε
@inline function _pc_val(μ::T, y, ε) where {T}
    if y > 0
        μ > ε && return μ - y + y * log(y / μ)
        d = μ - ε
        return (ε - y + y * log(y / ε)) + (1 - y / ε) * d + y / (2 * ε^2) * d^2
    end
    return μ >= 0 ? μ : μ + μ^2 / (2 * ε)
end
@inline function _pc_grad(μ::T, y, ε) where {T}
    if y > 0
        μ > ε && return 1 - y / μ
        return (1 - y / ε) + y / ε^2 * (μ - ε)
    end
    return μ >= 0 ? one(T) : 1 + μ / ε
end

# (√(y+b) - √(μ+b))², continued below μ + b = ε
@inline function _ac_val(μ::T, y, b, ε) where {T}
    s = sqrt(max(y + b, zero(T)))
    u = μ + b
    u > ε && return abs2(s - sqrt(u))
    t = sqrt(ε); d = u - ε
    return abs2(s - t) + (1 - s / t) * d + s / (4 * t^3) * d^2
end
@inline function _ac_grad(μ::T, y, b, ε) where {T}
    s = sqrt(max(y + b, zero(T)))
    u = μ + b
    u > ε && return 1 - s / sqrt(u)
    t = sqrt(ε)
    return (1 - s / t) + s / (2 * t^3) * (u - ε)
end

"""
    PoissonContinued(ε=1e-4)

A Poisson loss (negative log-likelihood, written as the deviance `Σ μ - y + y log(y/μ)`, which is
`0` for a perfect fit and about half the number of bins for a good one) that stays defined for
model values `μ ≤ 0`: below `ε` it is continued by its second-order Taylor polynomial, so it is
finite and C¹ for every real `μ`. Call it as a loss `l(data, fwd, bg)`; `bg` is added to the model
(a fixed background). Use a small `ε` compared to the expected counts per bin.
See also [`loss_poisson_cont`](@ref), [`poisson_deviance`](@ref).
"""
struct PoissonContinued{T}
    ε::T
end
PoissonContinued() = PoissonContinued(1e-4)

"""
    AnscombeContinued(b=3/8, ε=1e-4)

The Anscombe loss `Σ (√(y+b) - √(μ+b))²` (variance-stabilized Poisson) continued below
`μ + b = ε` by its second-order Taylor polynomial. Call it as a loss `l(data, fwd, bg)`.
"""
struct AnscombeContinued{T}
    b::T
    ε::T
end
AnscombeContinued() = AnscombeContinued(3 / 8, 1e-4)

_cont_model(fwd, bg) = iszero(bg) ? fwd : fwd .+ bg

# CPU arrays of equal size: value and gradient in one multithreaded pass (the broadcasts are
# single-threaded and dominated a CPU fit); other arrays (GPU) use broadcasts.
_fused_ok(μ, data) = μ isa Array && data isa Array && size(μ) == size(data)
function _threaded_val_grad(valf::F, gradf::G, μ::Array, data::Array, args...; grad::Bool=true) where {F,G}
    n = length(μ)
    g = grad ? similar(μ) : μ
    nt = clamp(n ÷ 32768, 1, Threads.nthreads())
    parts = zeros(Float64, nt)
    Threads.@threads :static for c in 1:nt
        lo = div((c - 1) * n, nt) + 1
        hi = div(c * n, nt)
        acc = 0.0
        @inbounds for i in lo:hi
            m = μ[i]; y = data[i]
            acc += valf(m, y, args...)
            grad && (g[i] = gradf(m, y, args...))
        end
        parts[c] = acc
    end
    return sum(parts), g
end
_scaled(Δ, g) = isone(Δ) ? g : g .* Δ

function (l::PoissonContinued)(data, fwd, bg=0)
    T = eltype(fwd)
    μ = _cont_model(fwd, bg)
    _fused_ok(μ, data) && return T(first(_threaded_val_grad(_pc_val, _pc_grad, μ, data, T(l.ε); grad=false)))
    return sum(_pc_val.(μ, data, T(l.ε)))
end
function ChainRulesCore.rrule(l::PoissonContinued, data, fwd, bg)
    T = eltype(fwd)
    μ = _cont_model(fwd, bg)
    if _fused_ok(μ, data)
        v, g = _threaded_val_grad(_pc_val, _pc_grad, μ, data, T(l.ε))
        return T(v), Δ -> (NoTangent(), NoTangent(), _scaled(T(unthunk(Δ)), g), NoTangent())
    end
    y = sum(_pc_val.(μ, data, T(l.ε)))
    pb(Δ) = (NoTangent(), NoTangent(), T(unthunk(Δ)) .* _pc_grad.(μ, data, T(l.ε)), NoTangent())
    return y, pb
end
ChainRulesCore.rrule(l::PoissonContinued, data, fwd) = ChainRulesCore.rrule(l, data, fwd, 0)

function (l::AnscombeContinued)(data, fwd, bg=0)
    T = eltype(fwd)
    μ = _cont_model(fwd, bg)
    _fused_ok(μ, data) && return T(first(_threaded_val_grad(_ac_val, _ac_grad, μ, data, T(l.b), T(l.ε); grad=false)))
    return sum(_ac_val.(μ, data, T(l.b), T(l.ε)))
end
function ChainRulesCore.rrule(l::AnscombeContinued, data, fwd, bg)
    T = eltype(fwd)
    μ = _cont_model(fwd, bg)
    if _fused_ok(μ, data)
        v, g = _threaded_val_grad(_ac_val, _ac_grad, μ, data, T(l.b), T(l.ε))
        return T(v), Δ -> (NoTangent(), NoTangent(), _scaled(T(unthunk(Δ)), g), NoTangent())
    end
    y = sum(_ac_val.(μ, data, T(l.b), T(l.ε)))
    pb(Δ) = (NoTangent(), NoTangent(), T(unthunk(Δ)) .* _ac_grad.(μ, data, T(l.b), T(l.ε)), NoTangent())
    return y, pb
end
ChainRulesCore.rrule(l::AnscombeContinued, data, fwd) = ChainRulesCore.rrule(l, data, fwd, 0)

"""
    loss_poisson_cont(data, fwd, bg=0)

[`PoissonContinued`](@ref) with `ε = 1e-4`: the Poisson deviance, defined for all model values.
"""
loss_poisson_cont(data, fwd, bg=0) = PoissonContinued(1e-4)(data, fwd, bg)
ChainRulesCore.rrule(::typeof(loss_poisson_cont), data, fwd, bg=0) =
    ChainRulesCore.rrule(PoissonContinued(1e-4), data, fwd, bg)

"""
    loss_anscombe_cont(data, fwd, bg=0)

[`AnscombeContinued`](@ref) with `b = 3/8` and `ε = 1e-4`.
"""
loss_anscombe_cont(data, fwd, bg=0) = AnscombeContinued(3 / 8, 1e-4)(data, fwd, bg)
ChainRulesCore.rrule(::typeof(loss_anscombe_cont), data, fwd, bg=0) =
    ChainRulesCore.rrule(AnscombeContinued(3 / 8, 1e-4), data, fwd, bg)

"""
    poisson_deviance(data, fwd; dims, ε=1e-4)

The Poisson deviance `2 Σ (μ - y + y log(y/μ))` summed over `dims` (e.g. the time dimension, giving
a per-pixel goodness-of-fit map; divided by the number of degrees of freedom it is ≈ 1 for a fit
that only leaves Poisson noise). Model values below `ε` are treated as in [`PoissonContinued`](@ref).
"""
poisson_deviance(data, fwd; dims=:, ε=1e-4) =
    2 .* sum(_pc_val.(fwd, data, eltype(fwd)(ε)); dims=dims)
