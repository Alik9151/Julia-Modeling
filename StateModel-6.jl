# trailer_sway.jl
#
# Linear coupled tractor-trailer yaw-plane model with hitch force feedback.
# Simulates trailer sway and finds the critical speed where instability begins.
#
# States: x = [v1, r1, r2, θ, ψ1, y]
#   v1 : tractor lateral velocity [m/s]
#   r1 : tractor yaw rate [rad/s]
#   r2 : trailer yaw rate [rad/s]
#   θ  : articulation angle ψ1 - ψ2 [rad]
#   ψ1 : tractor heading (yaw angle) [rad]
#   y  : global lateral position of tractor CG [m]
# Input: δ = front steering angle [rad]
#
# Assumptions: linear tires (valid < ~0.4 g), constant forward speed V,
# planar motion (no roll), small angles.
#
# Note: ψ1 and y are pure kinematic integrators (two eigenvalues at 0),
# so all stability/eigen analysis uses the 4x4 dynamic block A[1:4, 1:4].
#
# Deps: ] add Roots Plots

using LinearAlgebra, Roots, Plots

# ---------------------------------------------------------------- parameters
Base.@kwdef struct Params
    m1::Float64 = 2500.0   # tractor mass [kg]
    I1::Float64 = 5000.0   # tractor yaw inertia [kg m^2]
    a::Float64  = 1.4      # tractor CG -> front axle [m]
    b::Float64  = 1.6      # tractor CG -> rear axle [m]
    h::Float64  = 0.5      # rear axle -> hitch [m]
    Cf::Float64 = 90e3     # front cornering stiffness [N/rad]
    Cr::Float64 = 110e3    # rear cornering stiffness [N/rad]
    m2::Float64 = 1800.0   # trailer mass [kg]
    I2::Float64 = 4000.0   # trailer yaw inertia [kg m^2]
    a2::Float64 = 3.0      # hitch -> trailer CG [m]
    L2::Float64 = 5.5      # hitch -> trailer axle [m]
    C2::Float64 = 80e3     # trailer cornering stiffness [N/rad]
end

# ------------------------------------------------------------- model builder
"""State-space matrices A, B at speed V (V > 0, forward motion).
States: [v1, r1, r2, θ, ψ1, y]."""
function build_AB(V, p::Params)
    (; m1, I1, a, b, h, Cf, Cr, m2, I2, a2, L2, C2) = p
    # a - dist to front axel of tractor
    # b - dist to back axel of tractor
    # h - dist to hitch from back axel
    # L2 - dist to front axel trailer

    # coupled mass matrix (hitch force Y eliminated; symmetric by construction)
    M = [ m1+m2      -m2*(b+h)       -m2*a2
         -m2*(b+h)   I1+m2*(b+h)^2    m2*a2*(b+h)
         -m2*a2      m2*a2*(b+h)      I2+m2*a2^2 ]

    # tire forces: [Fyf; Fyr; Fy2] = Ct*x + Cd*δ
    Ct = [ -Cf/V  -Cf*a/V      0.0       0.0
           -Cr/V   Cr*b/V      0.0       0.0
           -C2/V   C2*(b+h)/V  C2*L2/V  -C2  ]   # -C2*θ: restoring
    Cd = [Cf, 0.0, 0.0] # addition portion of tire forces

    # force -> equation mapping (lateral, tractor yaw, trailer yaw about CG)
    T = [ 1.0   1.0   1.0
          a    -b    -(b+h)
          0.0   0.0  -L2   ]

    # centripetal coupling terms
    Gv = [ 0.0  -(m1+m2)*V   0.0  0.0
           0.0   m2*(b+h)*V  0.0  0.0
           0.0   m2*a2*V     0.0  0.0 ]

    # dynamic core (4x4)
    A4 = vcat(M \ (T*Ct + Gv), [0.0 1.0 -1.0 0.0])   # row 4: θ̇ = r1 - r2
    B4 = vcat(M \ (T*Cd), 0.0)

    # kinematic augmentation:
    #   ψ̇1 = r1
    #   ẏ  = v1 + V*ψ1   (small-angle: V*sin ψ1 + v1*cos ψ1)
    A = [A4              zeros(4, 2)
         0.0 1.0 0.0 0.0 0.0 0.0
         1.0 0.0 0.0 0.0 V   0.0]
    B = vcat(B4, 0.0, 0.0)

    return A, B
end

"Eigenvalues of the 4x4 dynamic block (excludes ψ1, y integrator poles)."
dyn_eigvals(V, p) = eigvals(first(build_AB(V, p))[1:4, 1:4])

# ---------------------------------------------------------- stability metrics
"Max Re(λ) over all dynamic modes."
max_re(V, p) = maximum(real, dyn_eigvals(V, p))

"Max Re(λ) of oscillatory modes only (true sway). -Inf if none exist."
function sway_re(V, p; ωmin = 0.1)
    osc = filter(x -> abs(imag(x)) > ωmin, dyn_eigvals(V, p))
    isempty(osc) ? -Inf : maximum(real, osc)
end

"Max Re(λ) of real poles only (divergent/jackknife-type). -Inf if none."
function diverg_re(V, p; ωmin = 0.1)
    re = filter(x -> abs(imag(x)) <= ωmin, dyn_eigvals(V, p))
    isempty(re) ? -Inf : maximum(real, re)
end

"Lowest speed in [Vlo, Vhi] where metric crosses zero, or nothing."
function critical_speed(metric, p; Vlo = 5.0, Vhi = 70.0, n = 200)
    Vs = range(Vlo, Vhi; length = n)
    f(V) = metric(V, p)
    for i in 1:n-1
        if f(Vs[i]) < 0 && f(Vs[i+1]) >= 0
            return find_zero(f, (Vs[i], Vs[i+1]))
        end
    end
    return nothing
end

# --------------------------------------------------------- mode identification
"""Print dynamic-block eigenvalues with unit-normalized participation
[β, r1, r2, θ]. v1 is scaled by V (≈ sideslip angle) so components are
comparable. ψ1 and y are integrators and excluded from modal analysis."""
function mode_table(V, p)
    F = eigen(first(build_AB(V, p))[1:4, 1:4])
    println("Modes at V = $V m/s:")
    for (λi, vi) in zip(F.values, eachcol(F.vectors))
        w = abs.(vi) ./ [V, 1.0, 1.0, 1.0]
        w ./= maximum(w)
        kind = abs(imag(λi)) > 0.1 ? "osc " : "real"
        println("  $kind λ = ", round(λi, digits = 3),
                "   [β, r1, r2, θ] = ", round.(w, digits = 2))
    end
end

# ------------------------------------------------------------ time simulation
"""RK4 simulation of a steering pulse (amplitude δ0 [rad] for t ∈ [0.5, 1.0] s).
Returns (t, X) with X columns = states [v1, r1, r2, θ, ψ1, y] over time."""
function simulate(V, p; δ0 = 0.05, tf = 15.0, dt = 0.002)
    A, B = build_AB(V, p)
    δ(t) = (0.5 <= t <= 1.0) ? δ0 : 0.0
    f(x, t) = A * x + B * δ(t)
    ts = 0.0:dt:tf
    X = zeros(6, length(ts))
    x = zeros(6)
    for (k, t) in enumerate(ts)
        X[:, k] = x
        k1 = f(x, t); k2 = f(x + dt/2*k1, t + dt/2)
        k3 = f(x + dt/2*k2, t + dt/2); k4 = f(x + dt*k3, t + dt)
        x += dt/6 * (k1 + 2k2 + 2k3 + k4)
    end
    return ts, X
end

# --------------------------------------------------------------------- main
function main()
    p = Params()                               # baseline (nose-heavy, stable)
    p_bad = Params(a2 = 5.0, C2 = 40e3, m2 = 2400, I2 = 9000)  # destabalized

    # Define and create the main output directory
    output_dir = "plots_output"
    mkpath(output_dir)
    println("Saving plots to folder: ", abspath(output_dir))

    # 1. sanity: mode shapes at moderate speed
    mode_table(25.0, p)
    mode_table(25.0, p_bad)

    # 2. damping vs speed, sway and divergent modes separately
    Vs = 5.0:0.5:70.0
    for (cfg, name) in ((p, "baseline"), (p_bad, "destabalized"))
        sway = [sway_re(V, cfg) for V in Vs]
        divg = [diverg_re(V, cfg) for V in Vs]
        plt = plot(Vs, sway; label = "sway (oscillatory)", lw = 2,
                   xlabel = "V [m/s]", ylabel = "Re(λ)",
                   title = "Mode damping vs speed ($name)")
        plot!(plt, Vs, divg; label = "divergent (real pole)", lw = 2)
        hline!(plt, [0.0]; ls = :dash, label = false)

        # Save damping plot
        savefig(plt, joinpath(output_dir, "damping_vs_speed_$(name).png"))

        for (metric, mname) in ((sway_re, "sway"), (diverg_re, "divergent"))
            Vc = critical_speed(metric, cfg)
            msg = isnothing(Vc) ? "no $mname instability in 5-70 m/s" :
                  "$mname instability at $(round(Vc, digits=1)) m/s " *
                  "($(round(Vc*3.6, digits=0)) km/h)"
            println("$name: $msg")
        end
    end

    # 3. tongue-load sensitivity: trailer CG position vs critical sway speed
    a2s = 3.0:0.25:5.25
    Vcs = [critical_speed(sway_re, Params(a2 = a2, C2 = 40e3, m2 = 2400, I2 = 9000))
           for a2 in a2s]
    ok = .!isnothing.(Vcs)

    plt_sens = plot(a2s[ok], Float64.(Vcs[ok]); marker = :o, legend = false,
                    xlabel = "hitch -> trailer CG  a2 [m]",
                    ylabel = "critical sway speed [m/s]",
                    title = "Stability boundary vs trailer loading")
    # Save sensitivity plot
    savefig(plt_sens, joinpath(output_dir, "tongue_load_sensitivity.png"))

    # 4. time-domain sway demo: steering pulse below/above critical speed
    Vc = critical_speed(sway_re, p_bad)
    if !isnothing(Vc)
        for V in (0.8Vc, 1.05Vc)
            t, X = simulate(V, p_bad)
            plt_sim = plot(t, rad2deg.(X[4, :]); lw = 2, legend = false,
                           xlabel = "t [s]", ylabel = "θ [deg]",
                           title = "Sway response, V = $(round(V, digits=1)) m/s")

            v_string = replace(string(round(V, digits=1)), "." => "_")
            savefig(plt_sim, joinpath(output_dir, "sway_response_V_$(v_string).png"))

            # lateral path deviation of tractor CG
            plt_path = plot(t, X[6, :]; lw = 2, legend = false,
                            xlabel = "t [s]", ylabel = "y [m]",
                            title = "Lateral path deviation, V = $(round(V, digits=1)) m/s")
            savefig(plt_path, joinpath(output_dir, "lateral_path_V_$(v_string).png"))
        end
    end
end

main()
