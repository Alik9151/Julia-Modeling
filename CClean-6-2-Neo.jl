# trailer_sway.jl
#
# Linear coupled tractor-trailer yaw-plane model with hitch force feedback.
# Simulates trailer sway and finds the critical speed where instability begins.
#
# States: x = [v1, r1, r2, θ, ψ1, y]  (lateral vel, tractor/trailer yaw rate,
#         articulation angle, tractor heading, tractor lateral position)
# Input:  δ = front steering angle [rad]
#
# Assumptions: linear tires (valid < ~0.4 g), constant forward speed V,
# planar motion, small angles.

using LinearAlgebra, Roots, Plots, ControlSystems

# ---------------------------------------------------------------- parameters
Base.@kwdef struct Params
    m1::Float64 = 2.5      # tractor mass [kg] (NeoRacer scale)
    I1::Float64 = 0.03     # tractor yaw inertia [kg m^2]
    a::Float64  = 0.14     # tractor CG -> front axle [m] (280mm wheelbase)
    b::Float64  = 0.14     # tractor CG -> rear axle [m]
    h::Float64  = 0.08     # rear axle -> hitch [m]
    Cf::Float64 = 150.0    # front cornering stiffness [N/rad] (RC rubber tires)
    Cr::Float64 = 150.0    # rear cornering stiffness [N/rad]
    m2::Float64 = 2.0      # trailer mass [kg] (very heavy for this scale)
    I2::Float64 = 0.05     # trailer yaw inertia [kg m^2]
    a2::Float64 = 0.25     # hitch -> trailer CG [m] (CG is BEHIND the axle)
    L2::Float64 = 0.20     # hitch -> trailer axle [m]
    C2::Float64 = 40.0     # trailer cornering stiffness [N/rad] (hard 3D printed wheels)
end

# ------------------------------------------------------------- model builder
"""Returns (sys_dyn, sys_full) state-space models at speed V (V > 0)."""
function build_models(V, p::Params)
    (; m1, I1, a, b, h, Cf, Cr, m2, I2, a2, L2, C2) = p

    M = [ m1+m2      -m2*(b+h)       -m2*a2
         -m2*(b+h)   I1+m2*(b+h)^2    m2*a2*(b+h)
         -m2*a2      m2*a2*(b+h)      I2+m2*a2^2 ]

    # tire forces: [Fyf; Fyr; Fy2] = Ct*x + Cd*δ
    Ct = [ -Cf/V  -Cf*a/V      0.0      0.0
           -Cr/V   Cr*b/V      0.0      0.0
           -C2/V   C2*(b+h)/V  C2*L2/V -C2  ]
    Cd = [Cf, 0.0, 0.0]

    T = [ 1.0   1.0   1.0
          a    -b    -(b+h)
          0.0   0.0  -L2   ]

    Gv = [ 0.0  -(m1+m2)*V   0.0  0.0
           0.0   m2*(b+h)*V  0.0  0.0
           0.0   m2*a2*V     0.0  0.0 ]

    A4 = vcat(M \ (T*Ct + Gv), [0.0 1.0 -1.0 0.0])   # θ̇ = r1 - r2
    B4 = vcat(M \ (T*Cd), 0.0)

    # kinematic augmentation: ψ̇1 = r1, ẏ = v1 + V*ψ1 (small-angle)
    A = [A4            zeros(4, 2)
         0.0 1.0 0.0 0.0 0.0 0.0
         1.0 0.0 0.0 0.0 V   0.0]
    B = vcat(B4, 0.0, 0.0)

    sys_dyn = ss(A4, B4, Matrix{Float64}(I, 4, 4), zeros(4, 1))
    sys_full = ss(A, B, Matrix{Float64}(I, 6, 6), zeros(6, 1))

    return sys_dyn, sys_full
end

dyn_poles(V, p) = poles(build_models(V, p)[1])

# ---------------------------------------------------------- stability metrics
max_re(V, p) = maximum(real, dyn_poles(V, p))

"Max Re(λ) of oscillatory modes only (true sway). -Inf if none exist."
function sway_re(V, p; ωmin = 0.1)
    osc = filter(x -> abs(imag(x)) > ωmin, dyn_poles(V, p))
    isempty(osc) ? -Inf : maximum(real, osc)
end

"Max Re(λ) of real poles only (divergent/jackknife-type). -Inf if none."
function diverg_re(V, p; ωmin = 0.1)
    re = filter(x -> abs(imag(x)) <= ωmin, dyn_poles(V, p))
    isempty(re) ? -Inf : maximum(real, re)
end

"Lowest speed in [Vlo, Vhi] where metric crosses zero, or nothing. Adjusted to RC scale speeds."
function critical_speed(metric, p; Vlo = 1.0, Vhi = 15.0, n = 200)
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
function mode_table(V, p)
    sys_dyn = build_models(V, p)[1]
    F = eigen(sys_dyn.A)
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
function simulate(V, p; δ0 = 0.05, tf = 10.0, dt = 0.002)
    sys_full = build_models(V, p)[2]
    ts = 0.0:dt:tf
    u = [(0.5 <= t <= 1.0) ? δ0 : 0.0 for t in ts]'
    res = lsim(sys_full, u, ts)
    return res.t, res.x
end

# ----------------------------------------------------------------- LQR control
function design_lqr(V, p::Params)
    _, sys_full = build_models(V, p)
    Q = Diagonal([0, 0.0, 0.0, 50.0, 20.0, 25.0])
    R = [100.0;;]
    K = lqr(sys_full, Q, R)

    state_names = ["v1 (lat vel)", "r1 (trac yaw)", "r2 (trail yaw)", "θ (articulation)", "ψ1 (heading)", "y (lat pos)"]
    println("\n================ LQR Gain Matrix K ================")
    println("Control input: δ = -K * x\n")
    for (i, name) in enumerate(state_names)
        println("  Gain for $(rpad(name, 20)): ", round(K[1, i], digits=4))
    end
    println("\nRaw K Matrix (1x6):")
    display(round.(K, digits=4))
    println("===================================================\n")


    A_cl = sys_full.A - sys_full.B * K
    sys_cl = ss(A_cl, sys_full.B, sys_full.C, sys_full.D)
    return K, sys_cl
end

function simulate_lqr(V, p::Params; tf = 10.0, dt = 0.01)
    K, sys_cl = design_lqr(V, p)
    ts = 0.0:dt:tf
    x0 = [0.0, 0.0, 0.0, deg2rad(5.0), 0.0, 0.0]  # 5° initial articulation
    u = zeros(1, length(ts))
    res = lsim(sys_cl, u, ts, x0=x0)
    control_effort = [-dot(K, x) for x in eachcol(res.x)]
    return res.t, res.x, control_effort
end

# --------------------------------------------------------------------- main
function main()
    # Baseline (stable): Move trailer CG forward (a2 = 0.10m, which is ahead of L2=0.20m)
    p = Params(a2 = 0.10)                               
    # Destabilized: Uses default struct where CG is behind axle (a2 = 0.25m, L2=0.20m)
    p_bad = Params()    

    output_dir = "plots_output"
    mkpath(output_dir)
    println("Saving plots to folder: ", abspath(output_dir))

    # 1. mode shapes at moderate RC speed (3 m/s)
    mode_table(3.0, p)
    mode_table(3.0, p_bad)

    # 2. damping vs speed for RC scale (1.0 to 15.0 m/s)
    Vs = 1.0:0.1:15.0
    for (cfg, name) in ((p, "baseline"), (p_bad, "destabilized"))
        sway = [sway_re(V, cfg) for V in Vs]
        divg = [diverg_re(V, cfg) for V in Vs]
        plt = plot(Vs, sway; label = "sway (oscillatory)", lw = 2,
                   xlabel = "V [m/s]", ylabel = "Re(λ)",
                   title = "Mode damping vs speed ($name)")
        plot!(plt, Vs, divg; label = "divergent (real pole)", lw = 2)
        hline!(plt, [0.0]; ls = :dash, label = false)
        savefig(plt, joinpath(output_dir, "damping_vs_speed_$(name).png"))

        for (metric, mname) in ((sway_re, "sway"), (diverg_re, "divergent"))
            Vc = critical_speed(metric, cfg)
            msg = isnothing(Vc) ? "no $mname instability in 1-15 m/s" :
                  "$mname instability at $(round(Vc, digits=1)) m/s " *
                  "($(round(Vc*3.6, digits=0)) km/h)"
            println("$name: $msg")
        end
    end

    # 3. tongue-load sensitivity: trailer CG position vs critical sway speed (RC Scale)
    a2s = 0.10:0.01:0.35
    Vcs = [critical_speed(sway_re, Params(a2 = a2)) for a2 in a2s]
    ok = .!isnothing.(Vcs)

    plt_sens = plot(a2s[ok], Float64.(Vcs[ok]); marker = :o, legend = false,
                    xlabel = "hitch -> trailer CG  a2 [m]",
                    ylabel = "critical sway speed [m/s]",
                    title = "Stability boundary vs trailer loading")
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

            plt_path = plot(t, X[6, :]; lw = 2, legend = false,
                            xlabel = "t [s]", ylabel = "y [m]",
                            title = "Lateral path deviation, V = $(round(V, digits=1)) m/s")
            savefig(plt_path, joinpath(output_dir, "lateral_path_V_$(v_string).png"))
        end
    end

    # 5. LQR control demo at a fast RC speed
    println("\nRunning LQR closed-loop simulation...")
    V_unstable = 3.0 # ~11 mph, fast enough to induce speed wobbles
    t_lqr, X_lqr, u_lqr = simulate_lqr(V_unstable, p_bad)

    _, sys_full_ol = build_models(V_unstable, p_bad)
    x0_ol = [0.0, 0.0, 0.0, deg2rad(5.0), 0.0, 0.0]  
    u_ol = zeros(1, length(t_lqr))
    res_ol = lsim(sys_full_ol, u_ol, t_lqr, x0=x0_ol)
    X_ol = res_ol.x

    plt_lqr_states = plot(t_lqr, rad2deg.(X_lqr[4, :]); lw = 2,
                          label = "LQR: Articulation (θ) [deg]", color=:blue,
                          xlabel = "t [s]", title="Sway Suppression at $V_unstable m/s")
    plot!(plt_lqr_states, t_lqr, X_lqr[6, :]; lw = 2, 
          label = "LQR: Lateral Pos (y) [m]", color=:green)

    plot!(plt_lqr_states, t_lqr, rad2deg.(X_ol[4, :]); lw = 2, ls=:dash, 
          label = "No LQR: Articulation [deg]", color=:blue, alpha=0.5)
    plot!(plt_lqr_states, t_lqr, X_ol[6, :]; lw = 2, ls=:dash, 
          label = "No LQR: Lateral Pos [m]", color=:green, alpha=0.5)

    ylims!(plt_lqr_states, (-25, 25))
    savefig(plt_lqr_states, joinpath(output_dir, "lqr_states.png"))

    plt_lqr_ctrl = plot(t_lqr, rad2deg.(u_lqr); lw = 2,
                        label = "Steering Input (δ) [deg]", color=:red,
                        xlabel = "t [s]", title="LQR Steering Effort")
    savefig(plt_lqr_ctrl, joinpath(output_dir, "lqr_control_effort.png"))
end

main()