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

using LinearAlgebra, Roots, Plots, ControlSystems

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
"""Returns State-Space models at speed V (V > 0, forward motion).
Returns a tuple: (sys_dyn, sys_full)
sys_dyn: 4-state dynamic core [v1, r1, r2, θ]
sys_full: 6-state full model [v1, r1, r2, θ, ψ1, y]"""
function build_models(V, p::Params)
    (; m1, I1, a, b, h, Cf, Cr, m2, I2, a2, L2, C2) = p

    # coupled mass matrix (hitch force Y eliminated; symmetric by construction)
    M = [ m1+m2      -m2*(b+h)       -m2*a2
         -m2*(b+h)   I1+m2*(b+h)^2    m2*a2*(b+h)
         -m2*a2      m2*a2*(b+h)      I2+m2*a2^2 ]

    # tire forces: [Fyf; Fyr; Fy2] = Ct*x + Cd*δ
    Ct = [ -Cf/V  -Cf*a/V      0.0      0.0
           -Cr/V   Cr*b/V      0.0      0.0
           -C2/V   C2*(b+h)/V  C2*L2/V -C2  ]   # -C2*θ: restoring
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
    A = [A4             zeros(4, 2)
         0.0 1.0 0.0 0.0 0.0 0.0
         1.0 0.0 0.0 0.0 V   0.0]
    B = vcat(B4, 0.0, 0.0)
    
    # Create ControlSystems StateSpace models
    sys_dyn = ss(A4, B4, Matrix{Float64}(I, 4, 4), zeros(4, 1))
    sys_full = ss(A, B, Matrix{Float64}(I, 6, 6), zeros(6, 1))
    
    return sys_dyn, sys_full
end

"Eigenvalues of the 4x4 dynamic block (excludes ψ1, y integrator poles)."
dyn_poles(V, p) = poles(build_models(V, p)[1])

# ---------------------------------------------------------- stability metrics
"Max Re(λ) over all dynamic modes."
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
"""Simulates a steering pulse using ControlSystems.jl lsim.
(amplitude δ0 [rad] for t ∈ [0.5, 1.0] s).
Returns (t, X) with X columns = states [v1, r1, r2, θ, ψ1, y] over time."""
function simulate(V, p; δ0 = 0.05, tf = 15.0, dt = 0.002)
    sys_full = build_models(V, p)[2]
    ts = 0.0:dt:tf
    
    # Define steering input array u (1 x N_time_steps)
    u = [(0.5 <= t <= 1.0) ? δ0 : 0.0 for t in ts]'
    
    # Use lsim from ControlSystems to replace the manual RK4 loop
    res = lsim(sys_full, u, ts)
    
    return res.t, res.x
end

# ----------------------------------------------------------------- LQR Control
"""
Designs an LQR controller for the full 6-state system to suppress trailer 
sway and maintain lane position.
Returns the optimal gain matrix K and the closed-loop StateSpace model.
"""
function design_lqr(V, p::Params)
    _, sys_full = build_models(V, p)
    
    # Q penalizes state deviations: [v1, r1, r2, θ, ψ1, y]
    # Heavy penalties on articulation angle (θ) and lateral position (y)
    Q = Diagonal([0, 0.0, 0.0, 50.0, 20.0, 25.0])
    
    # R penalizes control effort (front steering angle δ)
    R = [100.0;;] # 1x1 matrix syntax
    
    # Compute continuous-time LQR gain K where u = -Kx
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

    # K = [0 0 0 0 8.2 0] # testing 1d inputs
    
    # Create the closed-loop system: dx/dt = (A - B*K)x
    A_cl = sys_full.A - sys_full.B * K
    sys_cl = ss(A_cl, sys_full.B, sys_full.C, sys_full.D)
    
    return K, sys_cl
end

"""
Simulates an initial condition disturbance (e.g., sudden gust of wind pushing 
the trailer) using the closed-loop LQR controller.
"""
function simulate_lqr(V, p::Params; tf = 20.0, dt = 0.01)
    K, sys_cl = design_lqr(V, p)
    ts = 0.0:dt:tf
    
    # Initial condition x0: a 5-degree initial articulation angle (θ)
    x0 = [0.0, 0.0, 0.0, deg2rad(5.0), 0.0, 0.0]
    
    # Zero external input (the controller is managing the initial disturbance)
    u = zeros(1, length(ts))
    
    res = lsim(sys_cl, u, ts, x0=x0)
    
    # Calculate control effort over time: u = -Kx
    control_effort = [-dot(K, x) for x in eachcol(res.x)]
    
    return res.t, res.x, control_effort
end



# --------------------------------------------------------------------- main
function main()
    p = Params()                                       # baseline (nose-heavy, stable)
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


    # 5. LQR Control Demo
    println("\nRunning LQR closed-loop simulation...")
    V_unstable = 35.0 # Speed above critical sway speed
    t_lqr, X_lqr, u_lqr = simulate_lqr(V_unstable, p_bad)
    
    plt_lqr_states = plot(t_lqr, rad2deg.(X_lqr[4, :]); lw = 2, 
                          label = "Articulation (θ) [deg]",
                          xlabel = "t [s]", title="LQR Sway Suppression at $V_unstable m/s")
    plot!(plt_lqr_states, t_lqr, X_lqr[6, :]; lw = 2, label = "Lateral Pos (y) [m]")
    savefig(plt_lqr_states, joinpath(output_dir, "lqr_states.png"))
    
    plt_lqr_ctrl = plot(t_lqr, rad2deg.(u_lqr); lw = 2, 
                        label = "Steering Input (δ) [deg]", color=:red,
                        xlabel = "t [s]", title="LQR Steering Effort")
    savefig(plt_lqr_ctrl, joinpath(output_dir, "lqr_control_effort.png"))
end

main()