# Playbook: lqdg (evidence from 5 flights: best 1.9 m with no breach; capture needs < 1 m with d_BG >= 80 m)
## 1. What the controller does
- u_max 0.03 m/s^2 per axis. Stopping distance per axis = v^2/0.06 m. n ~ 1.13e-3 rad/s. Lady drifts (~1.4 m/s along-track), so aim at her live state.
- MPC asks for a velocity of about 2*(wL_pos/wL_vel)*error per axis. Raising wL_vel alone did NOT stop it holding full thrust in x toward Lady (seen in 2 flights).
- High wKOZ (1e6-1e8) with the Guard 300 m+ away makes the MPC run from it: no braking, lateral axes pushed off. Use wKOZ 1e4-1e5 while the Guard is > 300 m.
- Waypoint = stop target, not a bias. The axis thrusts flat out until it gets there. A waypoint behind the Bandit is the only brake that worked every time. Clear it at the next checkpoint.
- With wL_pos 1-2, wL_vel 100, the MPC will not fix a 10-15 m lateral error by itself.
## 2. Approach plan
- One slow pass, well aimed. Null y/z (position and rate) first, then close radially at vx_rel 2-3 m/s. Fly-throughs at 4-7 m/s missed by 6-52 m every time.
- Opening settings: wL_pos 1-5, wL_vel 100, wKOZ 1e4-1e5. Final ~80 m: wL_pos 1 and set lady_within ~4 early so you get a checkpoint before the pass.
- Save checkpoints. The cap is 25, and the best flight used 32 (old cap).
## 3. Computing switches (at EVERY checkpoint, on every axis)
- Brake when range_axis <= 1.3*v^2/0.06 + v*dt_next, where dt_next = time to the next checkpoint. Braking late caused every overshoot (500-970 m, each costing about 300 s).
- HCW coupling: along-track accel ~ -2n*vx_rel ~ -0.0023*vx_rel (0.014 m/s^2 at 6 m/s). Correct y against it before radial speed builds, or keep vx_rel low.
- Lateral residual check: if |y| or |z| > 3 m with t_go = range/v_closing < 60 s, slow x first (rear waypoint). Then fix y/z with a waypoint set where the axis should stop.
## 4. Guard (LQDG, Lady-blind, chases the Bandit, closes ~1-2 m/s, lags, keeps its velocity after it overshoots)
- Before the Guard is within ~150 m: wKOZ >= 1e8, cbf_k1 10-20, cbf_k0 >= 4. CBF at k0 2 / k1 3 breached. Even k0 4-5 / k1 20 breached when closing at 1.3-1.7 m/s, so geometry must do the work.
- Dodge that worked 3 times: brake along the line to the Guard and thrust ~100-130 m perpendicular to its relative velocity (waypoints at the stop point). The Guard then passes in x with no CBF firing. A perpendicular miss of only ~65 m breached.
- After it passes, keep it trailing at >= 200 m: return slowly from far out, with lateral nulled early. To hold it off late, use a far waypoint away from it with wKOZ 1e10 and wL_vel 0.1.
## 5. Traps
- Never brake toward a Guard trailing within ~150 m. That brought it inside 80 m twice (breach, and the Bandit was shoved past Lady). If it is that close, fly through at 4-5 m/s with no terminal brake.
- Do not shrink buffer_extra near the end. Do not overshoot a waypoint value as a "bias" (cost one flight ~300 m in y).
- Getting herded out to ~2 km, or pinned at 150-230 m with the Guard between you and Lady, ends the flight. Avoid the second pass if the first can be made slow.
