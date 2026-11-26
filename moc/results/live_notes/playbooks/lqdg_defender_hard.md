# Playbook: lqdg_defender_hard (2 of 5 flights captured; both used the method below)
## 1. What the controller does
- MPC acts as a greedy bang-bang pursuer on each axis: only the sign of each axis's waypoint error counts. It does not plan braking. An axis with a small error arrives first at ~2 m/s and overshoots ~100 m.
- High wL_vel does not make it brake at speed (100 failed). Waypoints track zero absolute velocity, not Lady's (she drifts 1.5-2 m/s).
- Settings that captured: wL_vel 20, wp_radius 1 (never reached), everything else default.
## 2. Approach plan: one committed flyby, at a high pass speed, early
- Waypoint-sign trick from t=0: waypoint = Lady pos + per-axis offset. Push = offset +/-500 (with |offset| > |Bandit-Lady| on that axis, so the sign is certain). Hold = 0, which only works once that axis's error AND rel velocity are ~0. Keep every |coord| <= 2000.
- Main closing axis (x in the old start): offset 1500 toward and past Lady for the whole run, so thrust is always full. Captures passed at ~7 m/s.
- Small lateral axis (z): full push, then full pull for equal time, then offset 0. The MPC then holds it exactly.
- Coupled axis (y): never use offset 0. The MPC ignores Coriolis and will miss. Steer it with sign switches (section 3).
## 3. Computing switches (redo at every checkpoint)
- Rel accel on closing axis: a(t) = 0.03 + 3n^2(xB-xL) + 2n(vyB-vyL), about 0.028-0.034. Solve x_rel(T)=0 for the pass time T, with tau = T - t.
- Coriolis: d(vy_rel)/dt = -2n*vx_rel + uy, with 2n = 0.002263. Closing 800 m in x takes ~1.8 m/s out of vy_rel.
- Predict y_rel(T) = y + vy*tau - 2n*integral(x_rel - x_rel0)dt +/- 0.015*tau^2 (sign = current y thrust). Pick y signs to zero it. Bang -y for t1, then +y for s: dy = 0.03*(T^2/2 - s^2).
- Correction knobs. y short: brake x with offset -1500 (2.2 s of brake delayed the pass ~1.3 s). y long: a short -y pulse, dy ~= -0.06*d*tau_left. Aim slightly long in y, because a pulse is the easier fix.
- Final trims late (tau 5-20 s), where 0.2 s of quantisation is only ~0.1 m. Use --lady-within <d_BL at the switch, computed by hand> to stop at exact switch times, not fixed 20-30 s steps.
- --lady-within 5 or 1 near the pass. That stop fires before capture registers; one more continue ends the flight.
## 4. Guard
- Slow and lightly underdamped. It settles on the Bandit-Lady line ~0.6 of the way from Bandit, overshoots 50-100 m, swings in 100-130 s, and closes only ~1.3 m/s.
- A fast early pass beats it: in the captures it stayed 320-360 m away. Waiting or loitering lets it settle on the line, and then nothing gets closer than ~130 m (flight 2: 178 m).
- After the pass, exit on the far side with an unreachable waypoint. Never try a second pass, because it goes through the Guard.
## 5. Traps
- A turnaround waypoint at speed: the MPC speeds up instead (overshot 1.35 km).
- Letting y/z bang through Lady's line early (weights 100/3 to 100/15) gave a 4.2 m miss.
- Holding so the Guard overshoots and leaves does not work. Checkpoint cap: captures used 12-16, so don't waste them early.
