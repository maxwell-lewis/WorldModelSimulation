# Playbook: lqdg_hybrid (evidence: 5 flights, 1 capture at 0.90 m, 1 near miss at 2.0 m, both from a single fast pass)
## 1. What the controller does
- The MPC is bang-bang per axis: it holds full 0.03 m/s^2 toward sign(target - Bandit) on each axis and will not brake until the target is behind it. Raising wL_vel (to 100), cutting wL_pos, terminal_factor or Kkoz did NOT make it brake (flights 2 and 3).
- A far waypoint picks the sign on each axis: ±1000 gives full thrust that way, 0 holds that axis on Lady. A waypoint behind the Bandit (e.g. x of -1000 or -300) brakes that axis at once.
- When the Bandit reaches a waypoint it is dropped and the target falls back to Lady. Waypoints [] means target Lady. Re-check after every checkpoint.
- With the Lady target, the velocity reference is absolute zero, not Lady's velocity. It lags a drifting Lady by metres in y (3.8 m in flight 5), so never hand the final y to it.
- Default wKOZ 1e8 pushes the Bandit away from a Guard behind it and causes odd sideways moves. Use wKOZ 1e4 (wL_pos 3, wL_vel 100) while d_BG > 300 m. Each switch costs about 0.2 s of thrust.
## 2. Approach plan (the only one that worked)
- Make one pass-through capture on the FIRST approach, with x at full thrust toward Lady the whole way and y and z steered by hand with far waypoints. All three axes must reach zero error at the same moment.
- Fix z and y early, in the first ~40% of the x transit. Late lateral error cannot be removed: per-axis 0.03 m/s^2 is too little.
- Do not overshoot and do not plan a second approach. Every flight that came back for a second pass (flights 1-3) failed.
## 3. Computing switch times (use relative state, Bandit minus Lady; n = 1.1314e-3, 2n = 2.2628e-3)
- Stopping distance on one axis is v^2/0.06. Start braking an axis when |error| ≈ v^2/0.06, then set that axis to 0 once it has settled.
- Pass time T: |e_x| = |vx|*T + 0.015*T^2 (x accelerating toward Lady).
- Relative y: a_y = u_y - 2n*vx_rel, with vx_rel = vx0 + a_x*t. Predict y(T) = y0 + vy0*T + 0.5*u_y*T^2 - 2n*(vx0*T^2/2 + a_x*T^3/6). In flights 4 and 5 hand predictions matched the flight to 0.1-0.2 m.
- Bring y to rest near Lady early, then fly y bang-bang (±1000) through the pass, re-predicting y(T) at each checkpoint. If y would miss, delay the pass with an x brake waypoint ([-1000 toward-sign, y-sign, 0]) for a few seconds, then resume x.
- For switches shorter than 20 s, `continue --lady-within R` is a precise timer, since d_BL ≈ |e_x| late in the pass. next_s accepts decimals.
## 4. The Guard
- Far mode is a slow velocity matcher that drifts onto the Bandit-Lady line. After a pass it acts as a defender law tracking 0.4*B + 0.6*L, sitting at d_BG ≈ 0.5-0.6 × d_BL, so a second approach cannot capture without a breach.
- It engages below about 200 m, with 0.03-0.05 m/s^2 of chase, and follows any climb or side-pass. The CBF does not stop it: breaches reached 65-70 m even at wKOZ 1e9.
- Win by speed: arrive while the Guard is 300+ m back. If d_BG drops toward 150 m, restore wKOZ 1e8 and flee (waypoint away from the Guard) before 120 m.
## 5. Traps
- Never cut the keep-out cost when d_BG < 150 m (flight 1 then breached to 65 m). Never make late lateral detours around the Guard: they cost about 4*sqrt(d/0.03) s and leave lateral velocity you cannot remove.
- Never pass within wp_radius of a "hold" waypoint: it drops and the Bandit dives at Lady. Checkpoints are capped (about 25), so use long steps early and short, timed steps only in the final pass.
