# Playbook: lqdg_defender_easy (5 earlier flights: 2 captures, 1 at 1.2 m, 2 misses at ~56 m)
## 1. What the controller does
- When errors are large the MPC thrusts at the full 0.03 m/s^2 on each axis toward its target, whatever the weights (wU 1e-2 and wL_pos 1 still saturate). It does not plan to brake, so each axis overshoots on its own.
- Changing weights does not fix this (wL_pos/wL_vel from 200/0.5 to 1/100, terminal_factor 30: all overshot by 50 m or more). Steer it with waypoints used as per-axis thrust-sign switches. A waypoint coordinate is an offset from Lady: 0 on an axis keeps that axis charging at Lady, and +-100 (or +-150) forces full thrust in that sign. Use wp_radius 1 so the waypoint is never reached. Waypoints [] means charge at Lady on all axes.
- In the last ~10 s before the crossing the MPC brakes x by itself (u_x about -0.03). Plan for that.
## 2. Approach plan (this is what captured)
- At t=0 set Kkoz 0, wKOZ 1e4, buffer_extra 0, wU 1e-2. Soon after, set wL_pos 1 and terminal_factor 1.
- Win on the FIRST pass as an x-flyby at about 6.5-6.8 m/s. Never brake x. Null z first, then y, so all three reach zero at the x-crossing. Capture needs d_BL < 1 m (5 m is not enough). Do not plan a second pass: after an overshoot the Bandit runs about 640 m out and the return takes the rest of the clock.
## 3. Computing switches (n = 1.1314e-3 rad/s; relative = Bandit minus Lady)
- Crossing time T: solve x + vx*T + 0.5*a_x*T^2 = 0, with a_x about +0.03 (thrusting) and about -0.03 for the last ~10 s.
- y: rel y_ddot = u_y - 2n*vx_rel. While vx_rel is 5-7 m/s, the net y acceleration is about -0.044 when thrusting -y and about +0.016 when thrusting +y. Use the real numbers each time. Predictions held to about 0.5 m over 20-30 s.
- z: thrust against vz (offset sign = -sign(vz), e.g. [0,0,+-100]) until z and vz reach zero together, then clear the waypoint. After that z holds near 0 by itself.
- y bang-bang: pick the switch time ts so that y + vy*T + 0.5*a1*ts^2 + a1*ts*(T-ts) + 0.5*a2*(T-ts)^2 = 0. In the captures, y was braked, then re-aimed in several short sign flips.
- Terminal: stop with lady-within 90, then 45, then 22. At each stop compute y(T) = y + vy*T + 0.5*a*T^2 for both y signs, using a_x about -0.03 in T, and pick the sign with the smaller |y(T)|. Capture is checked on 0.2 s samples, about 1.3 m apart in x at 6.5 m/s, so aim for |y(T)| < 0.7 m (0.2 m is ideal).
## 4. The Guard (lqdg_defender)
- It acts like a PD on (Guard minus defender point) with kp about 1.5e-4, kv about 0.02, a time constant of about 80 s. The defender point sits between Lady and the Bandit. It is sluggish at first, but once it settles on the defender point (a few hundred seconds), a slow stop-at-Lady approach cannot leave it 80 m or more away.
- A fast first pass beat it: the Guard stayed 330 m or more back and the CBF never fired. A new start can put the Guard up to 150 m closer, so check d_BG before committing and keep the pass fast.
- After the capture pass, a far waypoint away from the Guard (e.g. [1000,0,0]) safely kept the Bandit clear.
## 5. Traps
- On the defaults (wKOZ 1e8, Kkoz 8) it held +x thrust and only braked after passing Lady. High wKOZ makes it flee +x from the predicted Guard. Set Kkoz 0 at t=0.
- Low wL_vel or high wL_pos makes it charge harder and overshoot further (Flights 1 and 2, 56 m misses).
- Do not put waypoints beyond where it would stop. A far loop waypoint sent it out to about 1.75 km, with no way back before 900 s.
- If the final sign check assumes +x thrust to the end, the pass misses by about 1.2 m (Flight 3). Account for the x braking in the last ~10 s.
