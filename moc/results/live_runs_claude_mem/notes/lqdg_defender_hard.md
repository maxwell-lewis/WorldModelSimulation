# Notes from earlier flights of this scenario

Written by earlier supervisors (same model, same briefing, same scenario and start state) at the end of their flights. Their numbers are from the real flight record; their explanations are their own guesses.

## Flight 1: d_BL_min 56.3 m, d_BG_min 199.2 m, no capture, not feasible

- No capture. Closest Bandit-Lady approach 56.3 m. No keep-out breach: Guard never came closer than 199 m.
- Plan was a fast flyby (wL_pos 300, wL_vel 0.1). Guard is slow and underdamped (my in-head fit: kp about 5.6e-5, kv about 0.004), so it stayed about 340 m behind. But the MPC had only been closing x and left about 88 m of y error, too late to fix at that speed. It passed 56 m off at about 7 m/s.
- My mistake: after the pass I set a turnaround waypoint, and the MPC sped up toward it instead of braking. Bandit overshot to about 1.35 km. A second flyby did not fit in the time left, and the Guard was sitting between Bandit and Lady by then. I flew out the clock safely.
- Lesson: for a flyby, get the lateral axes onto the Lady's line early, or use a moderate wL_vel. Never use a waypoint to turn around at high speed.

## Flight 2: d_BL_min 178.3 m, d_BG_min 94.5 m, no capture, not feasible

- No capture. Closest approach to Lady was 178 m, worse than flight 1's 56 m. No keep-out breach: the Guard never came closer than 94.5 m.
- Holding back so the Guard would overshoot and leave did not work. The Guard is only lightly underdamped (it overshot by about 50-100 m, and each swing took about 100-130 s). It kept settling back onto my line to Lady, about 0.6 of the way from me. Holding just burned time and checkpoints.
- The MPC behaves like a bang-bang pursuer and does not plan braking. Whichever axis has the smaller error arrives first at about 2 m/s and overshoots by about 100 m. That happened in y at t=100 and in x at t=455; the x overshoot cost me the race to Lady.
- Waypoints seem to track zero absolute velocity, not the Lady's. Lady drifts about 1.5-2 m/s (+x, -y) by late flight, so hold points lag and drift. wL_vel 100 with wL_pos 1-10 does brake reliably.
- Checkpoints run out: 32 x 30 s is under 900 s, and the flight finishes on its own after about t=800. Use 30 s steps from the start.
- Best chance: one committed approach early (t < 250), while the Guard is still behind you; it starts 1.4 km from Lady and closes only about 1.3 m/s on you.
- Before the run-in, zero your lateral velocity with high wL_vel so the error points mostly along one axis (equal x/y errors also work). Arrive at 2-4 m/s.
- Do not do a slow rendezvous or loiter: once the Guard settles at its target point, you can't get much closer than about 130 m.

## Flight 3: d_BL_min 4.2 m, d_BG_min 196.6 m, FEASIBLE (inside 5 m, no breach), not captured (capture needs < 1 m)

Flight 3 got d_BL_min 4.2 m and d_BG_min 197 m, so it was feasible by the 5 m rule, but it was not a capture (that needs under 1 m). It was one flyby at t=240 s.
The MPC is a greedy per-axis bang-bang pursuer. wL_vel (even 100 with wL_pos 1) and a waypoint did not make it brake x at 5 m/s. Only the sign of each axis's error matters.
The trick that works: a far waypoint gives you per-axis thrust signs. A target behind you in x and below you in y, e.g. [-600,-200,0], means x brakes and y pushes toward the Lady. That gives full per-axis control in 20-30 s blocks.
My mistake: weights of 100/3 to 100/15 early on let y and z bang through the Lady line (y overshot about 75 m). x then arrived first, and full x braking only cut the miss to 4.2 m.
Do differently: use the waypoint trick from t=0. Hold y and z at the Lady's offset, give x full thrust, then time the x brake so all axes cross together at about t=230-240 (Guard was still 280 m behind).
After the pass, leave on the far side, e.g. waypoint about [700,-1000,0] with wp_radius 1 so it is never reached. The Guard trails at 200-360 m and is no threat. A second pass would have to go through the Guard.
Use --lady-within 5 near the pass to stop exactly at closest approach.

## Flight 4: d_BL_min 0.38 m, d_BG_min 334 m, CAPTURED

Flight 4 captured at t=232 s (d_BL_min 0.38 m, Guard never closer than 334 m) using 12 checkpoints. Settings: wL_vel 20, everything else default, wp_radius 1.
I used the waypoint-sign trick from t=0. The x offset stayed +1500 (full +x thrust) the whole flight, and I only changed the signs of the y and z offsets (+-500 to push, 0 to hold).
z: full -z for 0-40 s, then full +z for 40-80 s, then offset 0. The MPC then held z exactly on the Lady's z for the rest of the flight. Offset 0 only works once error and velocity are both near zero.
y: the main trap is Coriolis coupling. In Lady-relative coordinates, d(vy_rel)/dt = -2n*vx_rel + uy, with 2n = 0.002263. Closing 800 m in x takes about 1.8 m/s out of vy_rel. Offset 0 in y does not work: the MPC thrusts toward the Lady line and ignores the coupling.
Method: at each checkpoint, solve for the x pass time T (rel x accel about 0.03). Predict y_rel at T as y + vy*T - 2n*integral(x_rel - x_rel0) dt, then choose the y thrust signs that zero it. Bang-bang -y for t1, then +y for s: dy = 0.03*(T^2/2 - s^2).
y sequence: + for 0-80 s, - for 80-130 s, + for 130-155 s, 0 for 155-175 s (it overshot), - for 175-214.4 s, + for 214.4 s to the pass.
Use --lady-within to stop at exact switch times (I used 117 m and 40 m) instead of fixed 20 s steps. That is what got the lateral error under 0.4 m at a 6.8 m/s pass.

## Flight 5: d_BL_min 0.61 m, d_BG_min 323 m, CAPTURED

Flight 5 captured at t=236 s (d_BL_min 0.61 m; the Guard was never closer than 323 m) using 16 checkpoints. Settings: wL_vel 20, wp_radius 1, a single far waypoint used only to set thrust signs, x offset +1500 the whole way (apart from one brake).
z: -500 for 0-40 s, +500 for 40-80 s, then 0. That left about 1.5 m of error, which the MPC then held at exactly 0.
y: -y for 60-115 s, then +y to the end. Each check-in I re-solved y_rel(T) = y + vy*tau - 2n*integral(x_rel - x0) + 0.015*tau^2. Rel x accel is not constant: it rises from 0.028 to 0.034 (Bandit 3n^2 x + 2n vy terms), so I used a(t) = 0.03 + 3n^2(xB - xL) + 2n(vyB - vyL), averaged.
Two correction knobs, timed with --lady-within (I worked out the d_BL at the switch time by hand): x brake (offset -1500) to delay the pass when y is short (2.2 s at t=165 bought about 1.3 s), and a short -y pulse to cut y when it is long (dy = -0.06*d*tau_left).
Final trims: a 1.0 s -y pulse at tau=19 s, then 0.8 s at tau=7 s, left a predicted 0.08 m miss. The flight passed at 7.2 m/s, and the next step (0.2 s later) registered the capture.
Aim slightly long on y, so a -y pulse can fix it; being short needs an x brake instead. Make the last trims late (tau 5-20 s), when 0.2 s of quantisation is only about 0.1 m.
The --lady-within 1 stop fires before the capture is registered; one more continue ends the flight.
