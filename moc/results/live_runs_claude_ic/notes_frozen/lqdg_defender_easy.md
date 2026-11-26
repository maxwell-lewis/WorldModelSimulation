# Notes from earlier flights of this scenario

Written by earlier supervisors (same model, same briefing, same scenario and start state) at the end of their flights. Their numbers are from the real flight record; their explanations are their own guesses.

## Flight 1: d_BL_min 56.4 m, d_BG_min 356.0 m, no capture, not feasible

- No capture. Bandit got no closer to Lady than 56 m. No keep-out breach: Guard never came within 356 m, the CBF never fired.
- Plan was to outrun the Guard, which started behind the Bandit and responds slowly. I raised wL_pos to 200 and cut wL_vel to 0.5. The MPC then saturated every axis, which built up a large y and z overshoot. At t=230 the Bandit passed Lady about 56 m off, still at about 6.4 m/s relative.
- The MPC would not brake. A high wKOZ (1e8) seemed to make it run in +x from where it predicted the Guard. I lowered wKOZ to 1e6 and raised wL_vel to 50, which got it braking. Then I added a loop waypoint ([550,-60,250], later moved out to [880,-150,300]) so the return would come back around the Guard. The MPC accelerated toward the waypoint again, and the Bandit went out to about 1.75 km. With x thrust capped at 0.03 and HCW radial drift pushing outward, it could not get back before 900 s.
- Lesson: with low wL_vel this MPC charges at its target and does not plan to brake. Keep wL_vel at 5 or more, and do not put waypoints beyond where it would stop. The better line was probably a controlled approach to roughly 150 m, then a fast lateral dash while the Guard lags behind its defender point.

## Flight 2: d_BL_min 55.9 m, d_BG_min 143.6 m, no capture, not feasible

- No capture again. Same first pass as Flight 1: 55.9 m at t~230, about 6.4 m/s relative. The Guard stayed at 143 m or more and the CBF never fired. After that pass nothing got closer than about 150 m.
- On defaults (wKOZ 1e8, Kkoz 8) the MPC held +x thrust all the way in and only braked after it passed Lady. Changing wL_vel to 12, then wL_pos/wL_vel to 10/100, then wKOZ to 1e5 did not change that. It braked once I set Kkoz=0 (with wKOZ 1e4 and buffer 0 in the same change), but by then it was already past Lady.
- Later, with Kkoz=0, it still charged and never braked before passing Lady, at 60/8, 20/40 and even 1/100 with terminal_factor 30. It acts like an undamped bang-bang oscillator: 826 m in, about 640 m out the other side, back in, overshoot again. Each axis overshoots on its own, so the axes are never all near zero together and every pass misses by 50 m or more.
- The Guard is sluggish but not exploitable later. From the flight numbers it acts like a PD on (Guard minus defender point) with kp about 1.5e-4 and kv about 0.02, a time constant around 80 s. Once it closes on the defender point (by about t=400), a stop-at-Lady approach can't leave it 80 m away.
- The real chance is the FIRST pass, while the Guard is still 350 m or more behind. At t=0 set Kkoz=0 and low wKOZ, then work only on making that pass hit within 5 m (a flyby counts). The miss comes from y: it reaches zero early and overshoots. Try a waypoint that delays y, or re-aim at checkpoints from t=120 to 200.
- Don't plan on a second pass. After the overshoot the Bandit went about 640 m out, and returning took the rest of the clock.

## Flight 3: d_BL_min 1.2 m, d_BG_min 328.9 m, FEASIBLE (inside 5 m, no breach), not captured (capture needs < 1 m)

Flight 3: d_BL_min 1.2 m at t~231, d_BG_min 329 m, feasible. But the record still says captured=false, so the recorder apparently needs under 1 m, not 5 m. Aim for a dead-centre pass.
At large errors the MPC thrusts ±0.03 on each axis toward its target whatever the weights (wU 1e-2, wL_pos 1 still saturated). So I used a waypoint as a per-axis thrust-sign switch: offset 0 on an axis keeps it charging at Lady, ±100 forces full thrust that way. With wp_radius 1 the waypoint is never reached.
Timeline that worked: t=0 Kkoz 0, wKOZ 1e4, buffer 0, wU 1e-2. t=20 wL_pos 1, terminal 1. t=40 wp [0,0,100] brakes z. t=70 clear (z settles about 0). t=90 [0,-150,0] brakes y. t=140 clear. t=170 [0,100,0]. t=192 [0,-100,0]. Stop with --lady-within 70.
Plan y with the Coriolis term: rel ÿ = u_y - 2n·vx_rel, with n = 1.1314e-3. That adds about -0.012 to -0.015 m/s^2 while vx_rel is 5-7 m/s, so net y accel is about -0.044 thrusting -y and +0.016 thrusting +y. My predictions held to about 0.5 m over 20-30 s.
x is never braked: it is a flyby at about 6.8 m/s, crossing Lady's x at t~231 (solve x_rel = v t + 0.015 t^2). z holds itself at 0 once settled. The Guard stays 330 m or more behind and the CBF never fired.
To get under 1 m: at the 70 m stop (t=220.8) y_rel was 9.37 and vy_rel -0.756, giving about -0.7 m predicted at the crossing, and the actual miss was 1.2 m. Stop again at about 25 m and fine-tune y with a short sign flip, or aim the t=192 switch about 0.5 s earlier.
After the pass, a far waypoint ([2000,0,0], then [1000,0,0]) took the Bandit safely away from the Guard for the rest of the clock.

## Flight 4: d_BL_min 0.91 m, d_BG_min 329 m, CAPTURED

Flight 4 CAPTURED at t=231.4 (d_BL_min 0.91 m, d_BG_min 329 m, CBF never fired). I repeated Flight 3's timeline exactly up to t=192; the sim is deterministic, so the states matched.
After setting [0,-100,0] at t=192 I stopped at --lady-within 90 (t=217.8), then 45 (t=224.6), then 22 (t=228.0), and re-chose the y sign at each stop.
Trap: from about t=222 the MPC brakes x (u_x = -0.03) on its own. Flight 3 assumed +x thrust to the end, which is probably why it missed by 1.2 m. Plan the last ~10 s with a_x of about -0.03.
At t=224.6 (rel x -43.9, vx 6.62, y 6.17, vy -0.93), staying on -y predicted a -1.05 m miss, so I switched to [0,100,0] (+y, net about +0.012-0.015).
At t=228.0 (rel x -21.6, vx 6.51, y 3.08, vy -0.89, about 3.34 s to crossing), the prediction was +0.19 on +y and -0.13 on -y. I picked [0,-100,0] and it captured.
Capture is checked on 0.2 s samples, and at 6.5 m/s the samples are about 1.3 m apart in x, so a pass is safe when |y| at the crossing is under about 0.7 m.
Next time: copy this whole timeline, including the 224.6 and 228.0 switches. Before the record step, a far waypoint is not needed: the flight ends at capture.

## Flight 5: d_BL_min 0.91 m, d_BG_min 329 m, CAPTURED

Flight 5 CAPTURED at t=231.4 (d_BL_min 0.91 m, d_BG_min 329 m, CBF never fired), 12 checkpoints, 23 turns. I copied Flight 4's timeline exactly.
The sim is deterministic: every checkpoint state matched Flight 4 to the printed digit (217.8, 224.6, 228.0 stops).
Exact sequence: t=0 set Kkoz 0, wKOZ 1e4, buffer_extra 0, wU 1e-2; next 20. t=20 wL_pos 1, terminal_factor 1; next 20. t=40 wp [[0,0,100]], wp_radius 1; next 30.
t=70 waypoints []; next 20. t=90 [[0,-150,0]]; next 25, then next 25 with no change. t=140 []; next 30. t=170 [[0,100,0]]; next 22.
t=192 [[0,-100,0]]; continue next 30 lady-within 90 (stops 217.8, no change); next 20 lady-within 45 (stops 224.6) -> set [[0,100,0]].
Next 20 lady-within 22 (stops 228.0) -> set [[0,-100,0]]; next 20 -> capture at 231.4.
Checkpoints with no change (t=115, t=217.8) do not perturb anything. Just replay this list. No need for propagate calls.
