# Notes from earlier flights of this scenario

Written by earlier supervisors (same model, same briefing, same scenario and start state) at the end of their flights. Their numbers are from the real flight record; their explanations are their own guesses.

## Flight 1: d_BL_min 56.3 m, d_BG_min 65.3 m, no capture, not feasible (keep-out breached)

- Leg 1: set wL_vel to 0.5 so the Bandit would fly past Lady fast and outrun the Guard. It outran the Guard (Bandit-Guard distance stayed around 360 m), but it missed Lady by 56 m because of along-track (y) error. Braking came too late, and it overshot by about 650 m.
- Leg 2: the Guard shadowed the Bandit, matching its velocity, and ended up between the Bandit and Lady on the way back. I tried going around it with waypoints, first cross-track (+z) and then over the top, but the Guard climbed with the Bandit and stayed on the line to Lady.
- My mistake: at t=665, with the Guard 110 m away, I cut the keep-out cost (buffer 5, wKOZ 1e5) to dive straight at Lady. The Guard closed to 65 m before the safety filter recovered. After that I spent the rest of the flight evading at about 80 m.
- Lesson: the first pass needs a much tighter along-track aim, or a planned stop. Never weaken the keep-out cost when the Guard is under about 150 m away.

## Flight 2: d_BL_min 53.4 m, d_BG_min 70.1 m, no capture, not feasible (keep-out breached)

- First pass went almost the same as Flight 1: closest to Lady 53 m at t=230, then about 650 m of x overshoot. Raising wL_vel (up to 50) and cutting terminal_factor (to 1) did NOT stop the Bandit from holding +0.03 in x. Braking only began right after I dropped wKOZ from 1e8 to 1e4 (Guard was 357 m away at the time). The default keep-out cost probably pushes the Bandit away from a Guard behind it, so cut wKOZ by t of about 120 s while the Guard is far.
- The miss comes from y: by t=150 the Bandit has +1.6 m/s y velocity and about 60 m of y error, and with per-axis 0.03 m/s^2 that cannot be fixed before x arrives. Fix y and z early (t < 120 s), or slow x so lateral can converge. A pass-through capture needs all three axes to reach zero at the same moment.
- Guard (far mode) is a slow velocity-matcher. It stayed 355-430 m away for the whole first pass and turnaround, but it drifts back onto the Bandit-Lady line (about 250 m from Lady on the Bandit's side).
- On the return, d_BG closed 1.3-2.3 m/s once the Bandit sped up toward Lady. Below about 200 m the Guard engaged: z accel about 0.03-0.05, and it chased me up when I tried a +y/+z side-pass waypoint (Lady+[200,90,80], then [130,60,100]).
- The side-pass left me with +2 m/s z velocity, which made capture physically impossible with 265 s left. Lateral detours cost about 4*sqrt(d/0.03) s, so you cannot afford one late.
- The safety filter reported cbf_active 0.0 down to 85 m, and the Guard still breached to 70 m even after I set wKOZ 1e9 with cbf_k0 0.5 and cbf_k1 1. The CBF does not save you, so start fleeing (a waypoint away from the Guard) before d_BG reaches about 120 m.
- Suggestion: never overshoot. Go slower from the start (stay at or under about 3 m/s, wKOZ low early) so you arrive aligned while the Guard is still 300+ m back. Any second approach runs into the engaged Guard.

## Flight 3: d_BL_min 35.7 m, d_BG_min 128.5 m, no capture, not feasible

- The MPC keeps the per-axis accel at its limit and won't brake until the target is behind it. Raising wL_vel to 100, cutting wL_pos to 1 and setting Kkoz to 0 did not stop +0.03 in x. Braking started at once when I put a waypoint behind the Bandit, e.g. Lady+[-300,0,0] with wp_radius 1. Use that trick to brake on time.
- Waypoints that are reached get dropped, and the target falls back to Lady. A "hold" waypoint I passed within 1 m made the Bandit dive at Lady again (t about 600). Re-check every checkpoint.
- First pass: closest to Lady 35.7 m at t=240, Guard 330 m behind. y was still about 45 m off because the MPC kept +0.03 in y until t=110. Next time aim at Lady+[0,0,0] early and switch to a braking waypoint on y around t=60-80 (when y error is about 2x the stopping distance vy^2/0.06). A pass-through within 5 m on this first pass is the only real chance.
- After the pass the Guard fit a defender law well: it tracks 0.4*B + 0.6*L with velocity gain about 0.016/s and position gain about 1e-4. It sat on the Bandit-Lady line at d_BG of about 0.5-0.6 x d_BL, so a second approach can't capture without breaching. I held at about 290 m (d_BG 130-180) until the end and never breached.
- d_BG_min 128 m. Default wKOZ 1e8 with Kkoz 8 and buffer 60 made odd sideways and inward moves near 140 m, so I turned it off again.

## Flight 4: d_BL_min 2.0 m, d_BG_min 327 m, feasible, no capture

- Flight 4 got d_BL_min 2.0 m at t=232 and d_BG_min 327 m, feasible, no breach. It was one fast pass with x at full thrust the whole way and y and z steered by hand. Settings: wKOZ 1e4, wL_pos 3, wL_vel 100.
- A far waypoint gives you control of each axis separately: the MPC applies full 0.03 toward the sign of (waypoint - Bandit) on each axis. Start with [0,1000,-1000], which gives +x, +y and -z.
- z: switched to [0,1000,1000] at t=40, then [0,1000,0] at t=70. z settled at 0.1 m by t=92. Switch y to braking with [0,-1000,0] at t=92, then go to waypoint [] at t=156.6 (next_s accepts decimals). y stopped 0.6 m from Lady, with near-zero speed.
- Plan y with relative HCW: a_y = u_y - 2n*vx_rel (n=1.1314e-3), with vx_rel about 0.029*t. My hand predictions matched the flight within 0.1 m.
- The MPC's velocity reference seems to be zero (absolute, not Lady's velocity). So it lags Lady by about (wL_vel/wL_pos)*|v_Lady|. With 100/3 that was 3.5 m in y at t=180. Fix: wL_pos 10 plus waypoint [0,-1.5,0] with wp_radius 1. That left 2.0 m at the pass. For under 1 m, aim the y offset about 1 m lower, or lower the ratio earlier.
- After the pass, keep the Lady target (it brakes x on its own) until the Bandit stops about 690 m out (t about 445). Then station-keep with waypoints alternating [692,-8,0]/[720,-8,0] and wp_radius 1. The Guard settled about 0.6 x d_BL away (400-520 m) and never engaged.
- Budget: 32 checkpoints just covers 900 s at 30 s each. Don't waste checkpoints on 20 s steps late in the flight.

## Flight 5: d_BL_min 0.90 m, d_BG_min 327 m, CAPTURED

Flight 5: captured at t=232.8 (d_BL 0.90 m, d_BG_min 327 m), feasible, 12 checkpoints. I copied Flight 4 up to t=156.6: wKOZ 1e4, far waypoints [0,1000,-1000] -> [0,1000,1000] at 40.8 -> [0,1000,0] at 70 -> [0,-1000,0] at 92. y stopped 0.6 m from Lady.
Do not hand y to the Lady target at 156.6. With waypoints [] the MPC let y drift to +3.8 m by t=180, even with wL_pos 30 / wL_vel 3. The weight ratio is not what causes the lag.
Fly y bang-bang right through the pass instead. Relative y obeys a_y = u_y - 2n*vx_rel (2n = 2.2628e-3), and pass time comes from e_x = vx*T + 0.015*T^2. My hand predictions matched the flight to about 0.2 m.
continue --lady-within R works as a precise timer for switches shorter than 20 s (d_BL is about |e_x| late in the pass). I used it twice.
What I flew: at t=180, [0,-1000,0] until d_BL = 257.1 (t=190.4), then [0,1000,0]. At t=210.4 the prediction showed y would miss by -0.4 m, so I delayed the pass with [-1000,1000,0] (x brake, +y) until d_BL = 93.8 (t=217.4), then [0,1000,0] to capture.
Each switch loses about 0.2 s of thrust while the MPC changes over. The Guard never came within 326 m of the Bandit.
