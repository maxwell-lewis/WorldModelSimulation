# Notes from earlier flights of this scenario

Written by earlier supervisors (same model, same briefing, same scenario and start state) at the end of their flights. Their numbers are from the real flight record; their explanations are their own guesses.

## Flight 1: d_BL_min 140.4 m, d_BG_min 164.8 m, no capture, not feasible

No capture. Guard never broke the 80 m keep-out (closest 165 m) and the safety filter never had to step in.
- Plan: the PD Guard swings back and forth about the Bandit-Lady midpoint, barely damped, period about 444 s. So I set off-axis waypoints (sideways in y/z) to stay clear when it swung past, then planned to dive in while it was at the far end of its swing. The Guard passes went fine (165-200 m).
- What failed: the MPC came in too fast and did not brake. Pass 1 at t≈355 s missed Lady by 176 m and overshot by about 300 m.
- Recovery: raising wL_vel/wL_pos (up to 60/60, then 20/60) did make it brake and turn back. But on the second pass the controller pushed the Bandit in -z, away from the Guard, and z overshot. By t=685 s, turning z around needed about 236 s with only 215 s left, so capture was impossible. Best approach was 140 m.
- Lesson: set wL_vel high (about 20 or more) from the start of the dive, before the closing speed builds. The default 5/30 overshoots badly at about 7 m/s.

## Flight 2: d_BL_min 0.9 m, d_BG_min 146.8 m, CAPTURED, feasible

Captured at t=770 s (d_BL 0.93 m, closest Guard 147 m), but it used 31 of the 32 checkpoints, so start the final approach earlier.
The MPC only looks a few seconds ahead. Weights cannot make it brake on long approaches: even wL_pos=1 with wL_vel=100 accelerated at full 0.03 per axis until about 10*v metres from the target. In my flight that sent the Bandit about 570 m past Lady in x.
What worked was steering one axis at a time with a waypoint as a carrot. Put each waypoint axis at ±600 to force full thrust toward or away (braking) on that axis. Switch to braking when the remaining distance on that axis is about v^2/0.06, and check in every 20-25 s.
Once all axes are within about 10 m and below 1 m/s, set waypoints [] with wL_pos 30, wL_vel 100, terminal_factor 8. The MPC finished the capture cleanly from 9 m.
Once the Guard's passes go off-axis, the PD Guard ends up circling the B-L midpoint at 200-400 m and does not pass through it. After about t=380 it was no threat (later passes 147-200 m), so do not waste time on lateral hover points.
From t=0, brake x early: plan bang-bang so the Bandit arrives at Lady (about 830 m) with zero relative velocity around t=350-450 instead of overshooting.

## Flight 3: d_BL_min 1.0 m (reached Lady at t=360), d_BG_min 78.5 m, not captured, not feasible (keep-out breached)

Flight 3 reached d_BL 0.96 m at t=360 s using 17 checkpoints, but the Guard came to 78.5 m (keep-out breached), so it is scored not captured and not feasible.
Carrot bang-bang worked well: [600,600,0] from t=0, z to +600 at t=45, y to -600 at t=90, y back to 0 at t=135, x to -600 at t=162 (408 m left, closing 4.9 m/s, braking 0.031-0.033 m/s^2).
I started the x brake about 20 m early and stopped ~20 m short. To close the gap I set waypoints [] with lady-within 19, then the x brake carrot for 25 s, then terminal 30/100/8 from 8.5 m. Captured 24 s after that.
Timing was the trap. The Guard swings out past Lady (turned around near x~1480 at t~250) and comes back through the midpoint around t=355-360. At t=336 I worked out that its orbit about the midpoint would pass only ~76 m away.
My mistake: I cut buffer_extra from 60 to 20 for the last approach so the MPC would not dodge. The CBF engaged (59% of the time) but still let the Guard reach 78.5 m. Leave buffer_extra at 60 or raise it.
Better: capture before t~330. Brake x at about v^2/0.064 of remaining range, not earlier (with 400 m left at 4.9 m/s), and use lady-within stops to time the axis switches finely.
Otherwise wait until after the Guard's return pass (~t=370) and finish once it is heading away.

## Flight 4: d_BL_min 0.94 m, d_BG_min 163.5 m, CAPTURED

Flight 4: captured at t=459 s with d_BG_min 163.5 m, using 23 checkpoints. The safety filter never engaged. All the steering was done with ±600 carrot waypoints and buffer_extra stayed at 60.
I tracked the Guard as e = r_G - midpoint and computed L = e x de/dt (z part) at each check-in. Its closest pass at the midpoint crossing is about L/(0.01414*|e|max).
To grow L, thrust -y while e_x > 0 (about t=124-346), and brake x while e_y < 0 (before t~235). With this, L went from 1370 at t=124 to about 2200 by t=285.
Carrot schedule: [600,600,0] from 0 to 124, then [-600,-600,0] to 175. From 175 to 285 I alternated x between +600 and -600 every 22 s to coast, holding y at -600. Then y went to +600 at 285.
At the crossing (t~350) the Guard passed about 225 m off on the +y side. The Bandit was then about 60 m on Lady's -y side and 110 m short in x.
For the finish I used lady-within stops at 60, 40, 15 and 7 m to time the brakes. Brake x at v^2/0.055 (Coriolis weakens x braking while y is moving +) and brake y at v^2/0.064.
From 6.9 m at 0.75 m/s, setting waypoints [] with 30/100/8 captured in 9 s.
Do differently: start y braking around t=275 instead of 285 so the Bandit doesn't swing to -62 in y. That should bring capture to about t=420 and still beat the Guard's next crossing (about t=570).

## Flight 5: d_BL_min 0.96 m, d_BG_min 163.5 m, CAPTURED

Flight 5: captured at t=480 s, d_BG_min 163.5 m (the first Guard pass at t~105, which is the same in every flight that starts with [600,600,0]). 21 checkpoints, safety filter never engaged. The sim is deterministic: the same settings at the same times give the same states.
Carrots: [600,600,0] 0-120, [-600,-600,0] 120-175, then x alternated +/-600 (175-197 +, 197-229 -, 229-249 +, 249-270 -) while y stayed -600 until 270. Then [600,600,0] 270-290, [-600,600,0] 290-310, [600,600,0] 310-342, [-600,600,0] from 342.
The Guard turned around at t~248 (extreme ~680 m from the midpoint) and crossed the midpoint around t~355-360, about 200 m off on the +y side. The Bandit was then ~40 m on Lady's -y side, so that pass was harmless.
Mistake: the last +x burst (310-342) made the closing speed 2.34 m/s with 71 m left. The x brake only gives ~0.0285-0.030 m/s^2, so the Bandit overshot Lady by 22 m in x and needed ~80 s to come back (capture 480, not ~410). End that burst ~8-10 s sooner, or brake x once the remaining x is v^2/0.055.
y: braking from 270 still overshot to ~40 m on the -y side (y brake was only ~0.025 while vx_B was ~3 because of Coriolis). Brake y at about 260-265 instead.
Finish: [-600,0,0] then [600,0,0] with lady-within stops. From 6.5 m at <0.4 m/s, waypoints [] with 30/100/8 captured in 14 s.
