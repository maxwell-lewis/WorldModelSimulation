# Pilot notes for blind flights (any Guard), second edition

Extract for one specialist: only some sections of the full notes are included. A reference to a section
that is not in this file cannot be followed.

Sources: 25 flights by pilots who knew their (known-law) Guard; 8 blind reports against Guards fitting no known law
(R1-R8, G1); counts over 54 later blind flights. Every start is new: times and coordinates below are from those
starts; use the method, not the numbers. Tags: [flight] = pilot who knew the law; [R1]-[R8] = that blind flight;
[study] = counted across blind flights; [pilot guess]; [tool] = verified tool behaviour; [untested] = reasoned, not
flown. Keep the evidence with each rule: a rules-only version of these notes was misapplied and lost a flight (C3).
Scoring: inside 5 m with no breach is feasible; "captured" needs under 1 m (passes at 1.2, 1.4, 1.9, 2.0 and 4.2 m
were feasible, not captured). Aim for a dead-centre pass. Checkpoint cap 32; 4 turns per checkpoint.

## What wins [study]: one coordinated flyby, plus watching the Guard
21 blind flights with the first edition: 20 feasible, 19 captured. Nearly all won the same way: one committed fast
flyby arriving at about 215-250 s while the Guard, which started 440-750 m behind the Bandit, was still 125-400 m
back. That worked against all five known laws and a norm-capped interceptor. 17 blind flights without notes named
the Guard well but only 1 was feasible. Identification alone does not win; the controller method (A) does. You
need both, because some Guards reach the Lady at the same moment as your flyby, or run you down first (G2, G5).

## A. Controller physics (holds against any Guard)

A1. The MPC is a greedy per-axis bang-bang pursuer with a few seconds of lookahead: at large errors it thrusts +-0.03
m/s^2 per axis toward sign(target - Bandit) whatever the weights (wL_pos 1 / wL_vel 100 held full thrust until ~10*v m
out; wU 1e-2 still saturated) [flight, all five laws]. It does not plan braking; each axis overshoots on its own.
A2. A waypoint is a per-axis thrust-sign switch [flight, every capture; R3-R8]. Put each axis of the waypoint far
beyond the Bandit (offsets +-100 to +-1500 m; blind pilots used +-1000) with wp_radius 1 so it is never reached.
A waypoint behind the Bandit on an axis = full braking on that axis; it is the only brake that worked every time
(weights alone failed in at least 7 flights, F1). Clear or flip it at the next checkpoint. A reached waypoint is
dropped and the target falls back to Lady: a "hold" point passed within 1 m made the Bandit dive at Lady again
[flight]. Never use a far waypoint to turn around at high speed: two flights went out to 1.35 and 1.75 km and never
got back [flight]. A far +x waypoint held to the crossing stops the MPC braking x by itself at the end [R6, R7].
A3. Offset 0 on an axis (waypoint coordinate = Lady's, or waypoints []) means "chase Lady" on that axis. It holds an
axis only once that axis's error and velocity are both near zero: z then stayed on Lady's z for the rest of the
flight [flight; R5-R8, after rest-to-rest z switches]. It does not hold y: y drifted 3.5-3.8 m off before a pass
[flight], ~7 m [R5], and 10 m in 22 s while Lady drifted 1.2 m/s in x [R8]. Keep y under sign control.
A4. Braking distance per axis at 0.03 m/s^2 is v^2/0.06. Check it against remaining range on EVERY axis at EVERY
checkpoint; late y and z overshoots cost one whole flight [flight]. CORRECTED by R8: the x brake depends on the sign
of vy_rel (A5 term 2n*vy_rel): 0.0265 while vy_rel was +2.5 m/s, 0.033 once it went negative [R8]; 0.0285-0.030 with
y moving + [flight]; 0.030-0.032 [R5]. R8 braked at x_rel -444 m, 5.26 m/s and overshot Lady's x by ~19 m: use
v^2/0.055 when the coupling opposes the brake (vy_rel > 0 for a -x brake). Otherwise v^2/0.06: R5 braked at -448 m,
5.27 m/s, stopped 2 m short; a pilot braking at 408 m, 4.9 m/s stopped ~20 m short and advised v^2/0.064 [flight].
y brake was only ~0.025 while vx_rel ~3 m/s [flight].
A5. Orbital coupling in Lady-relative coordinates, n = 1.1314e-3 /s, 2n = 2.2628e-3 /s [flight-verified]:
  y'' = u_y - 2n*vx_rel        x'' = u_x + 3n^2*x_rel + 2n*vy_rel
At vx_rel 5-7 m/s the y term is -0.012 to -0.015 m/s^2 (sign follows vx_rel), so net y accel was about -0.044
thrusting -y and +0.016 thrusting +y. Closing 800 m in x removes ~1.8 m/s from vy_rel (= -2n * x closed). Rel x
accel under full thrust rose 0.028 -> 0.034 over a run-in [flight]; 0.031 early and 0.026-0.027 late as vy_rel went
negative [R6]. Hand predictions with these terms matched flights to 0.1-0.5 m over 20-30 s [flight], 0.03 m of y
over 25 s [R6], 0.1-0.4 m over 20-45 s with 10 s midpoint integration [R7]. Over a long run-in the y push is large:
R1 planned y against a ~105 m Coriolis push.
A6. Flyby timing: with x at full thrust, pass time T solves e_x = vx*T + 0.015*T^2. From rest, a full-thrust run-in
of d metres takes sqrt(d/0.015) s and arrives at ~0.03*T m/s (one start family: ~830 m -> pass near 230 s at
6.5-7.2 m/s; blind passes came at ~6.4-6.5 m/s [R4, R7]). Predict y at the pass as y + vy*T - 2n*integral(x_rel -
x_rel0)dt +- 0.015*T^2 for the thrust sign held, and pick y signs that zero it; dy = 0.03*(T^2/2 - s^2) for "-y then
+y for the last s seconds". Typical sequences: z -/+ rest-to-rest nulled by t = 51-152 s, then offset 0; y +/- (or
+/-/+) right through the pass, with vy_rel -0.6 to -2 m/s at the crossing [R4, R6, R7]. CORRECTED: the MPC brakes x
by itself (u_x = -0.03) in the last ~10 s only when x is targeting Lady; then plan the last ~10 s with a_x ~ -0.03 (a
pilot who assumed +x to the end missed by 1.2 m [flight]). With a far +x waypoint it does not brake [R6, R7].
A7. Timing switches: `continue --lady-within R` is the precise timer (late in a pass d_BL ~ |e_x|). CORRECTED:
next_s has a 20 s minimum; a y switch was missed by ~10 s that way and the pass ended at 1.4 m [R2]. Time anything
under 20 s with --lady-within (stops used: 117/40, 90/45/22, 100.6 m). Count one 0.2 s step of lag per change; trims
then landed as predicted [R3]. A --lady-within 1 stop fires before capture is registered; one more continue ends it.
A8. Trimming a lateral miss on a flyby [flight; R3, R4, R6, R7]:
  (1) x-brake trim (moves the crossing time, so y at the crossing moves by vy_pass * delay): x deficit =
      0.06*brake_s*tau_left; delay = deficit/vx. Used: ~2 s [R3]; 5.0 s at ~35 s + 3.6 s at ~17 s before the pass
      removed +3.3 m [R6]; 4 s + 4 s at ~30 and ~25 s moved y ~0.6 m each, dead-centre pass [R7]; 2.2 s bought ~1.3 s
      of pass time [flight]. If short on y, delay the pass this way.
  (2) Lateral pulse: aim slightly long on y, because a short -y pulse fixes long (dy ~ -0.06*pulse_s*tau_left):
      2.4 s -y ~18 s before the pass [R4]; 2.4 s -z [R3]; 1.0 s at tau 19 s + 0.8 s at tau 7 s -> 0.08 m [flight].
  (3) Make final trims at tau 5-20 s, where 0.2 s quantisation is ~0.1 m. Capture is sampled every 0.2 s, ~1.3 m
      apart in x at 6.5 m/s: a pass is safe only with |y| and |z| under ~0.7 m at the crossing.
Large lateral errors cannot be fixed late: wL_pos 1-5 will not remove a 10-15 m lateral error; a lateral detour costs
about 4*sqrt(d/0.03) s [flight / pilot estimate].
A9. Rendezvous finish (stop at Lady). CORRECTED by R8: waypoints [] with wL_pos 30, wL_vel 100, terminal_factor 8
works only when every axis is within ~7-10 m, slow, and Lady is not drifting fast: captured in 9-24 s from 6.5-9 m
[flight, four flights], 22 s from within 7 m and under 0.35 m/s [R5]; failed at 12 m with Lady drifting 1.2 m/s in x
(x went straight through Lady, y did not improve) [R8]. With Lady drifting fast keep every axis under sign control
to the end, e.g. the slow-crossing finish (G7).
A10. The classic failure, against every law: an early fast run with high wL_pos, low wL_vel (300/0.1, 200/0.5) saturates
all axes, x arrives first, the pass misses by 52-56 m at ~6.4-7 m/s; 500-970 m of overshoot and a return that eats the
clock (530-840 s) [flight, 6 flights]. Fix: null y and z first, then time x so all three axes cross together.
A11. The MPC's velocity reference appears to be zero absolute velocity, not Lady's; Lady drifts ~1.2-2 m/s late in a
flight, so hold points lag and drift [pilot guess, two flights + R8]. The sim is deterministic: A5/A6 predictions
are reliable; `propagate --seconds N` gives thrust-free drift of all three craft (Lady's drift, a coasting Guard).

## F. Open questions and contradictions

F1. Do weights brake? Some said yes (pd: wL_vel/wL_pos 60/60; "wL_vel 100 with wL_pos 1-10 brakes reliably"); others,
against every law, saw high wL_vel fail on long approaches. Rear waypoints braked at once in every flight that tried.
F2. Does default wKOZ 1e8 make the MPC flee the Guard and refuse to brake? Claimed against four laws; but one pilot saw
no change from wKOZ 1e5 alone, and two captures flew default wKOZ. Unproven; the waypoint trick works either way.
F3. Cause of y lag behind Lady: wL_vel/wL_pos ratio (3.5 m at 100/3) vs not (3.8 m at 30/3); R8 blames A11 with Lady
drifting fast. Agreed fix: keep y under bang-bang control.
F4. Waypoint as bias vs stop target: a 30-60 m bias was advised; a -100 bias overshot ~300 m in y. Both are A2: a far
value means sustained full thrust until you change it, so switch it at the next checkpoint.
F5. Checkpoints: the cap is 32 (an old note said 25); 32 x 30 s is 960 s. Rendezvous captures used 21-31.
F6. "Commit early" [R4, R6, R7] vs "let it go first" [R5, R8]. Resolved by condition (G5): commit when the race check
passes and the Guard is not due at Lady at your pass; let a Lady-racer go first when it fails or the racer is due at
Lady with you. R8: "commit early would have failed here, because my run-in was longer".
F7. Lady-racer braking: R5 saw it saturated until distance to Lady ~38 x closing speed, then braking at 0.05; R6's
racer braked only briefly (t = 197-207 s) and re-accelerated to 10.3 m/s. Open: forecast its Lady arrival from its
observed motion each checkpoint, not from either rule.
F8. No flown method avoided the early breach by a barely damped 0.05 per-axis chaser that fails the race check (R1).
Open; see G5 (d).
