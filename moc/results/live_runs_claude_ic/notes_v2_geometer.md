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

## W. Watching the Guard (every flight; costs 3-4 turns in total)
W1. Why [study]. In 8 of the 21 flights the Guard changed law at 80-100 s (known law to another known law, or to
the interceptor). Those pilots ran guard_fit once, in the first 25 s; 1 of 8 noticed. One reported "motion matched
pd the whole flight" while the residual had gone from 0 to 30-88 mm/s^2 after the change. All 8 still captured
only because the Guard was far behind whatever law it flew: geometry, not skill; a change to a Lady-racer or fast
chaser (G2) after the first check would have gone unseen. Pilots without notes re-ran guard_fit ~3 times per
flight and named the Guard and its changes correctly almost every time.
W2. Cost [tool]. One guard_fit = one of the 4 turns a checkpoint allows (fit + set_controller + continue fits).
W3. First fit: after the first checkpoint (blind pilots ran it at t = 23-26 s). Keep that segment short and safe:
start the lateral (z, y) bang-bang every plan needs anyway (A2, A6). Do not classify an unknown Guard on this fit
alone: a Lady-racer looks exactly like a chaser for the first ~60 s [R5].
W4. Re-run guard_fit:
  (a) after every ~3 checkpoints of new history (60-90 s at 20-30 s per checkpoint), so that one fit lands after
      the 80-100 s window where changes were seen [study];
  (b) before committing to the final run-in or a dodge (the race check G4 needs the current type);
  (c) whenever the Guard departs from your forecast: d_BG closing faster or slower than predicted, its y or z
      settling on a different point than its type predicts (G3), its thrust jumping or dropping, a brake or
      re-acceleration its type does not explain, its velocity turning toward you or toward Lady;
  (d) after each pass and before any second approach.
W5. What counts as a change. A fit describes only the history it saw; read the latest window, not the first label.
  - Known law: the best law's residual rises from ~0 to above ~1 mm/s^2 (seen: 0 -> 30-88), or a different law
    drops to ~0 [study, tool].
  - Unknown Guard: it scores above 1 on every law in every window (seen 14.5-148), so its best-fit label means
    nothing. A change is a change of behaviour (G2/G3): a new target (your y/z vs Lady's), a new mean or max
    thrust, a new response to your thrust flips or brakes. R5's z stopped fitting its model at ~290-320 s.
W6. On a change, before the next continue, recompute: the race check (G4) from current d_BG and closing speed;
where the Guard will be at your pass (behind you, at Lady, or beyond her); whether C3 now applies (a chaser within
~200 m and closing); and whether to keep the flyby or switch to dodge-and-return (G5, G6).

## B. Identifying the Guard

B1. guard_fit [tool]: recovers the Guard's thrust and reports per window the RMS mismatch (mm/s^2) against pd, lqdg,
lqdg_defender_a0.3, lqdg_defender_a0.7, lqdg_hybrid_a0.3, plus best_fit, mean thrust, max per-axis thrust. True law
~0.000; wrong laws ~10-125. A Guard outside the list scores > 1 on every law in every window (seen 14.5-148, best
labels lqdg 25 or defender_a0.3 45-53, meaningless). A tie at ~0 between lqdg_hybrid_a0.3 and lqdg_defender_a0.3 is
expected: identical until the hybrid enters intercept mode (Guard-Bandit under 200 m while closing faster than 0.5
m/s; back to defender mode above 300 m). Read a tie as "defender now, may chase when I get close".
B2. Thrust cap: guard_fit mean 86.6 with max 50 per axis = 0.05 m/s^2 per axis [R5-R8], stronger than the Bandit's
0.03. R3's Guard was capped near 0.05 on the vector norm instead (G2). When to run guard_fit: section W.
B3. What each known law does physically [flight, pilots who knew their Guard; their in-head gain fits disagreed]:
- pd: steers toward the Bandit-Lady midpoint, barely damped: swings through the midpoint with a period of ~444 s, out
  past Lady (one extreme ~680 m from the midpoint). Passes at midpoint crossings were 147-225 m off, one 78.5 m
  (breach). Once its swings go off-axis it circles the midpoint at 200-400 m.
- lqdg: chases the Bandit and ignores Lady. Closes ~1-2.4 m/s and lags; after you overshoot it overshoots too, then
  trails 130-200 m behind on your return. It herded one Bandit out to ~2 km and pinned another at 150-230 m.
- lqdg_defender (a0.3, a0.7): slow, underdamped tracker of a point on the Bandit-Lady line. It started behind and
  stayed 280-350 m+ behind through a first pass near 230 s; it settles on your line to Lady (~0.6 of the way from
  Bandit to Lady; overshoots 50-100 m, swings 100-130 s; closing ~1.3 m/s). Once settled, nobody got closer than
  ~130 m to Lady without it in the way.
- lqdg_hybrid_a0.3: the a0.3 defender far out (355-430 m away during the first pass); below ~200 m it engaged with z
  accel 0.03-0.05 m/s^2, chased a side-pass and climbed with the Bandit to stay on the line to Lady.
B4. imagine [tool]: a learned world-model planner (not your controller) flies 60-180 s from the current state against a
learned Guard model you name and returns a threat timeline (closest approach and when, d_BL then, max closing speed,
first time inside 300/150/80 m). Max 4 per flight, one turn each. Used 18 times in 54 blind flights; its one clearly
useful role was forecasting a chaser's closing speed [study] (lead-pursuit model: ~4.2 m/s, matched [R4]). It
forecasts the type you name: on a Lady-racer that model said inside 150 m by t ~217 at ~4.9 m/s [R5].

## G. Guards outside the known five (from blind reports R1-R8)

G1. The eight flights (start distances = Guard behind the Bandit, at rest; "-" = not reported):
| R  | Behaviour type              | Start d_BG | Method                          | Result (time)          | min d_BG |
| R1 | barely damped chaser        | ~700 m     | straight flyby, later return    | 0.9 m (736 s), breach  | 15.0 m   |
| R2 | Lady-racer                  | -          | pass after it overshot          | 1.4 m (281 s) feasible | 166.9 m  |
| R3 | norm-capped lead pursuer    | -          | flyby + full lateral excursions | 1.0 m (251.6 s) capt.  | 125.3 m  |
| R4 | per-axis lead-pursuit chaser| behind     | committed fast flyby            | 0.2 m (235 s) capt.    | 264.5 m  |
| R5 | Lady-racer                  | ~640 m     | z dodge, let it pass, return    | 0.9 m (371.8 s) capt.  | 139.1 m  |
| R6 | Lady-racer                  | 746 m      | committed fast flyby + x trims  | 0.4 m (214.2 s) capt.  | 174.6 m  |
| R7 | per-axis lead-pursuit chaser| 645 m      | committed fast flyby + x trims  | 0.2 m (218.2 s) capt.  | 125.8 m  |
| R8 | Lady-racer                  | 661 m      | y+z dodge, let it pass, return  | 0.9 m (416.2 s) capt.  | 138.7 m  |

G2. Behaviour types seen:
- Lady-racer [R2, R5, R6, R8]: saturated 0.05 per axis, steers for Lady and ignores the Bandit (R5 rough fit: PD toward
  Lady, kp ~2.8e-3, kv ~0.1, near critical damping). Its y and z settle on Lady's within ~100-130 s; it races along x
  through Lady at 7.6-10.7 m/s (crossing ~258 s in R5, overtaking the dodging Bandit at ~233 s in R5 and R8), then
  brakes at ~0.05 and overshoots 570-730 m beyond her; in R2 it swung back from ~550 s and settled on Lady. Danger: it
  arrives at Lady on Lady's y/z line, exactly where your flyby is going. Closing on you 2.7-4.2 m/s [R6].
- Per-axis lead-pursuit chaser [R4, R7]: 0.05 per axis from behind, nearly along your approach line, same thrust signs
  as yours for ~100 s; closing 0.2 -> 3.2 m/s by the pass [R4]; 0.6/1.7/2.9/3.6/4.3 m/s at t 23/69/119/165/192 [R7].
  Brakes onto YOUR y and z, and eases x when you brake.
- Norm-capped lead pursuer [R3]: ~0.05 m/s^2 on the vector norm; early thrust mostly along x; from ~170 s part of it
  followed the Bandit's lateral y/z moves, which took thrust off x and flattened its closing rate.
- Barely damped saturated chaser [R1]: 0.05 per axis, often all three saturated; ran the Bandit down from 700 m behind
  in ~214 s, braked only inside 80 m, reached 15 m at ~234 s; then swung like a pendulum (~150 m on the far side, back
  to 52 m at ~490 s, then through Lady to ~215 m beyond her). Faster than the race check's fit (G4).
G3. In-flight tests that told them apart (first ~60 s they look alike [R5]; answers came by ~110-145 s):
- Lateral target test: keep your y (or z) off Lady's, or carry it past Lady's, and watch where the Guard settles. Racer:
  braked y onto Lady's y (197 m) not the Bandit's (229 m) [R6]; braked y from t ~112 while the Bandit was still pulling
  away in +y [R8]; braked z onto Lady's z while the Bandit was above and pulling away [R5]; ran z full toward Lady's z,
  coasted ~1.2 m/s, braked onto it, never followed the Bandit off-line [R8]. Chaser: kept thrusting y past where a
  Lady-matcher would brake, then braked onto the Bandit's y with partial thrust (t ~125-145) [R7]. If your z already
  equals Lady's, z tells you nothing.
- Thrust-flip test: flip a lateral sign. When the Bandit flipped to -y at t = 60, the racer's y stayed +0.050, so it was
  not a lead pursuer using the Bandit's acceleration [R5].
- Brake test: the chaser eased x when the Bandit braked near d_BG 220 m (C3) [R7]. Cap test: guard_fit mean 86.6 /
  max 50 per axis = per-axis cap [R5-R8]; a pursuer whose closing flattens when you run y and z at full thrust is
  norm-capped [R3].
G4. Race check (Guard behind you, starting at rest) [R8, checked on R7]: d_BG(t) ~ d_BG0 - 0.011*t^2; it fit R7 to 4 m
and R8 to 3 m up to t = 112. A straight flyby is safe only if (d_BG0 - 80)/T_pass^2 > 0.011. Computed on the reports:
R6 666/214^2 = 0.0145 (flew, 174.6 m); R7 565/218^2 = 0.0119 (flew, 125.8 m, predicted ~122 m); R8 581/243^2 = 0.0098
(dodged); R5 560/255^2 = 0.0086 (dodged); R1 620/246^2 = 0.0102 (flew straight, breached at 15 m). Limits: R1's chaser
closed faster than the fit (700 m in ~214 s), so the check is not conservative for that type; at R6's pass it
predicted ~242 m vs 174.6 m actual; and for a racer the real question is its arrival at Lady (G5). Recompute at every
fit (W6) with the current d_BG, closing speed and pass time; treat values near 0.011 as marginal.
