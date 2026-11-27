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

## C. Safety rules for any Guard

C1. Never weaken the keep-out (wKOZ, buffer_extra, CBF gains) with the Guard under ~150 m [flight]: keep-out cut at
Guard 110 m -> 65 m breach; buffer_extra 60 -> 20 on a final approach -> 78.5 m breach (CBF active 59%); wKOZ 1e4
held while the Guard came in -> 77.9 m; buffer 20 near the end -> 71 m.
C2. The CBF does not save you; move before d_BG ~120 m [flight]: cbf_active 0.0 down to 85 m, then a 70 m breach with
wKOZ 1e9, k0 0.5, k1 1; CBF held 100% at wKOZ 1e8, k0 4, k1 20 and still breached at 71 m; k0 5, k1 20 could not stop
a breach at 1.5 m/s closing. Against a 0.05 m/s^2 chaser, inside 80 m the filter was active 90-100%, did not keep it
out (it reached 15 m) and pushed y off 37 m, so the pass missed by 42 m [R1]. Before the Guard gets close set wKOZ
1e8+ and cbf_k1 10-20, and start leaving (waypoint away from the Guard) early.
C3. Trailing-Guard braking rule. Condition: the Guard is behind you, roughly on your approach line, within ~150-200 m,
and closing. Then do NOT brake for a stop at Lady: braking is thrust toward the Guard. Evidence [flight]: a rear-
waypoint brake on a return with the Guard trailing 130-200 m -> it closed at 1.3-1.7 m/s and reached 80 m with Lady 64
m away (breach 71 m). Two pilots who had the rule without its evidence braked with the Guard trailing close: Lady
23.6 m / Guard 70 m and 5.7 m / 68 m (both breaches). Pilots with the evidence on the same starts: 2.7 m / 93 m and
0.93 m / 143 m. Instead brake earlier and farther out so the Guard trails at 200 m+ (1.94 m pass with the Guard
190-200 m behind), or fly through at ~4-5 m/s with no terminal braking. Short x-brake trims at d_BG ~220 m did not
breach: R7's chaser eased x too (vx 10.6 -> 9.8) and the pass came at 125.8 m.
C4. Lateral dodge of a passing Guard: put ~100 m+ perpendicular to its relative velocity. 86-110 m let it pass with no
CBF firing (min 85.7, 80.1 m); a 65 m offset at 1.5 m/s closing breached [flight]. Against a racer overtaking at
10.7 m/s, 140 m to the side gave 139.1 m and 138.7 m with the CBF never firing [R5, R8].
C5. Do not plan on a second approach against a chasing or line-holding Guard: every return met a Guard trailing,
settled on the line, or engaged (pinned at 130-230 m, or breaches) [flight, three laws]. After a pass that is not under
1 m, leave on the far side with a far waypoint (wp_radius 1); the Guard then trailed 180-360 m [flight]. Exception: a
Lady-racer that has overshot sits 275-730 m beyond Lady, and returns then worked (G6) [R2, R5, R8].
C6. wKOZ low (1e4-1e5) while the Guard is beyond ~300 m was harmless [flight]; wKOZ 1e5 all flight was harmless when
the Guard never came within 125-139 m [R5-R8]; buffer_extra cut 60 -> 20 at d_BG ~320 m kept the keep-out terms from
bending the aim, CBF never fired [R7]. The breaches came from holding them low once the Guard was under ~150 m.

## D. Tactics per known law (apply once guard_fit identifies it, and re-check per W)

D1. pd -> rendezvous between midpoint crossings: all four pd successes stopped at Lady (captures at 459, 480, 770 s;
one reached 0.96 m but breached) [flight]. Far-waypoint bang-bang (A2), brake per A4, finish per A9, buffer_extra 60+
(C1). Crossings are the danger: with e = r_G - midpoint and L = z-part of (e x de/dt), closest pass at a crossing ~
L/(0.01414*|e|max); thrusting to add angular momentum took L 1370 -> ~2200 and the next crossing passed 200-225 m off.
Capture before a crossing or after it has crossed and is heading away (one start: crossings ~355-360 and ~570 s).
D2. lqdg -> one slow, well-aimed pass, y and z nulled first; never brake toward the trailing Guard (C3). The four fast-
or-braked attempts failed (52, 51, 11, 49 m); the 1.94 m pass came on a slow return with the Guard 190-200 m behind
[flight]. Be at vx_rel ~2-3 m/s early in the run-in; bias the lateral waypoint against a known lateral error well
before the pass. wKOZ 1e8 made the MPC flee a Guard 300 m+ away [pilot guess]; use 1e4-1e5 while it is far, 1e8+ and
cbf_k1 10-20 before 150 m. After the pass, a far waypoint with wL_vel 0.1 and wKOZ 1e10 kept it at 180-250 m. But a
coordinated fast flyby (all axes timed, A6) arriving while lqdg was still far behind won in the blind flights [study];
the fast failures above were uncoordinated A10 runs. Fly the flyby when the race check (G4) passes, else the slow pass.
D3. lqdg_defender (either blend) and lqdg_hybrid in defender mode -> one committed fast flyby early, while the Guard
is still far behind. All five captures (0.38-0.91 m) came this way with the Guard 323-334 m off; all eight passes were
0.38-4.2 m with the Guard 197-334 m off [flight]. Far-waypoint sign control from the first checkpoint, z first (A3),
x at full thrust, y bang-bang right through the pass (A5/A6), switches by --lady-within (A7), trims per A8. Do not
loiter: it settles on your line and you cannot get closer than ~130 m [flight]. Knob sets that worked: (a) Kkoz 0,
wKOZ 1e4, buffer_extra 0, wU 1e-2, then wL_pos 1, tf 1; (b) wL_vel 20; (c) wKOZ 1e4, wL_pos 3, wL_vel 100. Exit per C5.
D4. lqdg_hybrid: the same flyby, but a chaser once you are within ~200 m of it and closing (B1); its two breaches came
from closing on it on a return and from a side-pass it chased. On the tie, plan as D3; apply C3 if d_BG nears 200-300 m.

## E. A Guard that changes law

E1. Seen [study]: in 8 of 21 flights, at 80-100 s, known law to known law or to the norm-capped interceptor; only
re-fitting catches them (W). The first edition's guess that a new law "may be stronger" was right: every Guard
outside the five used 0.05 m/s^2 against the Bandit's 0.03 (B2, G2).
E2. After a change, re-plan from the new type, not the old timeline: run W6, then G4/G5 for the new type. A known law
switching to chasing near you is the hybrid pattern (B1); apply C2/C3 at once. If the new behaviour fits no type,
assume the worst of G2: it chases at 0.05 per axis and holds your line if you loiter [untested].
E3. After each pass re-check d_BG trend, the Guard's place relative to the line, clock vs return (A10), checkpoints.

## G. Guards outside the known five (from blind reports R1-R8)

G5. When the fast flyby is safe, and what to do when it is not:
  (a) Check passes with margin and the Guard is not due at Lady at your pass -> commit early to one flyby, all axes
      under sign control, x full to the crossing, no terminal braking [R4, R6, R7; study: nearly all 19 captures].
      "Waiting would have let the stronger chaser close in" [R4].
  (b) Lady-racer due at Lady within your pass window (R5: forecast ~257 s, actual ~258, pass planned ~255) or the check
      fails against a racer -> let it go first: dodge-and-return (G6) [R5, R8]; or pass after it overshoots [R2].
  (c) Check fails against a norm-capped pursuer -> fly y and z bang-bang excursions at full thrust (costs no x thrust,
      per-axis limit); its closing flattens. Straight race projected a breach near 231 s vs a pass near 250 s; with
      excursions it passed 125 m behind [R3].
  (d) Check fails against a per-axis chaser -> no flown solution [R1]. Untested options: dodge laterally 100 m+ (C4)
      before d_BG ~120 m and wait until its swing carries it beyond Lady (R1's late capture came with the Guard ~200 m
      beyond Lady), or leave and accept a later pass. Do not fly into it trusting the CBF (C2).
  (e) Guard between you and Lady -> a ~100 m+ lateral offset (C4) before the run-in, not a dive past it [untested].
G6. Dodge-and-return against a Lady-racer [R5, R8; both racers overtook at ~233 s]:
  1. Keep x at full thrust toward Lady while the racer comes up behind.
  2. Carry a lateral overshoot instead of nulling it: R5 flew +z 70 s then -z 70 s, peak 147 m at t ~220; R8 kept +y and
     +z past Lady's, peaks +122 m y and +77 m z at t ~217-227. Aim for ~140 m off its line at the overtake (C4): it
     passed 140 m to the side (R5: dx 3 m, dz 140 m; R8: at 10.7 m/s), CBF never firing at wKOZ 1e5.
  3. Brake x with a rear waypoint around x_rel -444 to -448 m at 5.26-5.27 m/s, using A4's coupling-corrected distance
     (R5 stopped 2 m short; R8, vy_rel +2.5, overshot 19 m).
  4. Return laterally with rest-to-rest switches timed by --lady-within: R5 flipped to +z when z_rel = vz^2/0.06 (t =
     289.8, --lady-within 100.6), z ~0 at t ~355; R8 landed z within 0.7 m, then offset 0 held z.
  5. Finish while the racer brakes 400-730 m beyond Lady (G7). R5 captured at 371.8 s in 18 checkpoints; R8 at 416.2.
G7. Finishes:
  Worked: fast flyby at ~6.4-6.5 m/s, far +x waypoint to the crossing, no terminal braking, x-brake and lateral trims
  per A8: 0.2 m [R4, R7], 0.4 m [R6], 1.0 m [R3]. A9 from within 7 m, under 0.35 m/s: 22 s [R5]. Slow crossing with
  Lady drifting: rest-to-rest on y with x thrusting steadily, x crossing ~0.7 m/s just as y reached 0, from ~8-10 m,
  captured 23 s later [R8]. Late return after a swinging chaser passed ~200 m beyond Lady: keep-out terms relaxed (it
  was far, C6), every axis's sign switched by hand, y planned against the ~105 m Coriolis push, a 12 s x brake trimmed
  y to ~0.2 m -> 0.9 m [R1, flight already breached].
  Failed: a pass with the Guard inside 80 m (CBF pushed y 37 m, 42 m miss) [R1]; A9 at 12 m, Lady drifting 1.2 m/s [R8];
  offset 0 on y [R5, R8]; a y switch timed by next_s under 20 s (x-brake recovery -> 1.4 m, feasible only) [R2].
