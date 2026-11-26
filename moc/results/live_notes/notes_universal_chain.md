# Pilot notes for blind flights (any Guard)

Compiled from 25 earlier flights (5 Guard laws x 5 flights). Those pilots knew their Guard's law and flew one fixed
start; you do not know the law and your start is new. Absolute times and coordinates below are from those starts
and are labelled as such: use the method, not the numbers. Each rule keeps its evidence; an earlier rules-only
version of these notes was misapplied and lost a flight (see C3). Tags: [flight] = measured in a real flight
record, [pilot guess] = a pilot's explanation, [tool] = verified tool behaviour given to us.
Scoring seen in those flights: inside 5 m with no breach was scored feasible, but "captured" needed under 1 m
(passes at 1.2, 1.9, 2.0 and 4.2 m were feasible, not captured). Aim for a dead-centre pass. Checkpoint cap is 32.

## A. Controller physics (holds against any Guard)

A1. The MPC is a greedy per-axis bang-bang pursuer with a few seconds of lookahead. At large errors it thrusts
+-0.03 m/s^2 on each axis toward the sign of (target - Bandit), whatever the weights [flight, all five laws]:
even wL_pos 1 / wL_vel 100 held full thrust until about 10*v metres from the target; wU 1e-2 and wL_pos 1 still
saturated. It does not plan braking. Each axis overshoots on its own, so axes are rarely all near zero together.
A2. A waypoint is therefore a per-axis thrust-sign switch [flight, used in every capture]. Put each axis of the
waypoint far beyond the Bandit (pilots used +-100, +-500, +-600, +-1000, +-1500 m offsets) to force full thrust that
way; use wp_radius 1 so it is never reached. A waypoint behind the Bandit on an axis = full braking on that axis;
it is the only brake that worked every time (weights alone failed in at least 7 flights, see F1). Clear or flip it
at the next checkpoint. A waypoint that IS reached is dropped and the target falls back to Lady: a "hold" point
passed within 1 m made the Bandit dive at Lady again [flight]. Never use a far waypoint to turn around at high
speed: the MPC accelerates toward it (two flights went out to 1.35 and 1.75 km and never got back) [flight].
A3. Offset 0 on an axis (waypoint coordinate equal to Lady's on that axis, or waypoints []) means "chase Lady" on
that axis. It holds an axis well only once that axis's error and velocity are both near zero (z then stayed on
Lady's z for the rest of the flight) [flight]. On y it does not hold during a fast closing, because the MPC ignores
the Coriolis coupling (A5), and with waypoints [] y drifted 3.5-3.8 m off before a pass [flight].
A4. Braking distance per axis at 0.03 m/s^2 is v^2/0.06. Check it against the remaining range on EVERY axis at
EVERY checkpoint; late y and z overshoots cost one whole flight [flight]. Effective brake is weaker than 0.03 when
coupling opposes it: x brake gave 0.0285-0.030 (pilots used v^2/0.055 for x while y moves +), y brake only ~0.025
while vx_rel ~3 m/s [flight]. One rendezvous pilot started the x brake at 408 m left and 4.9 m/s, ~20 m early,
stopped ~20 m short, and advised braking at v^2/0.064 [flight].
A5. Orbital coupling in Lady-relative coordinates, n = 1.1314e-3 /s, 2n = 2.2628e-3 /s [flight-verified]:
  y'' = u_y - 2n*vx_rel        x'' = u_x + 3n^2*x_rel + 2n*vy_rel
At vx_rel 5-7 m/s the y term is -0.012 to -0.015 m/s^2 (sign flips with the sign of vx_rel), so net y accel was
about -0.044 thrusting -y and +0.016 thrusting +y. Closing 800 m in x removes ~1.8 m/s from vy_rel (it equals
-2n * x distance closed). Rel x accel under full thrust rose 0.028 -> 0.034 over a run-in. Hand predictions with
these terms matched flights to 0.1-0.5 m over 20-30 s [flight, three pilots].
A6. Flyby timing: with x at full thrust, pass time T solves e_x = vx*T + 0.015*T^2. From rest, a full-thrust
run-in of d metres takes sqrt(d/0.015) s and arrives at ~0.03*T m/s (illustration, one start family: ~830 m ->
pass near 230 s at 6.5-7.2 m/s). Predict y at the pass as y + vy*T - 2n*integral(x_rel - x_rel0)dt +- 0.015*T^2
for the thrust sign held, and pick y signs that zero it; one pilot used dy = 0.03*(T^2/2 - s^2) for "-y then
+y for the last s seconds". The MPC brakes x by itself (u_x = -0.03) in roughly the last 10 s before crossing:
plan the last ~10 s with a_x ~ -0.03; a pilot who assumed +x to the end missed by 1.2 m [flight].
A7. Timing switches: `continue --lady-within R` is a precise timer (late in a pass d_BL ~ |e_x|); next_s takes
decimals. Pilots stopped at e.g. 117/40 m, 90/45/22 m, 257.1/93.8 m to flip y signs or start brakes. Each switch
loses ~0.2 s of thrust while the MPC changes over. A --lady-within 1 stop fires before the capture is registered;
one more continue ends the flight [flight].
A8. Trimming a lateral miss on a flyby [flight, two captures]: (1) aim slightly long on y, because a short -y pulse
fixes long (dy ~ -0.06*pulse_s*tau_left); (2) if short, delay the pass with an x brake (2.2 s of x brake bought
~1.3 s of pass time); (3) make final trims late, tau 5-20 s before crossing, where 0.2 s of quantisation is ~0.1 m
(final trims of 1.0 s at tau 19 s and 0.8 s at tau 7 s left a predicted 0.08 m miss). Capture is sampled every
0.2 s, ~1.3 m apart in x at 6.5 m/s, so a pass is safe only with |y| and |z| under ~0.7 m at the crossing.
Large lateral errors cannot be fixed late: with wL_pos 1-5 the MPC will not remove a 10-15 m lateral error by
itself; a lateral detour costs about 4*sqrt(d/0.03) s [flight / pilot estimate].
A9. Rendezvous finish (stop at Lady): once every axis is within ~10 m and below 1 m/s, set waypoints [] with
wL_pos 30, wL_vel 100, terminal_factor 8; this captured in 9-24 s from 6.5-9 m in four flights [flight].
A10. The classic failure, seen against every law: an early fast run with high wL_pos and low wL_vel (300/0.1,
200/0.5, wL_vel 0.5) saturates all axes, x arrives first and the pass misses by 52-56 m at ~6.4-7 m/s with y off;
then 500-970 m of overshoot, and the return leg eats the rest of the clock (one return used 530-840 s) [flight,
6 flights]. Fix: null y and z first, then time x so all three axes cross together.
A11. The MPC's velocity reference appears to be zero absolute velocity, not Lady's; Lady drifts ~1.5-2 m/s late in
a flight, so hold points lag and drift [pilot guess, two flights]. The sim is deterministic: unchanged checkpoints
do not perturb the state, and predictions from A5/A6 are reliable.

## B. Identifying the Guard

B1. guard_fit [tool]: recovers the Guard's thrust and reports per window the RMS mismatch (mm/s^2) against pd,
lqdg, lqdg_defender_a0.3, lqdg_defender_a0.7, lqdg_hybrid_a0.3, plus best_fit, mean thrust, max per-axis thrust.
True law ~0.000; wrong laws ~10-125. A Guard outside the list scores > 1 on every law in every window. A Guard
that changes law shows ~0 for one law early and a different law (or none) later. A tie at ~0 between
lqdg_hybrid_a0.3 and lqdg_defender_a0.3 is expected: they are identical until the hybrid enters intercept mode
(Guard-Bandit under 200 m while closing faster than 0.5 m/s; it returns to defender mode above 300 m). Read a
tie as "defender now, may become a chaser when I get close". Needs one flown checkpoint; costs one turn.
B2. When to run it: after the FIRST checkpoint (keep that first segment short and safe, e.g. lateral alignment
per A3/A6, which every plan needs anyway). Re-run (i) before committing to the final run-in, (ii) whenever
d_BG starts closing unexpectedly or the Guard leaves the place its law predicts, (iii) after each pass, and (iv)
before any second approach. Budget: 4 turns per checkpoint, so guard_fit + set_controller + continue fits.
B3. What each law does physically [flight, from the pilots who knew their Guard]:
- pd: steers toward the Bandit-Lady midpoint and is barely damped: it swings back and forth through the midpoint
  with a period of ~444 s, out past Lady (one extreme ~680 m from the midpoint). Its passes at midpoint crossings
  were 147-225 m off, but one crossing came to 78.5 m (breach). Once its swings go off-axis it circles the
  midpoint at 200-400 m. Raw-motion signature: large slow oscillation centred between you and Lady.
- lqdg: chases the Bandit and ignores Lady. Closes ~1-2.4 m/s and lags; after you overshoot it overshoots too
  (keeps its old velocity), then trails you 130-200 m behind on your return. It herded one Bandit out to ~2 km
  and pinned another out at 150-230 m. Signature: velocity aimed at you, d_BG shrinking regardless of Lady.
- lqdg_defender (a0.3 and a0.7): slow, underdamped tracker of a point on the Bandit-Lady line. In early flights it
  started behind the Bandit and stayed 280-350 m+ behind through a first pass near 230 s; it settles onto your
  line to Lady (pilots saw it ~0.6 of the way from Bandit to Lady; overshoots of 50-100 m, swings of 100-130 s;
  closing ~1.3 m/s on you). Once settled, nobody got closer than ~130 m to Lady without it in the way.
- lqdg_hybrid_a0.3: identical to the a0.3 defender far out (a slow velocity-matcher 355-430 m away during the first
  pass, drifting back onto the line ~250 m from Lady on the Bandit's side). Below ~200 m it engaged: z accel
  0.03-0.05 m/s^2, it chased a side-pass and climbed with the Bandit to stay on the line to Lady.
- Thrust levels: the notes give none except the hybrid's 0.03-0.05 in intercept; use guard_fit's mean/max thrust.
- Pilots' in-head gain fits of the defender-type Guards disagree (kp 1.5e-4 / kv 0.02, 5.6e-5 / 0.004,
  1e-4 / 0.016): use guard_fit, not these.
B4. imagine [tool]: a learned world-model planner (not your controller) flies 60-180 s from the current state
against the learned Guard model you name and returns predicted outcome and a threat timeline (closest approach
and when, d_BL then, max closing speed, first time inside 300/150/80 m). Max 4 per flight, 15-90 s wall, one turn
each. Use it (a) to confirm a hypothesis: run the model guard_fit points to and compare its timeline with what
the Guard then does; (b) to forecast when that Guard type reaches 150 m and 80 m relative to your planned pass;
(c) on an unknown Guard, to bracket: run lqdg (the chaser) and lqdg_defender. Its models carry no blend weight,
so treat its timings as approximate for a defender, and remember it forecasts that Guard type, not your settings.
`propagate --seconds N` gives thrust-free drift of all three craft (useful for Lady's drift and a coasting Guard).

## C. Safety rules for any Guard

C1. Never weaken the keep-out (wKOZ, buffer_extra, CBF gains) when the Guard is under ~150 m. Evidence [flight]:
keep-out cut at Guard 110 m -> 65 m breach; buffer_extra 60 -> 20 on a final approach -> 78.5 m breach (CBF active
59% of the time); wKOZ 1e4 held while Guard came in -> 77.9 m; buffer 20 near the end -> 71 m.
C2. The CBF does not save you; move before d_BG ~120 m. Evidence [flight]: cbf_active 0.0 down to 85 m, then a 70 m
breach with wKOZ 1e9, cbf_k0 0.5, k1 1; CBF held 100% at wKOZ 1e8, k0 4, k1 20 and still breached at 71 m; k0 5, k1 20
could not stop a breach at 1.5 m/s closing; k0 2, k1 3 was "too soft". Before the Guard gets close set wKOZ 1e8+
and cbf_k1 10-20, and start leaving (waypoint away from the Guard) early.
C3. Trailing-Guard braking rule. Condition: the Guard is behind you, roughly on your approach line, within
~150-200 m, and closing. Then do NOT brake for a stop at Lady: braking is thrust toward the Guard, and it closes
the gap. Evidence [flight]: rear-waypoint brake on a return with the Guard trailing 130-200 m -> it closed at
1.3-1.7 m/s and reached 80 m with Lady 64 m away (breach 71 m, Bandit shoved 48 m past Lady). Two later pilots who
had the rule without its evidence braked with the Guard trailing close: closest Lady 23.6 m with Guard 70 m, and
5.7 m with Guard 68 m (both breaches). Pilots who kept the evidence on the same starts: 2.7 m / Guard 93 m and
0.93 m / Guard 143 m. What works instead: brake earlier and farther out so the return is slow and the Guard trails
at 200 m+ (one pass reached 1.94 m with the Guard 190-200 m behind and x braking itself at ~80 m); or accept a
fly-through at ~4-5 m/s with no terminal braking.
C4. Lateral dodge of a passing Guard: brake along the line to the Guard and put ~100 m perpendicular to its
relative velocity. 86-110 m of offset let it pass with no CBF firing (min 85.7 m, 80.1 m); a 65 m offset at 1.5
m/s closing breached [flight].
C5. Do not plan on a second approach. Against chasing and line-holding Guards every return met a Guard trailing,
settled on the line, or engaged (pinned at 130-230 m, or breaches) [flight, three laws]. After a successful-but-not-
under-1-m pass, leave on the far side with a far waypoint (wp_radius 1); the Guard then trailed 180-360 m [flight].
C6. wKOZ low (1e4-1e5) while the Guard is beyond ~300 m was reported harmless; the breach came from holding it
low once the Guard was under ~150 m [flight].

## D. Tactics per known law (apply only after guard_fit identifies it)

D1. pd -> rendezvous, timed between midpoint crossings. All four pd successes stopped at Lady (captures at 459,
480, 770 s; one reached 0.96 m but breached). Method: bang-bang each axis with far waypoints (A2), switch to
braking at v^2/0.06 with coupling corrections (A4), finish per A9. Keep buffer_extra at 60 or more (C1). Watch
the Guard's swing: its crossings of the midpoint are the danger. One pilot tracked e = r_G - midpoint and
L = z-part of (e x de/dt); predicted closest pass at a crossing ~ L/(0.01414*|e|max), and grew L by thrusting to
add angular momentum (in that start: -y while e_x > 0, brake x while e_y < 0), taking L from 1370 to ~2200; the
next crossing passed 200-225 m off. Capture before the next crossing, or wait until it has crossed and is heading
away. Illustration (one start): first pass of the Guard ~105 s, crossings ~355-360 s and ~570 s.
D2. lqdg -> one slow, well-aimed pass, y and z nulled first; never brake toward the trailing Guard (C3). Evidence
[flight]: the four fast-or-braked attempts failed (52, 51, 11, 49 m); the 1.94 m pass came on a slow return with
the Guard 190-200 m behind. Pilot advice: be at vx_rel ~2-3 m/s early in the run-in (one start: by ~150 s); bias
the lateral waypoint against a known lateral error well before the pass. wKOZ 1e8 made the MPC flee a Guard 300 m+
away, which kept x thrusting [pilot guess]; 1e4-1e5 is fine while it is far, 1e8+ and cbf_k1 10-20 before 150 m.
If you overshoot, dodge it laterally (C4) and come back slowly with it trailing at 200 m+. After the pass, a far
waypoint with wL_vel 0.1 and wKOZ 1e10 kept it at 180-250 m.
D3. lqdg_defender (either blend) and lqdg_hybrid in defender mode -> one committed fast flyby early, while the
Guard is still far behind. All five captures (0.38-0.91 m) came this way, with the Guard 323-334 m
off at the pass; all eight passes were 0.38-4.2 m with the Guard 197-334 m off [flight]. Method: far-waypoint sign control from the first checkpoint; settle z first (A3), keep
x at full thrust, fly y bang-bang right through the pass using A5/A6, time the switches with --lady-within (A7),
trim per A8. Do not hand y to the Lady target before the pass (A3). Do not loiter or hold back to make it
overshoot: it settles on your line and you cannot get closer than ~130 m [flight]. Knob sets that worked: (a)
Kkoz 0, wKOZ 1e4, buffer_extra 0, wU 1e-2, then wL_pos 1, terminal_factor 1; (b) wL_vel 20, rest default;
(c) wKOZ 1e4, wL_pos 3, wL_vel 100. After the pass, leave on the far side (C5); with the Lady target held, one
Bandit stopped ~690 m out and the Guard sat 400-520 m away, never engaging.
D4. lqdg_hybrid specifically: the same flyby, but the far-mode Guard is a threat once you are within ~200 m of it
and closing (B1). The two keep-out breaches against it came from closing on it on a return and from a side-pass
it chased. If guard_fit shows the hybrid/defender_a0.3 tie, plan as D3 and treat the Guard as a chaser (C3) if
d_BG ever approaches 200-300 m.

## E. Unknown Guard or a Guard that changes law (untested; reasoned, not flown)

E1. Common structure of the five laws: each steers toward a point on the Bandit-Lady segment (Lady-side blend,
midpoint, or the Bandit itself); observed closing speeds were 1-2.4 m/s; the line-holders
settle on your line to Lady if you wait; the chaser follows you and trails after a pass. Untested inference:
a new law is likely to be some mix of "hold the line" and "chase", and may be stronger than any of these.
E2. Observe at each checkpoint: d_BG and its rate; where the Guard sits relative to the Bandit-Lady line (fraction
of the way, perpendicular offset); whether its velocity points at you, at Lady, or at a point between; guard_fit's
mean and max thrust per window and whether the best (non-matching) law changes between windows.
E3. Assume conservatively: (i) it will hold your line if you loiter, so delay costs you (D3 lesson); (ii) it will
chase when you are close, so C3 applies from the first moment it is within ~200 m and closing; (iii) its thrust
can be at least guard_fit's observed max. Run imagine with lqdg and with lqdg_defender to bracket when a chaser vs
a line-holder would reach 150 m; plan to finish before the earlier of the two.
E4. Commit when: lateral axes are nulled or on a solved bang-bang plan, the Guard is beyond ~300 m and not between
you and Lady, and the forecast has your pass before the Guard's first time inside 150 m. Prefer the single fast
flyby (it needs no braking, so C3 cannot bite) unless the Guard is already between you and Lady; then make a
lateral offset of ~100 m+ (C4) before the run-in rather than diving past it.
E5. Law change: re-run guard_fit after every pass and whenever motion breaks the current law's pattern (sudden
thrust jump, change of target point). If later windows match a new law, switch to that law's tactics; if none,
fall back to E3. A switch to chasing near you is the hybrid pattern (B1); treat it with C2/C3 at once.
E6. After each pass re-check: d_BG trend, the Guard's position relative to the line, remaining clock vs the
return cost (A10), and checkpoints left (cap 32; 31 of 32 were used in one rendezvous capture, all 32 in another).

## F. Open questions and contradictions between the source notes

F1. Do weights brake? Some pilots said yes (pd: raising wL_vel/wL_pos to 60/60 made it brake; one defender pilot:
"wL_vel 100 with wL_pos 1-10 does brake reliably"; lqdg: "MPC wants velocity ~2*(wL_pos/wL_vel)*error per axis").
Others, against every law, found high wL_vel did not brake x on long approaches. Stronger evidence: rear
waypoints braked at once in every flight that tried; weights may help only on small or lateral errors.
F2. Does the default wKOZ 1e8 make the MPC flee the Guard and refuse to brake? Claimed by pilots against lqdg,
both defender blends and the hybrid (braking began after wKOZ 1e4 in one flight). But one defender pilot saw no
change from wKOZ 1e5 alone (only with Kkoz 0 too), and later still could not brake with Kkoz 0; and two defender
captures flew default wKOZ with the waypoint trick. Mechanism unproven; the waypoint trick works either way.
F3. Cause of y lag behind Lady: one pilot blamed the wL_vel/wL_pos ratio (3.5 m at 100/3); the next flight on the
same start drifted 3.8 m at 30/3 and said the ratio is not the cause. Agreed fix: keep y under bang-bang control.
F4. Waypoint as bias vs stop target: lqdg pilots advised biasing the waypoint 30-60 m against a lateral error; a
later lqdg pilot overshot ~300 m in y with a -100 bias and said a waypoint is a stop target. Both are A2: a far
value means sustained full thrust until you change it, so only use it if you will switch at the next checkpoint.
F5. pd: one pilot said the Guard was "no threat after its passes go off-axis, do not waste time on lateral hover
points"; another breached at 78.5 m at a midpoint crossing. Both true for their timing; crossings are the risk.
F6. Defender settling point: pilots reported ~0.6 of the way from Bandit to Lady and d_BG ~0.5-0.6 of d_BL; these
are rough reads of underdamped motion. Trust guard_fit's law label over them.
F7. Checkpoint budget: one pilot wrote that 32 x 30 s is under 900 s; 32 x 30 s is 960 s, and the cap is 32 (an old
note said 25; wrong). Either way, budget checkpoints: every capture by rendezvous used 21-31.

## G. Lessons from blind flights against Guards that fit no known law (appended after each flight)

Each entry is one blind pilot's own report: what the Guard looked like, then what decided the flight.
Match your Guard to an entry by its observed behaviour (guard_fit fits no law in all of these).

G1. Result 0.9 m to Lady but Guard reached 15.0 m (keep-out breached; reached Lady only at t = 736 s).
Guard seen: none of the five laws (guard_fit residuals 22-90 mm/s^2 in every window). Thrusts up to 0.05 m/s^2 on
each axis, often saturated on all three. Aggressive, barely damped chaser: ran the Bandit down from 700 m behind,
braked only once inside 80 m, reached 15 m at t ~ 234 s. Then swung like a pendulum: out to ~150 m on the far
side, back to 52 m at t ~ 490 s, then through Lady to ~215 m beyond her.
Lesson: the early flyby was a race the Bandit could not win: Guard closed 700 m in ~214 s, the pass was due at
~246 s. Inside 80 m the safety filter (active 90-100%) pushed y off by 37 m, so the first pass missed by 42 m; the
CBF did not keep the Guard out and only spoiled the aim. The late capture came by relaxing keep-out terms,
switching each axis's thrust sign by hand, planning y against a ~105 m Coriolis push, and timing the pass for when
the Guard's swing had carried it ~200 m beyond Lady; a 12 s x brake near the end trimmed y to ~0.2 m.

G2. Result 1.4 m to Lady, Guard never closer than 166.9 m (feasible, not under 1 m).
Guard seen: none of the five laws (residuals 35-125 mm/s^2, every law, every window). Saturated 0.05 m/s^2 per
axis, heading for Lady rather than the Bandit. Matched Lady's y and z within ~100 s, then raced through Lady on
x at ~7.6 m/s relative and overshot ~580 m. From t ~ 550 s it swung back on x, damped, and settled on Lady. No
sign of chasing the Bandit.
Lesson: the Guard's overshoot gave a window after t ~ 240 s with the Guard on the far side. A planned y switch
was missed by ~10 s (next_s has a 20 s minimum), leaving y long; recovered by braking x so y and x crossed Lady
together: 1.4 m pass at t ~ 281 s with the Guard ~275 m beyond Lady. Parked ~1.2 km out afterwards; the Guard
never came within 1 km.

G3. Result 1.0 m to Lady (captured, t = 251.6 s), Guard never closer than 125.3 m.
Guard seen: none of the five laws (residuals 14.5-137 mm/s^2). ZEM-style lead pursuit of the Bandit, ~0.05 m/s^2
capped on the vector NORM (the Bandit's 0.03 cap is per axis). Early thrust mostly along x; from t ~ 170 s part
of it followed the Bandit's lateral y/z moves.
Lesson: a straight race to Lady was lost on projection (breach near t = 231 s against a pass near t = 250 s).
Running y and z at full thrust in bang-bang excursions cost the Bandit no x thrust (per-axis limit); the Guard,
under its norm cap, followed those lateral moves with thrust taken off x and its closing rate flattened. Pass came
with the Guard ~125 m behind. Final trims landed as predicted after counting one 0.2 s step of lag per change: an
x brake of ~2 s to time the crossing to y = 0, and a 2.4 s -z pulse.

G4. Result 0.2 m to Lady (captured, t = 235 s), Guard never closer than 264.5 m.
Guard seen: none of the five laws (residuals 15-148 mm/s^2). Thrust ~0.05 m/s^2, chased the Bandit from behind
nearly along the approach line; closing 0.2 m/s at first, 3.2 m/s by the pass. `imagine --guard-model zem_dg`
forecast ~4.2 m/s closing, which matched.
Lesson: the Guard started behind the Bandit, so one committed fast flyby with all three axes under sign control
won the race. x at full thrust throughout; z -/+ nulled by t = 152 s; y +/-/+ with switch times from the coupling
terms (A5/A6); a 2.4 s -y trim ~18 s before the pass, timed with --lady-within. Pass at ~6.4 m/s, no terminal
braking. Waiting would have let the stronger chaser close in.

G5. Result 0.9 m to Lady (captured, t = 371.8 s), Guard never closer than 139.1 m.
Guard seen: a saturated PD toward Lady (rough fit kp ~2.8e-3, kv ~0.1, near critical damping, 0.05 m/s^2 cap per
axis). It ignored the Bandit, raced along x through Lady at ~8.5 m/s and overshot. From about t = 290-320 s its z
stopped fitting this model, but it stayed far away. guard_fit matched no known law in any window.
Lesson: the Guard was going for Lady, not for me, and it was due at Lady (forecast t ~257, actual ~258) at the
same moment as my planned flyby (~255). So I let it go first: I sat 145 m off its line in z while it overtook me,
then dropped onto Lady with x and z timed to stop together while it was 400-600 m beyond her.
Notes for the next pilot:
Start: Guard ~640 m behind me (-x, -y). Its thrust was 0.050 per axis on every axis it used (guard_fit mean 86 =
0.05*sqrt3, so the cap is per axis, not on the norm). In the first 60 s it looks exactly like a chaser, and imagine
zem_dg forecast it inside 150 m by ~t=217 with ~4.9 m/s closing.
Telling it apart early: its z braked to Lady's z while I was still above it and pulling away (so it was not PD on
the Bandit). When I flipped to -y at t=60 its y stayed at +0.050 (so it was not a lead pursuer using my
acceleration). Its y and z settled on Lady's within ~100 s. That is G2's Guard; G2's account held.
Forecast that worked: it stays saturated until the distance to Lady drops to ~38 x its closing speed (here t ~216,
405 m out, 10.6 m/s), then brakes at 0.05. It crossed Lady at t ~258, 8.5 m/s, and was still braking 570-640 m
beyond at t = 350-372.
The danger is that it overtakes you on Lady's y/z line right where you are heading. A straight flyby would have
met it at Lady.
What worked: a z excursion (+z 70 s, -z 70 s, peak 147 m at t ~220). It overtook me at t ~233 with dx 3 m and dz
140 m, giving a minimum of 139.1 m, and the CBF never fired.
I held x at full thrust until d_BL 466 (t=185, x_rel -448, 5.27 m/s), then braked x with a rear waypoint. The
measured brake was 0.030-0.032 m/s^2, and it stopped at x_rel -2 at ~t=355.
I kept -z after the z peak and flipped to +z when z_rel equalled vz^2/0.06 (t=289.8, timed with --lady-within
100.6), which landed z at ~0 at t~355.
y: chasing Lady (offset 0) left y about 7 m off. With all axes within 7 m and under 0.35 m/s, I used A9
(waypoints [], wL_pos 30, wL_vel 100, tf 8) and it captured 22 s later.
Total 18 checkpoints. wKOZ 1e5 all flight was harmless, since the Guard never came within 139 m.

G6. Result 0.4 m to Lady (captured, t = 214.2 s), Guard never closer than 174.6 m.
Guard seen: unknown law, outside the list. Saturated at 0.05 m/s^2 per axis and heading for Lady's line, similar
to G2/G5: its y and z settled on Lady's. Its x did not match G5's braking rule: it braked only slightly near
t = 197-207 s and then speeded up again to 10.3 m/s.
Lesson: the Guard started 746 m behind me, so one committed fast flyby won the race. I kept x at full thrust and
flew y and z bang-bang, with switch times computed from the coupling terms (A5/A6). Two x-brake trims (5 s at
about 35 s before the pass, 3.6 s at about 17 s before) removed a predicted +3.3 m y error at the crossing.
Notes for the next pilot:
Start: Lady about 717 m ahead (+x, +y, small z). The Guard started about 746 m behind me on the far side (-x, -y,
+229 m z), at rest.
guard_fit at t = 26 s matched no law (best was lqdg at 25 mm/s^2, the rest 32-148). Mean thrust 86.6 = 0.05*sqrt3
and max 50 per axis, so the cap is per axis.
How it moved: it held full thrust on every axis. z braked onto Lady's/my z by about t = 130 s. From t of about
100 s its y thrust dropped, then it braked y onto Lady's y (about 197 m), not onto mine (229 m), so it looks like
the G2/G5 Lady-racer.
In x it was still near 10 m/s at my pass: brief braking at t = 197-207 s, then accelerating again to 10.3 m/s. It
closed on me at 2.7-4.2 m/s, and d_BG was 174 m at the pass.
What worked: wKOZ 1e5 all flight, with far waypoints as sign switches (offsets of +-1000 m, wp_radius 1).
z: -z for 25.6 s, then +z for 25.4 s. That left z within 0.3 m of Lady's z at t = 51 s; offset 0 on z held it
there from then on.
y: +y until t = 102 s, then -y right through the pass. vy relative to Lady at the pass was about -2 m/s.
x: full thrust. The measured relative x acceleration was 0.031 early and 0.026-0.027 late, as vy_rel went negative
(A5 holds).
My hand predictions with the A5/A6 terms matched the flight to within 0.03 m of y over 25 s.
The pure bang-bang plan left y about +3 m at the crossing. I fixed it by delaying the crossing with x brakes, timed
with --lady-within: 5.0 s of brake at about 35 s before the pass, then 3.6 s at about 17 s before. Each brake's x
deficit was 0.06*delta*tau_left.
The far +x waypoint stops the MPC braking x on its own at the end (it did not brake).
G4/G5's advice (commit early, use sign control, trim with --lady-within) held. G5's x braking forecast (start
braking at 38x closing speed) did not fit this Guard. No dodge was needed, because the pass came before it got near.

G7. Result 0.2 m to Lady (captured, t = 218.2 s), Guard never closer than 125.8 m.
Guard seen: unknown law, outside the list. A saturated chaser from behind (0.05 m/s^2 per axis), probably
ZEM/lead-pursuit like G4. It eased its x thrust and braked once I braked, from d_BG ~200 m.
Lesson: one committed fast flyby won the race, because the Guard started 645 m behind. z and y were flown
bang-bang with hand-computed switch times. The decisive part was two x-brake trims (4 s + 4 s, about 30 s and 25 s
before the pass), which removed a predicted +1.2 m y error and gave a dead-centre pass. The capture ended the
flight before the Guard (~125 m, closing 3.3 m/s) could get close.
Notes for the next pilot:
Start: Lady ~811 m ahead (+725 x, +334 y, -143 z), at rest. Guard 645 m behind me (-596 x, -245 y, +19 z), at rest.
guard_fit at t=23 matched no law (best defender_a0.3 45, lqdg 54, pd 147). Mean thrust 86.6, max 50 per axis, so
the cap is per axis.
Recognising it: full thrust on all three axes in the same signs as mine for ~100 s. Its z braked onto our common z
by ~t=120. Its y kept thrusting past where a Lady-matcher (G6) would brake, then braked onto MY y with partial
thrust (t~125-145). So it is a chaser on my track, like G4, not the G2/G5/G6 Lady-racer.
Closing on me went 0.6 -> 1.7 -> 2.9 -> 3.6 -> 4.3 m/s (t 23 / 69 / 119 / 165 / 192). With full x thrust it would
have been ~100-110 m behind at my pass. When I braked x near d_BG 220 m it braked x too (vx 10.6 -> 9.8), and the
pass came at 125.8 m.
What worked: wKOZ 1e5 all flight, far waypoints (+-1000, wp_radius 1) as sign switches. buffer_extra cut from 60 to
20 at d_BG ~320 m so the keep-out terms would not bend the aim; the CBF never fired.
z: -z until it was rest-to-rest at v^2/0.06 (t=69), then +z, then offset 0 at t=125. z was exactly on Lady by t=165.
y: +y until t=124.8 (timed with --lady-within), then -y right through the pass. Switch time came from the A5/A6
coupling terms with 10 s midpoint hand integration; predictions matched to 0.1-0.4 m over 20-45 s.
x: full thrust, except two rear-waypoint brakes of 4.0 s each, at tau ~30 s and ~25 s before the crossing. Each
moved y at the crossing by ~0.6 m (deficit 0.06*brake_s*tau_left, divided by vx ~6.5 m/s, times vy_pass ~-0.62
m/s). The far +x waypoint kept the MPC from braking x itself at the end.
G4's advice held (commit early, sign control, x-brake trims timed with --lady-within). G6's x-brake trim method
also held.

G8. Result 0.9 m to Lady (captured, t = 416.2 s), Guard never closer than 138.7 m.
Guard seen: a Lady-racer outside the known laws, the G2/G5/G6 type. It saturates at 0.05 m/s^2 per axis, settles
its y and z on Lady's (not mine), races along x through Lady at about 10.7 m/s, then brakes at about 0.05 and
overshoots 700 m or more beyond her. No law change seen.
Lesson: a straight flyby (pass due about 243 s) would have met the Guard at Lady. Even on the chaser reading, the
projection gave a breach near 230 s. Instead I carried my y and z overshoots on to about +120 m y and +77 m z,
braked x early, and let it overtake 140 m to the side. Then I came back slowly and finished with a slow x crossing
(0.7 m/s) timed so that y was at 0.
Notes for the next pilot:
Start: Lady 912 m ahead (+858 x, +295 y, -97 z), Guard 661 m behind (-636, -178, -6), all at rest. guard_fit at
t=24 matched no law (best defender_a0.3, 45-53); mean thrust 86.6 and max 50 per axis.
Race check that works: for a Guard behind you, d_BG(t) ~ d_BG0 - 0.011*t^2 (it fit G7 to 4 m and my flight to 3 m
up to t=112). A flyby is safe only if (d_BG0 - 80) / T_pass^2 > 0.011. Here 581/243^2 failed, so I did not fly the
straight pass.
Recognise the racer early: its z first ran full speed toward Lady's z, coasted at about 1.2 m/s, then braked onto
Lady's z, and it did not follow my z off-line. Its y braked from t~112 while I was still pulling away in +y,
settling on Lady's y.
Dodge (like G5): I kept +y and +z thrust past Lady's y and z, then flipped. Peak offsets were +122 m y and +77 m z,
at t~217-227. The Guard overtook at t~233 at 10.7 m/s, 140 m to the side; the CBF never fired with wKOZ 1e5. It
braked beyond Lady and was 730 m away at the capture.
x brake: I started the rear-waypoint brake at x_rel -444 m, 5.26 m/s. The measured brake was only 0.0265 while
vy_rel was +2.5 and 0.033 once vy_rel went negative. It still overshot Lady's x by ~19 m: use v^2/0.055 when the y
coupling opposes the brake.
z: rest-to-rest switches timed with --lady-within landed within 0.7 m; offset 0 then held z exactly.
What failed: offset 0 on y drifted 10 m in 22 s. A9 (wL_pos 30, wL_vel 100, waypoints []) at 12 m also failed: x
went straight through Lady and y did not improve. Lady was drifting 1.2 m/s in x, and A11 (velocity reference =
absolute zero) seems to be the cause. With Lady moving fast, keep every axis under sign control to the end.
Finish that worked: from about 8-10 m, rest-to-rest on y with x thrusting steadily, so x crossed Lady at ~0.7 m/s
just as y reached 0. It captured 23 s later.
G5's advice held (let the racer go first, then come back to Lady). G6's "commit early" would have failed here,
because my run-in was longer.
