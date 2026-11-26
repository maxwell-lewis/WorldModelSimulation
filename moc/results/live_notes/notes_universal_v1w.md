# Pilot notes for blind flights (any Guard)

Compiled from 25 earlier flights (5 Guard laws x 5 flights). Those pilots knew their Guard's law and flew one fixed
start; you do not know the law and your start is new. Absolute times and coordinates below are from those starts
and are labelled as such: use the method, not the numbers. Each rule keeps its evidence; an earlier rules-only
version of these notes was misapplied and lost a flight (see C3). Tags: [flight] = measured in a real flight
record, [pilot guess] = a pilot's explanation, [tool] = verified tool behaviour given to us.
Scoring seen in those flights: inside 5 m with no breach was scored feasible, but "captured" needed under 1 m
(passes at 1.2, 1.9, 2.0 and 4.2 m were feasible, not captured). Aim for a dead-centre pass. Checkpoint cap is 32.

## W. Watching the Guard (every flight; costs 3-4 turns in total)
W1. Why [study: counts over later blind flights]. 21 blind flights used these notes: 20 feasible, 19 captured,
nearly all with one committed fast flyby arriving at about 215-250 s while the Guard, which started 440-750 m
behind the Bandit, was still 125-400 m back. In 8 of them the Guard changed law at 80-100 s. Those pilots ran
guard_fit once, in the first 25 s; 1 of 8 noticed. One reported "motion matched pd the whole flight" while the
residual had gone from 0 to 30-88 mm/s^2 after the change. All 8 still captured only because the Guard was far
behind whatever law it flew: geometry, not skill; a change to a law that gets to the Lady or to you sooner would
have gone unseen. Pilots without notes re-ran guard_fit ~3 times per flight and named the Guard and its changes
correctly almost every time, but only 1 of 17 was feasible: identification alone does not win, the controller
method (A) does. You need both.
W2. Cost [tool]. One guard_fit = one of the 4 turns a checkpoint allows (fit + set_controller + continue fits).
W3. First fit: after the first checkpoint (blind pilots ran it at t = 23-26 s). Keep that segment short and safe:
start the lateral (z, y) bang-bang every plan needs anyway (A2, A6).
W4. Re-run guard_fit:
  (a) after every ~3 checkpoints of new history (60-90 s at 20-30 s per checkpoint), so that one fit lands after
      the 80-100 s window where changes were seen [study];
  (b) before committing to the final run-in (your plan depends on the current law);
  (c) whenever the Guard departs from your forecast: d_BG closing faster or slower than predicted, its y or z
      settling on a different point than its law predicts, its thrust jumping or dropping, a brake or
      re-acceleration its law does not explain, its velocity turning toward you or toward Lady;
  (d) after each pass and before any second approach.
W5. What counts as a change. A fit describes only the history it saw; read the latest window, not the first label.
  - Known law: the best law's residual rises from ~0 to above ~1 mm/s^2 (seen: 0 -> 30-88), or a different law
    drops to ~0 [study, tool].
  - Unknown Guard: it scores above 1 on every law in every window, so its best-fit label means nothing. A change
    is a change of behaviour: a new target (your position vs Lady's), a new mean or max thrust, a new response to
    your thrust flips or brakes.
W6. On a change, before the next continue, recompute from the current d_BG and closing speed: where the Guard will
be at your pass (behind you, at Lady, or beyond her); whether C3 now applies (a chaser within ~200 m and closing);
and whether the flyby is still safe or the plan must change (D, E).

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
