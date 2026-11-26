# Notes from earlier flights of this scenario

Written by earlier supervisors (same model, same briefing, same scenario and start state) at the end of their flights. Their numbers are from the real flight record; their explanations are their own guesses.

## Flight 1: d_BL_min 51.9 m, d_BG_min 80.1 m, no capture, not feasible

No capture. Closest Lady pass 51.9 m. Guard min 80.12 m, no breach logged.
- Flew aggressive fly-through (wL_pos 300, wL_vel 0.1, wU 1e-7). Bad move: MPC kept full +x thrust, built 6 m/s radial closing but never nulled y offset. Passed Lady at 52 m, y off.
- Switched to braking (wL_vel 40, cut wKOZ) at t≈180 s. Too late: overshoot ~670 m. Guard sat on Lady side of us and closed at 2.4 m/s.
- At t≈310 s set evasion priority (wKOZ 1e10, cbf_k1 20, cbf_k0 0.5). CBF held 80.1 m, but Guard herded Bandit out to ~2 km. Capture no longer possible in time left, so flew safe to horizon.
- Lesson: brake/rendezvous earlier (wL_vel high from start), get y/z lined up before radial closing.

## Flight 2: d_BL_min 50.7 m, d_BG_min 77.9 m, no capture, not feasible (keep-out breached)

Flight 2: d_BL_min 50.7 m (first pass, t~230 s), d_BG_min 77.9 m (breach), no capture. Raising wL_vel to 20-100 from the start did NOT make the MPC brake: it held +x thrust until it was on top of Lady and overshot ~500 m (y overshot too).
Probable cause: the default wKOZ 1e8 makes the MPC flee a Guard 300 m+ away. The Guard chases from -x, so fleeing = +x = no braking. Braking began only after I set wKOZ 1e4 and wL_pos 1 / wL_vel 100 (t~615 s), or used a waypoint behind the Bandit (e.g. [-300,0,0]).
Try early (t<60 s): wKOZ ~1e4-1e5, wL_pos low (1-5), wL_vel 100, so the Bandit arrives slowly with y/z lined up. The LQDG Guard closes only ~1-2 m/s and lags, so a slow early arrival should be OK.
Do not hold wKOZ at 1e4 when the Guard is within ~150 m. That is where I breached (77.9 m): the CBF at k0 2 / k1 3 was too soft. Before it gets close, set wKOZ 1e8+ and cbf_k1 10-20.
After an overshoot the Guard overshot past me too (it keeps its old velocity), so a return pass with the Guard trailing is possible. Mine started too late (t~450 s) and the y axis overshot again.
Waypoints work as a crude brake: a target behind the Bandit gives full reverse thrust. Clear it at the next checkpoint.

## Flight 3: d_BL_min 1.9 m, d_BG_min 104.0 m, FEASIBLE (inside 5 m, no breach), not captured (capture needs < 1 m)

Flight 3: d_BL_min 1.94 m at t~731 s on the second pass, d_BG_min 104 m, no breach. Inside the 5 m objective but captured=false: the record wants under 1 m.
Pass 1 (fly-through, ~7 m/s at t~230) missed by 6.5 m in y. The y error came back too late, and HCW coupling (-2n*vx_rel, about 0.014 m/s^2 at 6 m/s) pushes y. Null y/z before t~150 s. At t=200 a waypoint [300,30,0] (y bias against the coupling) gave full +y, still too late.
After the overshoot, waypoint [400,100,-100] while braking x put about 110 m of lateral offset on the Guard, and it went past me in x without the CBF ever firing. Then waypoint [650,110,-140] to kill lateral drift, then clear waypoints and return.
Return leg: wL_pos 1-2 / wL_vel 100 with wKOZ 1e8, cbf_k1 20. x stayed saturated toward Lady, lateral damped, and x began braking itself at ~80 m. The Guard trailed 190-200 m behind the whole way.
Rough rule: the MPC wants velocity of about 2*(wL_pos/wL_vel)*error per axis. Raise wL_vel to brake lateral axes while x is still far.
To get under 1 m: on the final ~80 m, slow x more (wL_pos 1) and/or set lady_within 4 earlier. There were 170 s and 2 checkpoints left after the pass. Save checkpoints: I used all 32.
After the pass, a far waypoint [-1500,-400,-300] with wL_vel 0.1 and wKOZ 1e10 kept the Guard at 180-250 m until the end.

## Flight 4: d_BL_min 10.8 m, d_BG_min 71.2 m (breach), no capture

Flight 4: d_BL_min 10.8 m (pass 1, t~240 s), d_BG_min 71.2 m (breach at t~810-837), no capture. Start wL_pos 2 / wL_vel 100 / wKOZ 1e5 still left x saturated toward Lady. The MPC never brakes x by itself; a waypoint behind the Bandit (e.g. [-900,0,0]) is the only reliable brake. Start braking by t~150 s, not t~170-210.
Pass 1 missed by 10.8 m in y: y drifted -0.5 m/s in the last 40 m and HCW coupling at 4 m/s radial pushes y the same way. With wL_pos at 1-5, the MPC will NOT correct a 10-15 m lateral error by itself, even with a y=0 waypoint. Bias the waypoint y by 30-60 m against the error, well before the pass.
The overshoot cost far too much. I braked at t~288 with vx_rel 5.7 and stopped only ~970 m past Lady at t~530. The return leg alone used 530-840 s.
Flight 3's lateral dodge worked again: waypoints [400,130,-140], then [700,170,-180], gave ~86 m of y offset, and the Guard passed in x with no CBF firing (min 85.7 m). Then I cleared the waypoints, and the return leg had excellent lateral alignment (y,z within 3 m at 530 m out).
Fatal: at the end I braked the return leg with a rear waypoint, which is thrust toward the Guard trailing 130-200 m. The Guard closed at 1.3-1.7 m/s and reached 80 m with Lady 64 m away. With wKOZ 1e8, buffer 20 and cbf_k0 4 / k1 20, the CBF held 100% but still breached (71 m) and shoved the Bandit 48 m past Lady.
Do differently: after the Guard passes, keep the return speed low from the start (brake earlier and farther out) so the Guard trails at 200 m+. Do not shrink buffer_extra near the end. Alternatively, accept a fly-through return at ~4-5 m/s with no terminal braking, because braking toward a trailing Guard brings it inside 80 m.

## Flight 5: d_BL_min 48.7 m, d_BG_min 78.8 m (breach), no capture

Flight 5: d_BL_min 48.7 m (t~270), d_BG_min 78.8 m (breach at t~600-625), no capture. Worst of the five flights; do not copy it.
Lateral axes overshoot badly on the first leg. By t~115 y was 18 m from Lady and still moving 3 m/s with uy only -0.01. Main cause: wKOZ 1e6-1e8 makes the MPC flee the Guard, and that flee pushes the lateral axes. Cutting wKOZ to 1e5 early (Guard >300 m) is fine.
A waypoint coordinate is a stop target. A waypoint y of -100 meant the Bandit kept full -y until it got there, so I overshot by ~300 m in y. Put waypoint values at the point where you want the axis to stop, not past it as a bias.
Check stopping distance v^2/0.06 against the remaining range on every axis at EVERY checkpoint. I was late twice, with y overshooting at t~510 and z at t~540, and those overshoots cost the whole flight.
The Guard-pass dodge worked once (t 295-430, min 80.1 m): brake along the line toward the Guard and thrust ~100 m perpendicular to its relative velocity. The second time (t~600) the perpendicular miss was only ~65 m, and the CBF (k0 5, k1 20) could not stop a breach at 1.5 m/s closing.
After that the Guard sat between me and Lady at 80 m and pinned me out at 150-230 m until the end.
Key lesson: braking near Lady with the Guard trailing within ~150 m always brings it in. Stop braking-and-returning. Do one well-aimed pass, slow from early on (vx_rel ~2-3 m/s by t~150), with y and z nulled first.
