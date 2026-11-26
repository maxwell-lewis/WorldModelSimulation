# Playbook: pd Guard (evidence from 5 flights: 3 captures, 1 keep-out breach, 1 miss)
## 1. What the controller does
- MPC looks only seconds ahead. Weights cannot make it brake on a long approach: it thrusts at full 0.03 m/s^2 per axis until about 10*v m from the target. Default wL 5/30 overshot by about 300 m at 7 m/s (flight 1, missed). Raising wL_vel/wL_pos did not fix that.
- The method that worked (all 3 captures): steer each axis with a carrot waypoint at +-600 m relative to Lady. Pointing toward Lady gives full thrust; pointing away gives full braking. Set the axis to 0 to coast or hold it.
- Real braking is below 0.03 because of Coriolis: about 0.0285-0.030 in x while y is moving, about 0.025 in y while |vx| is about 3 m/s. Measure it from consecutive check-ins.
- Finish (worked every time, 9-24 s): once every axis is within about 10 m of Lady and below 1 m/s, set waypoints [] with wL_pos 30, wL_vel 100, terminal_factor 8.
## 2. Approach plan
- Lady drifts about 1.4 m/s along-track. Always work in Lady-relative position and velocity.
- Bang-bang on each axis: accelerate toward Lady, then brake so the Bandit arrives with about zero relative velocity. Do not let any axis overshoot. Reversing a 300 m overshoot costs 80-240 s.
- Leave z alone (carrot 0) unless z is actually offset. A z overshoot killed flight 1.
- Do not fly lateral hover or off-axis dodge waypoints. They waste time; the Guard handles itself (see 4).
- Target capture at about t = 400-480 s, before the Guard's second midpoint crossing.
## 3. Computing and timing switches
- On each axis, start braking when remaining distance <= v^2/(2*a_brake). Use x: v^2/0.055, y: v^2/0.050. The v^2/0.064 figure for y overshot by 40 m.
- Check in every 20-25 s during cruise. Near Lady, add lady-within stops at 60, 40, 15 and 7 m to time the last brakes.
- End the last acceleration burst about 8-10 s before the formula says. A late burst (2.3 m/s with 71 m left) overshot by 22 m and cost about 70 s.
- Budget: at most 25 checkpoints. One capture used 31 of 32. Plan for about 20.
## 4. The Guard
- PD law toward the Bandit-Lady midpoint m. It barely damps, so it oscillates about m with period about 444 s (omega about 0.01414 rad/s) and swings out about 700 m. It crosses m about a quarter-period (about 110 s) after each turnaround.
- At each check-in track e = r_G - m and L = (e x de/dt)_z. Predicted miss at the next crossing is about |L|/(0.01414*|e|max). The crossing is the dangerous moment; the keep-out is 80 m.
- The Bandit's thrust moves m by half its own acceleration: dL/dt is about -(e_x*a_y - e_y*a_x)/2. Choose axis thrust signs that grow |L|. Flight 4 took L from 1370 to 2200 this way, and the pass was 225 m.
- If the predicted miss is under about 150 m, finish before the crossing or wait until after it, and close while the Guard heads away.
- Keep buffer_extra at 60 or higher. Cutting it to 20 let the Guard reach 78.5 m, which was scored infeasible even with Lady reached.
## 5. Traps
- Avoid: weights instead of carrots for braking, late brakes, a late final burst, a z excursion, ignoring the y brake loss under Coriolis, lowering buffer_extra, running out of checkpoints, and clock times from old notes. Compute everything from the current state.
