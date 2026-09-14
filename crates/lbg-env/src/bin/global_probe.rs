//! Headless sanity run of the global game.
//!
//! Rolls a passive Bandit for one episode and reports the geometry, the Guard's
//! mode, and the achieved step rate. Useful for sizing the visualization's time
//! acceleration and for eyeballing the scenario without a GPU.
//!
//! ```text
//! cargo run --release -p lbg-env --bin global_probe -- [seed] [orbits]
//! ```

use lbg_dynamics::Vec3;
use lbg_env::global::{GlobalEnv, GlobalEnvConfig};
use lbg_orbital::{altitude, perigee_altitude};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let seed: u64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let orbits: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(12.0);

    let cfg = GlobalEnvConfig { t_max_orbits: orbits, ..Default::default() };
    let dt = cfg.dt;
    let mut e = GlobalEnv::new(cfg).expect("config");
    e.reset(seed);

    println!("seed {seed}, dt {dt} s, clock {:.0} s ({orbits} orbits)", e.t_max);
    println!(
        "start: bandit-lady {:.1} km, guard-bandit {:.1} km",
        e.range_bl() / 1000.0,
        e.range_gb() / 1000.0
    );
    let [ab, al, ag] = e.altitudes();
    println!(
        "start altitudes: bandit {:.1} km, lady {:.1} km, guard {:.1} km",
        ab / 1000.0,
        al / 1000.0,
        ag / 1000.0
    );

    let t0 = Instant::now();
    let mut n = 0usize;
    let mut min_bl = f64::INFINITY;
    while !e.done {
        e.step(&Vec3::zeros());
        min_bl = min_bl.min(e.range_bl());
        n += 1;
    }
    let wall = t0.elapsed().as_secs_f64();

    println!(
        "end: {} after {:.0} s sim ({n} steps)",
        e.outcome.map(|o| o.as_str().to_string()).unwrap_or_default(),
        e.t
    );
    println!("closest bandit-lady approach: {:.1} km", min_bl / 1000.0);
    println!(
        "bandit final altitude {:.1} km, perigee {:.1} km",
        altitude(&e.x_b) / 1000.0,
        perigee_altitude(&e.x_b) / 1000.0
    );
    println!("guard delta-v {:.2} m/s, mode {}", e.dv[2], e.guard().describe()["mode"]);
    println!(
        "throughput: {:.0} steps/s wall, {:.0}x realtime",
        n as f64 / wall,
        (n as f64 * dt) / wall
    );
}
