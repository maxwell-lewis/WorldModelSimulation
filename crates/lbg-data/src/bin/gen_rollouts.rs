//! Generate world-model training rollouts.
//!
//! Usage:
//!   gen-rollouts [--guard pd|lqdg|lqdg_defender|all] [--bandit random|pursuit|evasive|all]
//!                [--episodes N] [--seed S] [--out DIR] [--transitions]
//!                [--preset default|wide10k] [--switch-interval S]
//!
//! Writes one JSONL file per (guard, bandit) combination:
//!   DIR/episodes_<guard>_<bandit>.jsonl
//! and with --transitions additionally:
//!   DIR/transitions_<guard>_<bandit>.jsonl

use lbg_data::{generate, write_jsonl, write_transitions_jsonl, BanditKind};
use lbg_env::EnvConfig;

fn main() {
    let mut guard = "all".to_string();
    let mut bandit = "all".to_string();
    let mut episodes: usize = 100;
    let mut seed: u64 = 0;
    let mut out = "data".to_string();
    let mut transitions = false;
    let mut preset = String::from("default");
    let mut switch_interval: f64 = 0.0;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let need = |i: usize| {
            args.get(i + 1)
                .unwrap_or_else(|| die(&format!("missing value for {}", args[i])))
        };
        match args[i].as_str() {
            "--guard" => {
                guard = need(i).clone();
                i += 2;
            }
            "--bandit" => {
                bandit = need(i).clone();
                i += 2;
            }
            "--episodes" => {
                episodes = need(i).parse().unwrap_or_else(|_| die("bad --episodes"));
                i += 2;
            }
            "--seed" => {
                seed = need(i).parse().unwrap_or_else(|_| die("bad --seed"));
                i += 2;
            }
            "--out" => {
                out = need(i).clone();
                i += 2;
            }
            "--transitions" => {
                transitions = true;
                i += 1;
            }
            "--preset" => {
                preset = need(i).clone();
                i += 2;
            }
            "--switch-interval" => {
                switch_interval = need(i)
                    .parse()
                    .unwrap_or_else(|e| die(&format!("bad --switch-interval: {e}")));
                i += 2;
            }
            "--help" | "-h" => {
                eprintln!("see module docs at top of gen_rollouts.rs");
                eprintln!("  --preset default|wide10k   geometry/clock preset (default: default)");
                eprintln!(
                    "  --switch-interval <s>      mean seconds between mid-episode guard switches"
                );
                eprintln!(
                    "                             (default 0 = fixed guard for the episode)"
                );
                std::process::exit(0);
            }
            other => die(&format!("unknown arg {other}")),
        }
    }

    let guards: Vec<&str> = if guard == "all" {
        lbg_policies::known_policies().to_vec()
    } else {
        vec![guard.as_str()]
    };
    let bandits: Vec<BanditKind> = if bandit == "all" {
        vec![BanditKind::Random, BanditKind::Pursuit, BanditKind::Evasive]
    } else {
        vec![BanditKind::parse(&bandit).unwrap_or_else(|e| die(&e))]
    };

    std::fs::create_dir_all(&out).unwrap_or_else(|e| die(&e.to_string()));

    let base = match preset.as_str() {
        "default" => EnvConfig::default(),
        "wide10k" => EnvConfig::wide_10km(),
        other => die(&format!("unknown --preset {other:?}; known: default, wide10k")),
    };

    for g in &guards {
        for &k in &bandits {
            let cfg = EnvConfig {
                guard_policy: g.to_string(),
                guard_switch_random: (switch_interval > 0.0).then(|| lbg_env::SwitchConfig {
                    mean_interval: switch_interval,
                    // The whole registry: the router has to cope with any of
                    // them, so the data must contain any of them.
                    pool: lbg_policies::known_policies()
                        .iter()
                        .map(|s| s.to_string())
                        .collect(),
                }),
                ..base.clone()
            };
            let eps = generate(&cfg, k, seed, episodes).unwrap_or_else(|e| die(&e));
            let n_cap = eps
                .iter()
                .filter(|e| e.outcome == lbg_env::Outcome::Capture)
                .count();
            let n_int = eps
                .iter()
                .filter(|e| e.outcome == lbg_env::Outcome::Intercept)
                .count();
            let path = format!("{out}/episodes_{g}_{}.jsonl", k.name());
            write_jsonl(&path, &eps).unwrap_or_else(|e| die(&e.to_string()));
            println!(
                "{path}: {} episodes (capture {n_cap}, intercept {n_int}, timeout {})",
                eps.len(),
                eps.len() - n_cap - n_int
            );
            if transitions {
                let tpath = format!("{out}/transitions_{g}_{}.jsonl", k.name());
                write_transitions_jsonl(&tpath, &eps).unwrap_or_else(|e| die(&e.to_string()));
                println!("{tpath} written");
            }
        }
    }
}

fn die(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}
