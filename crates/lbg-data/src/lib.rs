//! Rollout generation for world-model training data.
//!
//! Scripted Bandit behaviors drive the env against each guard policy; episodes
//! serialize to JSONL (one `EpisodeRecord` per line) plus a flat transition
//! export `(state, u_B, next_state, done, outcome, guard_policy)`.
//!
//! Determinism: same seed → bit-identical rollouts. Each episode runs
//! single-threaded from its own seed; rayon parallelism is across episodes
//! only, and output order is fixed by seed order.

use lbg_dynamics::{clip3, Vec3, Vec6};
use lbg_env::{to_array3, to_array6, Env, EnvConfig, EpisodeRecord, StepRecord};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::Write as _;

/// Scripted Bandit behaviors for data generation (not the learned agent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BanditKind {
    /// Smoothed (AR(1)) random per-axis thrust — explores dynamics broadly.
    Random,
    /// PD pursuit of Lady plus small exploration noise.
    Pursuit,
    /// Pursuit of Lady plus repulsion from Guard.
    Evasive,
}

impl BanditKind {
    pub fn name(&self) -> &'static str {
        match self {
            BanditKind::Random => "random",
            BanditKind::Pursuit => "pursuit",
            BanditKind::Evasive => "evasive",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "random" => Ok(BanditKind::Random),
            "pursuit" => Ok(BanditKind::Pursuit),
            "evasive" => Ok(BanditKind::Evasive),
            other => Err(format!(
                "unknown bandit kind {other:?}; known: random, pursuit, evasive"
            )),
        }
    }
}

struct BanditController {
    kind: BanditKind,
    rng: ChaCha8Rng,
    u_max: f64,
    u_prev: Vec3,
}

impl BanditController {
    fn new(kind: BanditKind, seed: u64, u_max: f64) -> Self {
        Self {
            kind,
            rng: ChaCha8Rng::seed_from_u64(seed),
            u_max,
            u_prev: Vec3::zeros(),
        }
    }

    fn noise(&mut self, scale: f64) -> Vec3 {
        Vec3::new(
            self.rng.gen_range(-scale..scale),
            self.rng.gen_range(-scale..scale),
            self.rng.gen_range(-scale..scale),
        )
    }

    fn act(&mut self, x_b: &Vec6, x_l: &Vec6, x_g: &Vec6) -> Vec3 {
        let u = match self.kind {
            BanditKind::Random => 0.9 * self.u_prev + 0.1 * self.noise(self.u_max),
            BanditKind::Pursuit => {
                let dr = x_l.fixed_rows::<3>(0) - x_b.fixed_rows::<3>(0);
                let dv = x_l.fixed_rows::<3>(3) - x_b.fixed_rows::<3>(3);
                2.0e-4 * dr + 2.0e-2 * dv + self.noise(0.2 * self.u_max)
            }
            BanditKind::Evasive => {
                let dr = x_l.fixed_rows::<3>(0) - x_b.fixed_rows::<3>(0);
                let dv = x_l.fixed_rows::<3>(3) - x_b.fixed_rows::<3>(3);
                let away = x_b.fixed_rows::<3>(0) - x_g.fixed_rows::<3>(0);
                let d = away.norm().max(1.0);
                // Repulsion falls off with distance; dominates when Guard is close.
                let repulse = (away / d) * (0.05 * (200.0 / d).min(1.0));
                2.0e-4 * dr + 2.0e-2 * dv + repulse + self.noise(0.1 * self.u_max)
            }
        };
        let u = clip3(&u, self.u_max);
        self.u_prev = u;
        u
    }
}

/// Run one seeded episode. Deterministic: same (config, kind, seed) →
/// bit-identical record.
pub fn rollout(cfg: &EnvConfig, kind: BanditKind, seed: u64) -> Result<EpisodeRecord, String> {
    let mut env = Env::new(cfg.clone())?;
    env.reset(seed);
    // Independent stream for the bandit so env init and control noise don't alias.
    let mut bandit = BanditController::new(kind, seed ^ 0x9e37_79b9_7f4a_7c15, cfg.u_max);

    let mut steps = Vec::with_capacity(256);
    steps.push(StepRecord {
        t: 0.0,
        x_b: to_array6(&env.x_b),
        x_l: to_array6(&env.x_l),
        x_g: to_array6(&env.x_g),
        u_b: [0.0; 3],
        u_g: [0.0; 3],
        guard_policy: env.active_guard_name().to_string(),
    });

    let outcome = loop {
        let u_b = bandit.act(&env.x_b, &env.x_l, &env.x_g);
        let r = env.step(&u_b);
        steps.push(StepRecord {
            t: r.t,
            x_b: to_array6(&r.x_b),
            x_l: to_array6(&r.x_l),
            x_g: to_array6(&r.x_g),
            u_b: to_array3(&r.u_b),
            u_g: to_array3(&r.u_g),
            guard_policy: env.active_guard_name().to_string(),
        });
        if let Some(o) = r.outcome {
            break o;
        }
    };

    Ok(EpisodeRecord {
        seed,
        guard_policy: cfg.guard_policy.clone(),
        guard_switches: env.realized_switches().to_vec(),
        bandit_policy: kind.name().to_string(),
        outcome,
        n_steps: env.steps,
        dv: env.dv,
        steps,
    })
}

/// Generate `n_episodes` episodes in parallel (rayon across episodes, never
/// within one); result is ordered by seed, so output is deterministic.
pub fn generate(
    cfg: &EnvConfig,
    kind: BanditKind,
    base_seed: u64,
    n_episodes: usize,
) -> Result<Vec<EpisodeRecord>, String> {
    (0..n_episodes as u64)
        .into_par_iter()
        .map(|i| rollout(cfg, kind, base_seed.wrapping_add(i)))
        .collect()
}

/// Write episodes as JSONL (one EpisodeRecord per line).
pub fn write_jsonl(path: &str, episodes: &[EpisodeRecord]) -> std::io::Result<()> {
    let f = std::fs::File::create(path)?;
    let mut w = std::io::BufWriter::new(f);
    for ep in episodes {
        serde_json::to_writer(&mut w, ep)?;
        w.write_all(b"\n")?;
    }
    w.flush()
}

/// Flat world-model training sample: full 18-dim state, Bandit action,
/// next state. Guard action is intentionally absent — the world model must
/// absorb guard behavior (it's latent).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transition {
    pub state: [f64; 18],
    pub u_b: [f64; 3],
    pub next_state: [f64; 18],
    pub done: bool,
    pub outcome: Option<lbg_env::Outcome>,
    pub guard_policy: String,
    /// Stable identity of the source episode. Distinct from `guard_policy`,
    /// which now varies *within* an episode: keying a train/val split on the
    /// guard name would split one switching episode across both sides.
    ///
    /// Built from the episode's *configured* guard, its bandit kind and its
    /// seed. All three are needed: seeds repeat across files, so
    /// `guard_policy` + `seed` alone collides between e.g. `pd_pursuit` and
    /// `pd_evasive` — two genuinely different episodes sharing one id, which
    /// is the same class of silent mislabeling this field exists to prevent.
    #[serde(default)]
    pub episode_id: String,
    pub episode_seed: u64,
}

fn cat18(b: &[f64; 6], l: &[f64; 6], g: &[f64; 6]) -> [f64; 18] {
    let mut s = [0.0; 18];
    s[..6].copy_from_slice(b);
    s[6..12].copy_from_slice(l);
    s[12..].copy_from_slice(g);
    s
}

pub fn to_transitions(ep: &EpisodeRecord) -> Vec<Transition> {
    let mut out = Vec::with_capacity(ep.steps.len().saturating_sub(1));
    for w in ep.steps.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let is_last = (b.t - ep.steps.last().unwrap().t).abs() < 1e-12;
        out.push(Transition {
            state: cat18(&a.x_b, &a.x_l, &a.x_g),
            u_b: b.u_b, // action that produced state b from state a
            next_state: cat18(&b.x_b, &b.x_l, &b.x_g),
            done: is_last,
            outcome: if is_last { Some(ep.outcome) } else { None },
            guard_policy: b.guard_policy.clone(),
            episode_id: format!("{}:{}:{}", ep.guard_policy, ep.bandit_policy, ep.seed),
            episode_seed: ep.seed,
        });
    }
    out
}

pub fn write_transitions_jsonl(path: &str, episodes: &[EpisodeRecord]) -> std::io::Result<()> {
    let f = std::fs::File::create(path)?;
    let mut w = std::io::BufWriter::new(f);
    for ep in episodes {
        for tr in to_transitions(ep) {
            serde_json::to_writer(&mut w, &tr)?;
            w.write_all(b"\n")?;
        }
    }
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(policy: &str) -> EnvConfig {
        EnvConfig {
            guard_policy: policy.into(),
            ..EnvConfig::default()
        }
    }

    #[test]
    fn rollout_deterministic() {
        let c = cfg("pd");
        let a = rollout(&c, BanditKind::Random, 123).unwrap();
        let b = rollout(&c, BanditKind::Random, 123).unwrap();
        assert_eq!(serde_json::to_string(&a).unwrap(), serde_json::to_string(&b).unwrap());
    }

    #[test]
    fn parallel_generate_matches_serial() {
        let c = cfg("pd");
        let par = generate(&c, BanditKind::Random, 500, 4).unwrap();
        for (i, ep) in par.iter().enumerate() {
            let ser = rollout(&c, BanditKind::Random, 500 + i as u64).unwrap();
            assert_eq!(
                serde_json::to_string(ep).unwrap(),
                serde_json::to_string(&ser).unwrap()
            );
        }
    }

    #[test]
    fn transitions_chain() {
        let c = cfg("pd");
        let ep = rollout(&c, BanditKind::Pursuit, 9).unwrap();
        let trs = to_transitions(&ep);
        assert_eq!(trs.len(), ep.steps.len() - 1);
        for w in trs.windows(2) {
            assert_eq!(w[0].next_state, w[1].state);
        }
        assert!(trs.last().unwrap().done);
        assert_eq!(trs.last().unwrap().outcome, Some(ep.outcome));
        assert!(trs[..trs.len() - 1].iter().all(|t| !t.done));
    }

    #[test]
    fn transitions_carry_the_active_guard_and_one_episode_id() {
        let c = EnvConfig {
            guard_policy: "pd".into(),
            guard_switch_random: Some(lbg_env::SwitchConfig {
                mean_interval: 20.0,
                pool: vec!["lqdg".into(), "lqdg_defender".into()],
            }),
            ..EnvConfig::default()
        };
        let ep = rollout(&c, BanditKind::Pursuit, 1).unwrap();
        assert!(
            !ep.guard_switches.is_empty(),
            "expected the episode to switch guards at least once"
        );
        let trs = to_transitions(&ep);
        let names: std::collections::BTreeSet<_> =
            trs.iter().map(|t| t.guard_policy.clone()).collect();
        assert!(
            names.len() > 1,
            "guard_policy must vary within a switching episode, saw {names:?}"
        );
        let ids: std::collections::BTreeSet<_> =
            trs.iter().map(|t| t.episode_id.clone()).collect();
        assert_eq!(
            ids.len(),
            1,
            "a switching episode must still be ONE episode for splitting purposes"
        );
    }

    #[test]
    fn all_guards_all_bandits_smoke() {
        for g in ["pd", "lqdg", "lqdg_defender"] {
            for k in [BanditKind::Random, BanditKind::Pursuit, BanditKind::Evasive] {
                let ep = rollout(&cfg(g), k, 77).unwrap();
                assert!(ep.n_steps >= 1 && ep.n_steps <= 1200);
            }
        }
    }
}
