#!/usr/bin/env bash
# Precompute launcher: oracle(lqdg_defender_hard) + 14 missing BO seeds.
# Each job is pinned to a single BLAS/OMP thread so 15 procs share 24 cores
# without oversubscription. Per-seed BO files are additive; oracle writes to a
# temp dir so it cannot clobber oracle_results/summary.json. Merges are done
# afterward (in the foreground), NOT here.
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PY="$ROOT/.venv/bin/python"
LOGS="$ROOT/run_logs/precompute"
mkdir -p "$LOGS" "$ROOT/oracle_results/_hard_tmp"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

echo "[precompute] start $(date -Is)"
pids=()

# --- Oracle: lqdg_defender_hard, budget 2000, restarts 3 -> temp dir ---
( "$PY" -m oracle.run_oracle --scenario lqdg_defender_hard --budget 2000 \
    --restarts 3 --objective constrained --out "$ROOT/oracle_results/_hard_tmp" \
    > "$LOGS/oracle_hard.log" 2>&1 ) &
pids+=($!)
echo "[precompute] launched oracle lqdg_defender_hard pid=$!"

# --- BO missing seeds (budget 300, one process per seed) ---
launch_bo () {  # scenario seed
  local scen="$1" seed="$2"
  ( "$PY" -m bo.run_bo --scenario "$scen" --seed_start "$seed" --opt_seeds 1 \
      --budget 300 --objective constrained --no_figs --out "$ROOT/bo_results" \
      > "$LOGS/bo_${scen}__seed${seed}.log" 2>&1 ) &
  pids+=($!)
  echo "[precompute] launched BO $scen seed=$seed pid=$!"
}

for s in 1 2 3;        do launch_bo lqdg "$s"; done
for s in 1 2;          do launch_bo lqdg_defender_easy "$s"; done
for s in 0 1 3 4;      do launch_bo lqdg_hybrid "$s"; done
for s in 0 1 2 3 4;    do launch_bo lqdg_defender_hard "$s"; done

echo "[precompute] ${#pids[@]} jobs running; waiting ..."
fail=0
for p in "${pids[@]}"; do
  wait "$p" || { echo "[precompute] pid $p exited nonzero"; fail=$((fail+1)); }
done
echo "[precompute] all jobs done $(date -Is); failures=$fail"
