#!/usr/bin/env bash
# Supervisory live arm: 5 scenarios x {live_imagine, live} x 6 reps = 60 flights.
# Start ONLY after the main study has ended (grep "study end" results/main_study.log).
# Safe to rerun (--skip-existing). Run detached:
#   setsid nohup moc/live/run_live_study.sh >/dev/null 2>&1 &
# MOC_LIVE_* env (MOC_LIVE_CHECKPOINT_CAP, MOC_LIVE_IMAGINE_HORIZON) is inherited by
# every flight process. Extra args pass through to launch_live.py. Progress: tail -f moc/results/live_study.log
set -uo pipefail
cd "$(dirname "$0")/.."
unset MOC_OPTIONAL_SKILLS
LOG=results/live_study.log
mkdir -p results
# The last start/end marker must be an end (a resumed study appends a new start),
# and no main-study launcher may be alive.
last=$(grep -E "=== study (start|end)" results/main_study.log 2>/dev/null | tail -1)
if [[ "$last" != *"study end"* ]] || pgrep -f "experiments/launch_study.py" >/dev/null; then
    echo "main study still running; refusing to start $(date '+%F %T')" >>"$LOG"
    exit 3
fi
if ! curl -sf -m 5 "${OLLAMA_HOST:-http://localhost:11434}/api/tags" >/dev/null; then
    echo "=== starting ollama $(date '+%F %T')" >>"$LOG"
    OLLAMA_NUM_PARALLEL=2 OLLAMA_KEEP_ALIVE=30m setsid nohup ollama serve \
          >>results/live_ollama_serve.log 2>&1 </dev/null &
    for _ in $(seq 60); do
        curl -sf -m 2 "${OLLAMA_HOST:-http://localhost:11434}/api/tags" >/dev/null && break
        sleep 1
    done
fi
# Caps decided by run_live_chain.sh's smoke flights; a resume must fly the same ones.
if [ -f results/live_settings.env ]; then
    . results/live_settings.env
    echo "loaded results/live_settings.env: cap=${MOC_LIVE_CHECKPOINT_CAP:-25} horizon=${MOC_LIVE_IMAGINE_HORIZON:-120}" >>"$LOG"
fi
echo "=== live start $(date '+%F %T')" >>"$LOG"
.venv-live/bin/python live/launch_live.py --reps 6 --max-parallel 2 --skip-existing "$@" >>"$LOG" 2>&1
rc=$?
echo "=== live end rc=$rc $(date '+%F %T')" >>"$LOG"
if [ "$rc" -eq 0 ]; then
    .venv-live/bin/python live/analyze_live.py >>"$LOG" 2>&1
fi
exit "$rc"
