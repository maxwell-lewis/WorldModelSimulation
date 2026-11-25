#!/usr/bin/env bash
# Main MoC agent study: 5 scenarios x 5 conditions x 10 reps = 250 cells, imagine off.
#
# Safe to rerun: --skip-existing resumes where a killed run stopped (an E chain
# continues from its first missing rep and keeps its playbook). Starts Ollama
# if it is not answering. ~11 h at --max-parallel 2 (2 beat 4 on throughput
# in the pilots: the GPU serialises LLM calls and 4 x 32k-ctx slots ran the
# machine out of memory).
#
# Run detached so a closed terminal or an idle-session reaper cannot kill it:
#   setsid nohup moc/experiments/run_main_study.sh >/dev/null 2>&1 &
# Extra args pass through to launch_study.py (e.g. --reps 6).
# Progress: tail -f moc/results/main_study.log
set -uo pipefail
cd "$(dirname "$0")/.."
unset MOC_OPTIONAL_SKILLS
LOG=results/main_study.log
mkdir -p results

if ! curl -sf -m 5 "${OLLAMA_HOST:-http://localhost:11434}/api/tags" >/dev/null; then
    echo "=== starting ollama $(date '+%F %T')" >>"$LOG"
    OLLAMA_NUM_PARALLEL=2 OLLAMA_KEEP_ALIVE=30m setsid nohup ollama serve \
        >results/ollama_serve.log 2>&1 </dev/null &
    for _ in $(seq 60); do
        curl -sf -m 2 "${OLLAMA_HOST:-http://localhost:11434}/api/tags" >/dev/null && break
        sleep 1
    done
fi

echo "=== study start $(date '+%F %T')" >>"$LOG"
.venv/bin/python experiments/launch_study.py --mode full --max-parallel 2 \
    --skip-existing "$@" >>"$LOG" 2>&1
rc=$?
echo "=== study end rc=$rc $(date '+%F %T')" >>"$LOG"
if [ "$rc" -eq 0 ]; then
    .venv/bin/python experiments/analyze_study.py >>"$LOG" 2>&1
    echo "=== analysis written: results/REPORT.md $(date '+%F %T')" >>"$LOG"
fi
exit "$rc"
