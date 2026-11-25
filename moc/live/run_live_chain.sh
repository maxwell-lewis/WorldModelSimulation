#!/usr/bin/env bash
# Detached overnight driver for the supervisory live arm:
#   wait for the main study -> smoke flights (imagine / plain) -> apply the spec's
#   risk rules from the smoke numbers -> exec run_live_study.sh.
# Start: setsid nohup moc/live/run_live_chain.sh >/dev/null 2>&1 &
# Log: moc/results/live_study.log. Exit: 4 main study never ended (16 h), 5 main study
# ended nonzero, 6 a smoke flight errored. Extra args pass through to run_live_study.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
unset MOC_OPTIONAL_SKILLS
mkdir -p results
LOG=results/live_study.log
exec >>"$LOG" 2>&1
OLL="${OLLAMA_HOST:-http://localhost:11434}"
echo "=== chain start $(date '+%F %T')"

main_ended() {
    local last
    last=$(grep -E "=== study (start|end)" results/main_study.log 2>/dev/null | tail -1)
    [[ "$last" == *"study end"* ]] && ! pgrep -f "experiments/launch_study.py" >/dev/null
}
waited=0
until main_ended; do
    if [ "$waited" -ge 57600 ]; then
        echo "main study did not end within 16 h; giving up $(date '+%F %T')"
        exit 4
    fi
    sleep 300
    waited=$((waited + 300))
done
last=$(grep -E "=== study (start|end)" results/main_study.log | tail -1)
echo "main study ended: $last"
if [[ "$last" != *"rc=0"* ]]; then
    echo "main study did not end with rc=0; not launching $(date '+%F %T')"
    exit 5
fi

if ! curl -sf -m 5 "$OLL/api/tags" >/dev/null; then
    echo "=== starting ollama $(date '+%F %T')"
    OLLAMA_NUM_PARALLEL=2 OLLAMA_KEEP_ALIVE=30m setsid nohup ollama serve \
        >>results/live_ollama_serve.log 2>&1 </dev/null &
    for _ in $(seq 60); do
        curl -sf -m 2 "$OLL/api/tags" >/dev/null && break
        sleep 1
    done
fi

echo "=== smoke flights $(date '+%F %T')"
rm -rf results/live_smoke results/live_smoke_imagine
# Both arms at once, as production runs 2 flights in parallel, so the timing
# rule sees contended wall times. Same 5400 s bound as the launcher.
timeout 5400 .venv-live/bin/python live/run_one_flight.py --scenario lqdg_hybrid --rep 0 \
    --out-dir results/live_smoke_imagine --imagine &
p1=$!
timeout 5400 .venv-live/bin/python live/run_one_flight.py --scenario lqdg_hybrid --rep 0 \
    --out-dir results/live_smoke &
p2=$!
wait "$p1"; echo "smoke imagine rc=$?"
wait "$p2"; echo "smoke plain rc=$?"

# prints "<median elapsed_s> <median imagine call_wall_s> <n_errors>"
read -r med_elapsed med_call n_err < <(.venv-live/bin/python -c '
import glob, json, statistics as st
recs = [json.load(open(f)) for d in ("live_smoke", "live_smoke_imagine")
        for f in glob.glob(f"results/{d}/*.json")]
errs = [r.get("error") for r in recs if r.get("error")]
for e in errs:
    print("SMOKE ERROR:", e, file=__import__("sys").stderr)
el = [r["elapsed_s"] for r in recs if "elapsed_s" in r]
calls = [e["call_wall_s"] for r in recs for e in r.get("imagine_log") or [] if "call_wall_s" in e]
print(round(st.median(el), 1) if el else -1, round(st.median(calls), 1) if calls else 0,
      len(errs) + (0 if len(recs) == 2 else 1))
')
echo "smoke: median elapsed ${med_elapsed} s, median imagine call ${med_call} s, errors ${n_err}"
if [ "${n_err:-1}" -ne 0 ]; then
    echo "smoke flight(s) failed or missing; not launching $(date '+%F %T')"
    exit 6
fi
if awk "BEGIN{exit !($med_elapsed > 600)}"; then
    export MOC_LIVE_CHECKPOINT_CAP=15
    echo "decision: median elapsed ${med_elapsed} s > 600 -> MOC_LIVE_CHECKPOINT_CAP=15"
else
    echo "decision: median elapsed ${med_elapsed} s <= 600 -> checkpoint cap stays 25"
fi
if awk "BEGIN{exit !($med_call > 60)}"; then
    export MOC_LIVE_IMAGINE_HORIZON=90
    echo "decision: median imagine call ${med_call} s > 60 -> MOC_LIVE_IMAGINE_HORIZON=90"
elif awk "BEGIN{exit !($med_call <= 0)}"; then
    echo "decision: no imagine calls in the smoke flight (not measured) -> imagine horizon stays 120"
else
    echo "decision: median imagine call ${med_call} s <= 60 -> imagine horizon stays 120"
fi
# Persist the decisions so a manual resume (run_live_study.sh) flies the same caps.
{
    echo "# written by run_live_chain.sh $(date '+%F %T') from the smoke flights"
    [ -n "${MOC_LIVE_CHECKPOINT_CAP:-}" ] && echo "export MOC_LIVE_CHECKPOINT_CAP=$MOC_LIVE_CHECKPOINT_CAP"
    [ -n "${MOC_LIVE_IMAGINE_HORIZON:-}" ] && echo "export MOC_LIVE_IMAGINE_HORIZON=$MOC_LIVE_IMAGINE_HORIZON"
    true
} > results/live_settings.env
echo "=== chain launching run_live_study.sh $(date '+%F %T')"
exec live/run_live_study.sh "$@"
