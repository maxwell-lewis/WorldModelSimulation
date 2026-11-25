"""launch_live: imagine arm first, --skip-existing, abort on infra error.
subprocess.run is faked; no LLM, no sims.

Run: .venv-live/bin/python tests/test_launch_live.py
"""
import json
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.launch_study import RC_ABORTED, RC_SKIPPED_DONE  # noqa: E402
from live import launch_live as ll  # noqa: E402
from live.live_lib import record_path  # noqa: E402


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    js = ll.jobs(["pd", "lqdg"], ["live", "live_imagine"], 2)
    check("8 jobs", len(js) == 8)
    check("imagine arm first", [j[2] for j in js] == [True] * 4 + [False] * 4)

    with tempfile.TemporaryDirectory() as d:
        out, logs = Path(d) / "out", Path(d) / "logs"
        out.mkdir()
        logs.mkdir()

        def fake_run(cmd, stdout=None, stderr=None, timeout=None):
            scen = cmd[cmd.index("--scenario") + 1]
            rep = int(cmd[cmd.index("--rep") + 1])
            imagine = "--imagine" in cmd
            err = "URLError: <urlopen error refused>" if scen == "lqdg" else None
            record_path(out, scen, imagine, rep).write_text(json.dumps({"error": err}))
            class R: returncode = 0
            return R()

        with patch("live.launch_live.subprocess.run", fake_run):
            label, rc = ll.run_flight("pd", 0, False, out, logs, 75)
            check("runs a flight", rc == 0 and ll.flight_done(out, "pd", False, 0))
            label, rc = ll.run_flight("pd", 0, False, out, logs, 75, skip_existing=True)
            check("skip-existing", rc == RC_SKIPPED_DONE)
            abort = threading.Event()
            ll.run_flight("lqdg", 0, False, out, logs, 75, abort=abort)
            check("infra error sets abort", abort.is_set())
            check("infra record is not done", not ll.flight_done(out, "lqdg", False, 0))
            label, rc = ll.run_flight("pd", 1, False, out, logs, 75, abort=abort)
            check("no new flights after abort", rc == RC_ABORTED)

        for msg in ("RuntimeError: ollama: out of memory", "HTTPError: HTTP Error 500"):
            record_path(out, "bandit_x", False, 0).write_text(json.dumps({"error": msg}))
            check(f"{msg[:20]} is not done", not ll.flight_done(out, "bandit_x", False, 0))
            check(f"{msg[:20]} is live infra", ll.is_live_infra_error(msg))
        check("agent error is not infra", not ll.is_live_infra_error("ValueError: x"))

        def fake_ollama_err(cmd, stdout=None, stderr=None, timeout=None):
            scen = cmd[cmd.index("--scenario") + 1]
            rep = int(cmd[cmd.index("--rep") + 1])
            record_path(out, scen, False, rep).write_text(
                json.dumps({"error": "RuntimeError: ollama: out of memory"}))
            class R: returncode = 1
            return R()
        with patch("live.launch_live.subprocess.run", fake_ollama_err):
            ab = threading.Event()
            ll.run_flight("pd", 5, False, out, logs, 75, abort=ab)
            check("ollama RuntimeError sets abort", ab.is_set())
            check("ollama record not done", not ll.flight_done(out, "pd", False, 5))

        import subprocess as sp
        seen = {}
        def fake_timeout(cmd, stdout=None, stderr=None, timeout=None):
            seen["timeout"] = timeout
            raise sp.TimeoutExpired(cmd, timeout)
        stale = record_path(out, "pd", False, 7)
        stale.write_text(json.dumps({"error": None}))
        with patch("live.launch_live.subprocess.run", fake_timeout):
            ab = threading.Event()
            label, rc = ll.run_flight("pd", 7, False, out, logs, 75, abort=ab)
            check("timeout passed", seen["timeout"] == ll.FLIGHT_TIMEOUT_S == 5400)
            check("timeout rc -9, no abort", rc == -9 and not ab.is_set())
            check("timed-out flight has no record (resume re-runs)", not stale.exists())
            check("timed-out not done", not ll.flight_done(out, "pd", False, 7))

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
