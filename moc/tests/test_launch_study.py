"""launch_study.py resume + infrastructure-abort logic, with the cell subprocess faked.

A full study is ~250 cells / ~12 h. If it dies part way (memory kill), the
rerun with --skip-existing must pick up where it stopped, including a
router_with_playbook chain mid-way (keep its playbook, run only missing reps).
If Ollama dies (earlyoom prefers killing it), every later cell would fail
instantly on a connection error and still write a record; the launcher must
stop launching instead, and such records must count as not done.

Run: .venv/bin/python tests/test_launch_study.py
"""
import json
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import launch_study as ls


def _write(out: Path, scen, cond, rep, error=None):
    (out / f"{scen}__{cond}__rep{rep}.json").write_text(json.dumps({"error": error}))


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    check("infra: connection refused",
          ls.is_infra_error("URLError: <urlopen error [Errno 111] Connection refused>"))
    check("infra: server died mid-request",
          ls.is_infra_error("RemoteDisconnected: Remote end closed connection without response"))
    check("infra: timeout", ls.is_infra_error("TimeoutError: timed out"))
    check("not infra: model 500", not ls.is_infra_error("HTTPError: HTTP Error 500: Internal Server Error"))
    check("not infra: none", not ls.is_infra_error(None))

    with tempfile.TemporaryDirectory() as t:
        out, logs = Path(t) / "runs", Path(t) / "logs"
        out.mkdir(); logs.mkdir()
        check("done: missing record", not ls.cell_done(out, "pd", "tuner_no_playbook", 0))
        _write(out, "pd", "tuner_no_playbook", 0)
        check("done: clean record", ls.cell_done(out, "pd", "tuner_no_playbook", 0))
        _write(out, "pd", "tuner_no_playbook", 1, "HTTPError: HTTP Error 500: Internal Server Error")
        check("done: model-error record counts", ls.cell_done(out, "pd", "tuner_no_playbook", 1))
        _write(out, "pd", "tuner_no_playbook", 2, "URLError: <urlopen error [Errno 111] Connection refused>")
        check("done: infra-error record does not count", not ls.cell_done(out, "pd", "tuner_no_playbook", 2))

        calls = []

        def fake_run(error):
            def run(cmd, stdout=None, stderr=None):
                a = dict(zip(cmd[2::2], cmd[3::2]))
                calls.append((a["--scenario"], a["--condition"], int(a["--rep"])))
                _write(Path(a["--out-dir"]), a["--scenario"], a["--condition"], int(a["--rep"]), error)
                return SimpleNamespace(returncode=0)
            return run

        abort = threading.Event()
        common = dict(sim_cap=50, turn_cap=30, playbook_path=None, imagine=False)

        # skip_existing skips a done cell without launching it
        with patch.object(ls.subprocess, "run", fake_run(None)):
            lbl, rc = ls.run_cell("pd", "tuner_no_playbook", 0, out, logs, **common,
                                  skip_existing=True, abort=abort)
        check("skip: done cell not relaunched", calls == [] and rc == ls.RC_SKIPPED_DONE)

        # an infra error sets the abort flag ...
        with patch.object(ls.subprocess, "run", fake_run("URLError: <urlopen error [Errno 111] Connection refused>")):
            ls.run_cell("lqdg", "tuner_no_playbook", 0, out, logs, **common, abort=abort)
        check("abort: infra error sets the flag", abort.is_set())
        # ... and later cells are not launched
        calls.clear()
        with patch.object(ls.subprocess, "run", fake_run(None)):
            lbl, rc = ls.run_cell("lqdg", "tuner_no_playbook", 1, out, logs, **common, abort=abort)
        check("abort: later cells not launched", calls == [] and rc == ls.RC_ABORTED)

        # E chain resume: keep the playbook, run only missing reps
        abort.clear(); calls.clear()
        pb = out / "_playbook_pd.json"
        pb.write_text('{"lessons": ["keep me"]}')
        _write(out, "pd", "router_with_playbook", 0)
        _write(out, "pd", "router_with_playbook", 1)
        with patch.object(ls.subprocess, "run", fake_run(None)):
            res = ls.run_e_chain("pd", 4, out, logs, 50, 30, skip_existing=True, abort=abort)
        check("E resume: playbook kept", pb.exists() and "keep me" in pb.read_text())
        check("E resume: only missing reps run", calls == [("pd", "router_with_playbook", 2),
                                                            ("pd", "router_with_playbook", 3)])
        check("E resume: four results", len(res) == 4)

        # E chain fresh (no skip_existing): playbook reset, all reps run
        calls.clear()
        with patch.object(ls.subprocess, "run", fake_run(None)):
            ls.run_e_chain("pd", 2, out, logs, 50, 30, abort=abort)
        check("E fresh: playbook reset", not pb.exists() or "keep me" not in pb.read_text())
        check("E fresh: all reps run", [c[2] for c in calls] == [0, 1])

        # E chain stops at abort
        calls.clear()
        with patch.object(ls.subprocess, "run", fake_run("RemoteDisconnected: x")):
            res = ls.run_e_chain("lqdg", 3, out, logs, 50, 30, abort=abort)
        check("E abort: chain stops after the infra failure", len(calls) == 1
              and [rc for _, rc in res][1:] == [ls.RC_ABORTED, ls.RC_ABORTED])

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
