#!/usr/bin/env bash
# Fast-cadence wrapper for fly_cli.py: check-ins every 20-30 s, checkpoint cap 32.
# Used for the Opus (Claude Code subagent) live flights.
cd "$(dirname "$0")/.." || exit 1
MOC_LIVE_NEXT_S_MAX=30 MOC_LIVE_NEXT_S_DEFAULT=30 MOC_LIVE_CHECKPOINT_CAP=32 \
    exec .venv-live/bin/python live/fly_cli.py "$@"
