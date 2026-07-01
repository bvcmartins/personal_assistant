#!/usr/bin/env bash
# Start the personal_assistant app: preflight -> build image -> run container -> verify health.
#
#   bash start.sh                # build + (re)start the container
#   bash start.sh --no-build     # just (re)start using the existing image
#
# Dependencies it checks (warns, doesn't hard-fail):
#   - vLLM   on :8000  (REQUIRED for chat — usually only up outside v3 training)
#   - ragu   on :8600  (long-term memory; app falls back to in-process if down)
set -euo pipefail

# podman in some shells (e.g. the VSCodium snap) needs the rootless XDG env; harmless otherwise.
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="localhost/personal-assistant:latest"
PORT="8502"
BUILD=1
[ "${1:-}" = "--no-build" ] && BUILD=0

cd "$PROJECT_DIR"

# ── preflight ───────────────────────────────────────────────────────────────
echo "── preflight ──"
if curl -fsS --max-time 4 http://localhost:8000/v1/models >/dev/null 2>&1; then
    echo "  ✓ vLLM reachable on :8000"
else
    echo "  ✗ vLLM NOT reachable on :8000 — chat will fail until it's up."
    echo "    (vLLM is stopped during v3 training; start it in the blackout window.)"
fi
if curl -fsS --max-time 4 http://localhost:8600/healthz >/dev/null 2>&1; then
    echo "  ✓ ragu reachable on :8600 (long-term memory)"
else
    echo "  ! ragu NOT reachable on :8600 — app will fall back to in-process memory."
fi

# ── build ───────────────────────────────────────────────────────────────────
if [ "$BUILD" -eq 1 ]; then
    echo "── build image ──"
    podman build -f deploy/Containerfile -t "$IMAGE" "$PROJECT_DIR"
else
    echo "── skipping build (--no-build) ──"
    podman image exists "$IMAGE" || { echo "ERROR: image $IMAGE missing; run without --no-build."; exit 1; }
fi

# ── run (delegates to the canonical launcher: stop/rm + podman run + secrets) ─
echo "── start container ──"
bash "$PROJECT_DIR/src/start_container.sh"

# ── verify ──────────────────────────────────────────────────────────────────
echo "── verify health ──"
for i in $(seq 1 30); do
    if curl -fsS --max-time 4 "http://localhost:${PORT}/_stcore/health" >/dev/null 2>&1; then
        echo "  ✓ Streamlit healthy after ${i}s"
        echo
        echo "Personal Assistant is up:  http://airig.local:${PORT}   (or http://localhost:${PORT})"
        exit 0
    fi
    sleep 1
done
echo "  ✗ health check did not pass in 30s — recent logs:"
podman logs --tail 30 personal-assistant 2>&1 || true
exit 1
