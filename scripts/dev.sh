#!/usr/bin/env bash
# One-command developer verification helper for Permanent Underclass.
set -euo pipefail

cmd="${1:-help}"
case "$cmd" in
  check)
    python3 check.py
    git diff --check
    ;;
  rust)
    cargo clippy --workspace -- -D warnings
    cargo test --workspace
    ;;
  python)
    python3 -m pytest -q
    ;;
  pilot)
    echo "Running live single-host private C-Tor split-inference pilot (Linux + tor required)..."
    PU_NODE_LIVE_TOR=1 cargo test -p pu-node --test pilot -- --nocapture
    ;;
  site)
    python3 site/concepts/publish.py
    echo "Built site/dist/. Run 'python3 site/concepts/publish.py --serve' to preview locally."
    ;;
  *)
    cat <<'EOF'
Usage: ./scripts/dev.sh <command>

Commands:
  check   Run fast repo tests, Markdown link checks, and git whitespace check
  rust    Run cargo clippy (-D warnings) and full Rust workspace tests
  python  Run full pytest suite (planner, PyTorch worker, DiLoCo)
  pilot   Run the real end-to-end private C-Tor split-inference pilot (Linux + tor)
  site    Build the public website into site/dist/
EOF
    ;;
esac
