#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY_BIN="$PYTHON_BIN"
elif command -v python3.12 >/dev/null 2>&1 && python3.12 -c 'import pytest' 2>/dev/null; then
  PY_BIN="python3.12"
elif command -v python3 >/dev/null 2>&1 && python3 -c 'import sys, pytest; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  PY_BIN="python3"
else
  PY_BIN="python3"
fi

echo "=== Track 3.2 HiSim-Pro v0.3.1 Standalone Verification ==="
"$PY_BIN" --version

echo "--- [1/5] Hygiene gate (no local home paths, no AppleDouble ._*) ---"
"$PY_BIN" - <<'PY'
from pathlib import Path
import re
import sys

root = Path(".")
home_re = re.compile(r"/" + r"Users/[A-Za-z0-9._-]+/")
bad_paths = []
apple_junk = []
for p in root.rglob("*"):
    rel = p.relative_to(root)
    if any(part in {".git", "__pycache__", ".pytest_cache", "dist", "build", "release"} for part in rel.parts):
        continue
    if p.name.startswith("._"):
        apple_junk.append(str(rel))
    if p.is_file() and p.suffix in {".py", ".cpp", ".h", ".md", ".sh", ".toml", ".json", ".txt", ".html"}:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if home_re.search(txt):
            bad_paths.append(str(rel))

if apple_junk:
    print("FAIL: AppleDouble junk found:", apple_junk, file=sys.stderr)
    sys.exit(1)
if bad_paths:
    print("FAIL: Local home path found:", bad_paths, file=sys.stderr)
    sys.exit(1)
print("Hygiene OK: 0 AppleDouble, 0 local home paths.")
PY

echo "--- [2/5] Full pytest suite (132 tests) ---"
PYTHONPATH=. OMP_NUM_THREADS=1 "$PY_BIN" -m pytest -q tests

echo "--- [3/5] Single-command C++20 ASan/UBSan + 9-policy Native Heap + Roofline + 18-cell Oracle audit ---"
PYTHONPATH=. OMP_NUM_THREADS=1 "$PY_BIN" -m src.hisim_pro.cli audit

echo "--- [4/5] Real-trace Prefix-Tree Calibration & Latency/VRAM Pareto smoke check ---"
PYTHONPATH=. OMP_NUM_THREADS=1 "$PY_BIN" -m src.hisim_pro.cli pareto \
  --trace benchmarks/sample_production_agentic_trace.jsonl \
  --format auto --hw-profile h100_qwen7b --l1-caps 384,512 \
  --chunk-sizes 256,2048 --prefill-priorities prefill_first,sarathi_hybrid \
  --offload-tiers hbm_only,l1_l2_l3 --use-native-heap >/dev/null
echo "Pareto CLI smoke OK."

echo "--- [5/5] Optional gitleaks check ---"
if command -v gitleaks >/dev/null 2>&1; then
    gitleaks detect --no-git --redact --source "$ROOT_DIR" --exit-code 1
else
    echo "gitleaks not installed in this container; skipping optional check."
fi

echo "=== ALL TRACK 3.2 HISIM-PRO CHECKS PASSED ==="
