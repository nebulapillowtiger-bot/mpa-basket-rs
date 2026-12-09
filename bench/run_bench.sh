#!/usr/bin/env bash
# Benchmark mpa-basket across lattice sizes and weightings.
#
# Usage:  bench/run_bench.sh [output.csv]
#
# Reports wall-clock seconds for the full pipeline (load + weights +
# criticality + basket) on hypercubic lattice intervals of growing size, for
# each weighting. Lattices are used because they are generated deterministically
# and their exact answers are known analytically (Section 3.2).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/target/release/mpa-basket"
GEN="$ROOT/examples/generate_lattice.py"
OUT="${1:-$ROOT/bench/results.csv}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [[ ! -x "$BIN" ]]; then
  echo "building release binary first..." >&2
  (cd "$ROOT" && cargo build --release)
fi

# side lengths -> roughly N nodes
LATTICES=(
  "40 40"
  "80 80"
  "160 160"
  "320 320"
  "30 30 30"
  "60 60 60"
)
WEIGHTS=(unit spc spe splc spnp)

echo "lattice,nodes,edges,weight,seconds" > "$OUT"

for sides in "${LATTICES[@]}"; do
  f="$TMP/lat_${sides// /_}.edges"
  python3 "$GEN" $sides > "$f"
  nodes=$("$BIN" info "$f" 2>/dev/null | awk '/^nodes/{print $2}')
  edges=$("$BIN" info "$f" 2>/dev/null | awk '/^edges/{print $2}')
  for w in "${WEIGHTS[@]}"; do
    start=$(python3 -c 'import time; print(time.time())')
    "$BIN" basket "$f" --weight "$w" --budget 0.05 > /dev/null 2>&1
    end=$(python3 -c 'import time; print(time.time())')
    secs=$(python3 -c "print(f'{$end - $start:.4f}')")
    echo "${sides// /x},$nodes,$edges,$w,$secs" | tee -a "$OUT"
  done
done

echo
echo "wrote $OUT"
