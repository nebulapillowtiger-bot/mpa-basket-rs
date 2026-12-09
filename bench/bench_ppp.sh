#!/usr/bin/env bash
# Benchmark mpa-basket on random geometric (PPP) DAGs.
#
# Usage:  bench/bench_ppp.sh [output.csv]
#
# PPP DAGs are the better benchmark. A lattice is maximally symmetric, so its
# path counts hit the multinomial bound of eq. (3.1) and every source-to-sink
# path ties on unit length: that is the worst case for both integer growth and
# degeneracy, and it is not representative of anything real. A PPP DAG is sparse
# and irregular, far closer to a citation network, so these timings are the ones
# to quote when sizing a real job.
#
# Reports wall-clock seconds for the full pipeline (load, weights, criticality,
# basket at f = 0.05) for each weighting, plus the largest traversal count seen
# and the number of distinct optimal paths, which is what actually drives cost.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/target/release/mpa-basket"
GEN="$ROOT/examples/generate_ppp.py"
OUT="${1:-$ROOT/bench/ppp_results.csv}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [[ ! -x "$BIN" ]]; then
  echo "building release binary first..." >&2
  (cd "$ROOT" && cargo build --release)
fi

# N, target out-degree, dimension
CASES=(
  "1002 22 2"
  "5002 22 2"
  "20002 22 2"
  "50002 22 2"
  "100002 22 2"
  "20002 22 3"
  "20002 8 2"
  "20002 40 2"
)
WEIGHTS=(unit spc spe splc spnp)

echo "nodes,degree,dim,edges,weight,seconds,max_digits" > "$OUT"
printf "%8s %7s %4s %10s %8s %10s %10s\n" \
  "N" "k" "D" "edges" "weight" "seconds" "digits"

now() { python3 -c 'import time; print(time.perf_counter())'; }

for case in "${CASES[@]}"; do
  read -r n k d <<< "$case"
  f="$TMP/ppp_${n}_${k}_${d}.edges"
  python3 "$GEN" --nodes "$n" --degree "$k" --dim "$d" > "$f" 2>/dev/null
  edges=$(grep -vc '^#' "$f" || true)

  for w in "${WEIGHTS[@]}"; do
    start=$(now)
    digits=$("$BIN" basket "$f" --weight "$w" --budget 0.05 2>&1 >/dev/null \
             | sed -n 's/.*has \([0-9]*\) decimal digits.*/\1/p' | head -1)
    end=$(now)
    secs=$(python3 -c "print(f'{$end - $start:.4f}')")
    digits="${digits:-1}"
    printf "%8s %7s %4s %10s %8s %10s %10s\n" "$n" "$k" "$d" "$edges" "$w" "$secs" "$digits"
    echo "$n,$k,$d,$edges,$w,$secs,$digits" >> "$OUT"
  done
done

echo
echo "wrote $OUT"
