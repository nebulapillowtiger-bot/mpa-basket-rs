# mpa-basket (Rust)

A fast, exact implementation of the methods in ***Understanding Main Path
Analysis*** (H.C.W. Price & T.S. Evans, [arXiv:2512.12355](https://arxiv.org/abs/2512.12355)).

Main path analysis picks a single "most important" path through a citation
network. The paper's conclusion is that a single path is the wrong object: many
near-optimal paths pick out different key nodes. Instead it proposes a **basket**
of nodes selected by **generalised criticality**, and finds that the nodes with
zero *unit* criticality usually contain the whole SPE main path and much of the
SPC main path, while being far cheaper to compute.

This crate computes all of it.

This repository is the complete public Rust release of the reusable
methodology. It contains the implementation, equation-linked documentation,
deterministic lattice and random-geometric-DAG examples, and exact tests. It
does not include the private paper-specific simulation pipeline or licensed
empirical datasets.

## What it implements

| Concept | Paper | Notes |
|---|---|---|
| Traversal counts SPC | eq. (2.5a) | exact arbitrary-precision integers |
| SPLC, SPNP variants | App. A.3 | same sweeps, different boundary conditions |
| Search Path Entropy, `SPE = ln(SPC)` | eq. (2.8a) | fixed-point, not `f64` |
| Generalised height / depth | eqs. (2.12), (2.13) | any weighting |
| Generalised criticality `c^(G)(v)` | eq. (2.15) | |
| Basket `B^(G)(f)` | eq. (2.16) | threshold semantics, ties included |
| Basket coverage `phi(P,B)` | eq. (2.17) | |
| Longest / main paths | eqs. (2.3), (2.7), (2.10) | deterministic tie-breaking |
| Shortest, greedy-degree, random paths | §2.3.3–2.3.4 | comparison baselines |
| Relative-criticality distribution | Table 3 | exact integer comparisons |

The greedy perpendicular distance path and the geodesic (§2.3.1–2.3.2) need an
embedding space, so they are only defined for the toy models and are not
included here.

## Install

```bash
cargo build --release
```

The binary lands at `target/release/mpa-basket`. There are no system
dependencies — in particular no GMP/MPFR.

## Use

```bash
mpa-basket info      network.edges
mpa-basket prepare   raw.txt network.edges     # drop self-loops, duplicates and cycles
mpa-basket basket    network.edges --weight unit --budget 0.05 --output basket.csv
mpa-basket paths     network.edges --weights unit,spc,spe
mpa-basket coverage  network.edges --budgets 0,0.01,0.05
```

Input is a plain edge list, one `source target` pair per line, whitespace/comma/
tab delimited; `#` and `%` lines are ignored. Use `--reverse` if your file is in
`citing cited` order and you want information-flow direction.

Where the input has several sources or sinks, an **induced interval** is built by
attaching a synthetic global source and sink (§5). This leaves SPC/SPE path
counts on the original edges unchanged.

The two synthetic nodes are never reported as part of your network. Node and
edge counts, critical-node counts, basket sizes and membership, coverage, path
edge counts, path node lists and degrees all describe the original graph. The greedy-degree path compares original degrees, the local searches start
from the heaviest edge leaving a source (or entering a sink), the key-route
search takes its key edge from the original edges, and SPLC and SPNP count the
nodes of the network, not the synthetic ones, as origins and destinations. Quantities defined on
the interval itself still include the two synthetic end edges, and the output
says so when that applies: `H^(G)`, height and depth in `basket`, and the path
weights `L[...]` in `paths`, which are the objective each main path maximises.
Library callers get the same behaviour from `prepare`, which marks the two
synthetic nodes on the DAG (`Dag::synthetic_ends`).

### Weightings

`unit`, `spc`, `spe`, `splc`, `splc-entropy`, `spnp`, `spnp-entropy`.

`spe` is shorthand for the entropy form of `spc`.

## Reproducing results from the paper

Table 1 — paths on the (15,17,19) cubic lattice:

```bash
python3 examples/generate_lattice.py 15 17 19 > lattice.edges
mpa-basket paths lattice.edges --weights unit,spc,spe
```

gives SPC main path weight `7.1847e22` and SPE weight `2465.83` (paper: `7.185e22`
and `2.466e3`), with every path at unit length 51 and the SPE weight under the
eq. (3.11) bound of `51 x 52 x ln 3 ≈ 2914`.

Table 3 — relative criticality on the 78x71 lattice (N = 5538, so side lengths
77 and 70):

```bash
python3 examples/generate_lattice.py 77 70 > lat.edges
mpa-basket basket lat.edges --weight spc --budget 0
mpa-basket basket lat.edges --weight spe --budget 0
```

reproduces all eight tabulated values exactly:

| `c/c_max` ≤ | 0.01 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|
| SPC | 13.3% | 24.8% | 35.0% | 52.3% |
| SPE | 38.5% | 61.3% | 73.2% | 84.8% |

## Main path search strategies

Appendix A.3 notes that results are "sensitive to path-selection strategy
(local versus global versus key-route)". All four are available:

```bash
mpa-basket paths network.edges --search global,local,local-backward,key-route
```

| Strategy | What it does | Cost |
|---|---|---|
| `global` | maximise total path weight by DP — eqs. (2.3), (2.7), (2.10) | O(N + E) |
| `local` | greedy forward: always take the heaviest outgoing edge | O(E) worst case |
| `local-backward` | greedy backward from the sink — Appendix A.3's "convergent streams" | O(E) worst case |
| `key-route` | start from the heaviest edge, extend greedily both ways | O(E) worst case |

Conventions, where the literature has more than one:

- `global` maximises the path weight on the interval, which on a network with
  several sources or sinks includes the two synthetic end edges. A search that
  sums real edges only, as Pajek does, can return a different path there. The
  two agree when there is one source and one sink.
- `local` starts with the heaviest edge leaving any source, and
  `local-backward` with the heaviest edge entering any sink. Batagelj (2003)
  instead starts from the source with the most paths below it.
- Each search returns one path. Where edges tie, the smallest-indexed is taken;
  Liu and Lu (2012) keep all tied edges.
- `key-route` is the local key-route search from the single heaviest edge.

They genuinely disagree. On a 9x8 lattice under SPC, forward and backward local
search return paths of weight 106762 and 96752 respectively, while the global
optimum is 106762.

## Counting degenerate optima

The paper's central claim is that a single "main path" overstates precision,
because many paths tie for optimal. `--degeneracy` measures that exactly:

```bash
$ mpa-basket paths lattice_9_8.edges --weights unit,spc,spe --degeneracy
# distinct optimal paths under unit  24310
# distinct optimal paths under spc   1
# distinct optimal paths under spe   1
```

On that 9x8 lattice every path has the same unit length, so all C(17,8) = 24,310
of them are optimal: reporting one unit-weight "main path" picks arbitrarily
from 24,310 equally good candidates. SPC and SPE each admit exactly one. The
count is exact (`BigUint`) and costs one extra sweep. For the entropy weightings
"optimal" means equal at the 18-decimal fixed scale described under Numerical
notes, so paths whose true weights differ by less than that are counted as tied.

## Basket tie rules

Equation (2.16) defines `B(f) = { v : c_v <= c_r }`, which includes every node
tied at the threshold criticality, so the basket can exceed `f|V|`. That is the
default here and is used by the corrected paper tables.

Pass `--exact-rank` (or `TieRule::ExactRank`) for a fixed-size comparison that
takes exactly `round(f|V|)` nodes, ignoring ties. This preserves the convention
used by earlier draft tables:

```bash
mpa-basket coverage network.edges --budgets 0,0.01,0.05 --exact-rank
```

The two agree wherever the critical set is small relative to the budget, which
covers most networks, but diverge sharply on small ones. For the 39-node DNA
historiograph, 14 nodes are unit-critical against an `f = 1%` budget of zero
nodes: eq. (2.16) and the corrected paper give 100% coverage, while exactly-`r`
gives 0%.

Rounding is half-away-from-zero, not banker's rounding: for a 90-node graph at
`f = 5%`, `0.05 * 90 = 4.5` exactly, and the two conventions differ by a node.

## Numerical notes

**Path counts are exact.** SPC weights grow factorially and routinely run to
hundreds of digits (§2.6, Fig. D.1); everything is `BigUint`, never `f64`.

**Entropies are computed in fixed point.** `ln` is evaluated by an `atanh`
series in `BigUint` fixed-point arithmetic at 36 working decimal places, then
rounded to 18. This matters: the original research code evaluated `ln` of a
`BigUint` in `f64` and, for values above the `f64` range (>308 digits), returned
a result low by exactly `ln 2`. That defect is latent in the published pipeline —
`find_longest_path_spe` uses a separate scaled-integer route and every other
caller discards the `f64` value — but this crate cannot reproduce it, and a
regression test (`ln_has_no_off_by_ln2_at_the_f64_boundary`) pins it down.

Each edge weight is the sum of two logarithms rounded to 18 places, so it can
differ from the correctly rounded `ln(W_u X_v)` by one unit in the last place.
Finite precision can therefore split a mathematically exact path tie. On the highly symmetric `(15,17,19)` lattice, an
exact-product oracle gives 58 SPE-critical nodes on 24 optimal paths; the
released 18-place weights preserve the 58-node critical set but retain 16 of
those tied paths. This is why the CLI defines and reports its fixed scale
explicitly instead of claiming exact real-log tie recovery. The paper's
reported 78x71 lattice fractions and Appendix C.1 quantiles agree with the
exact-product oracle at their printed precision.

**Entropy uses eq. (2.8a) directly**, `G^(spe)_vu = ln(W_u) + ln(X_v)`, so it
takes `2N` logarithms rather than `E` logarithms of `W_u * X_v` products. On
large citation networks this is the dominant saving.

**Ties are broken deterministically.** When two predecessors give a node the
same height, the smaller-indexed one is kept (App. B.2.4). That is a local rule
and does not make the whole path lexicographically smallest. Node indices
follow first appearance in the edge list, so reordering the input can change
which of several tied paths is reported. Because optimal paths are frequently degenerate — that is one
of the paper's central points — a reported *path* may differ between runs of
different implementations while its *weight* is identical. Compare weights and
baskets, not node sequences.

## Complexity and measured performance

Both sweeps are O(N + E) in the number of big-integer operations. The integers
themselves grow with network size, so wall-clock cost is super-linear in
practice.

Full pipeline — load, weights, criticality, basket at `f = 0.05` — on an
Apple-silicon laptop, via `bench/run_bench.sh`:

| lattice | nodes | edges | unit | spc | spe | splc | spnp |
|---|---|---|---|---|---|---|---|
| 40x40 | 1,681 | 3,280 | 0.06s | 0.06s | 0.08s | 0.09s | 0.07s |
| 80x80 | 6,561 | 12,960 | 0.08s | 0.08s | 0.17s | 0.07s | 0.07s |
| 160x160 | 25,921 | 51,520 | 0.09s | 0.11s | 0.89s | 0.14s | 0.10s |
| 320x320 | 103,041 | 205,440 | 0.14s | 0.28s | 1.80s | 0.27s | 0.27s |
| 30x30x30 | 29,791 | 86,490 | 0.09s | 0.11s | 0.57s | 0.11s | 0.11s |
| 60x60x60 | 226,981 | 669,780 | 0.29s | 0.56s | 4.10s | 0.53s | 0.59s |

Unit weights are essentially free. SPC, SPLC and SPNP cost about twice unit.
SPE is the expensive one — it needs `2N` big-integer logarithms on top of the
counts — which is a concrete argument for the paper's practical recommendation
to work with the unit-criticality basket.

The lattice is the worst case for integer growth: it is maximally symmetric, so
path counts hit the multinomial bound of eq. (3.1). Real citation networks of
the same size carry smaller counts and run faster.

### Random geometric (PPP) DAGs — the realistic case

Lattices are pathological. Random geometric DAGs (Section 4) are sparse and
irregular, much closer to a citation network, so these are the numbers to use
when sizing a real job. Via `bench/bench_ppp.sh`, at `k_target = 22`, `D = 2`:

| nodes | edges | unit | spc | spe | splc | spnp | SPC digits |
|---|---|---|---|---|---|---|---|
| 1,002 | 18,568 | 0.07s | 0.07s | 0.09s | 0.07s | 0.07s | 25 |
| 5,002 | 102,968 | 0.08s | 0.12s | 0.18s | 0.11s | 0.10s | 58 |
| 20,002 | 426,694 | 0.17s | 0.27s | 0.54s | 0.25s | 0.26s | 118 |
| 50,002 | 1,078,553 | 0.37s | 0.71s | 1.47s | 0.73s | 0.70s | 188 |
| 100,002 | 2,166,453 | 1.31s | 1.76s | 3.96s | 1.64s | 1.65s | 266 |

Two things worth noting. SPE costs only about 2–3x unit here, against 15–20x on
a lattice of similar size — the lattice's symmetry inflates the path counts and
so the cost of every logarithm. And the largest SPC traversal count reaches 266
decimal digits at 100k nodes — already far past the 16 digits `f64` represents
exactly, which is why the arithmetic is exact throughout.

Generate your own with `examples/generate_ppp.py`, which implements eq. (4.1)
and the radius of eq. (4.2) — at `N = 1002, k = 22, D = 2` it gives
`R = 0.167366`, matching the paper's Fig. 8 value of 0.16737.

## Status

Unit tests: `cargo test` — 36 tests, with exact-integer assertions against the
analytic results of Section 3.2: multinomial path counts (eq. 3.1) at every
node, the anti-diagonal cut identity, unit-criticality of every lattice node,
fixed-point entropy checks against exact product ordering, a regression test for
symmetric-tie splitting, and a guard on the `ln(2)` defect described above.

Cross-validated against an independent Python implementation, `mpa-basket-py`,
which takes a deliberately different route to the logarithms (`Decimal.ln`
rather than a fixed-point `atanh` series), so agreement is evidence rather than
a tautology. The harness compares summary blocks, per-node criticality, basket
membership, path weights and the full coverage table under both tie rules
across lattices from 5x3 to 40x40, plus lattices with their corners removed so
that an induced interval is needed: **91/91 checks pass, exact agreement**.

```bash
cd ../mpa-basket-py
python3 tools/cross_validate.py --rust-bin ../mpa-basket-rs/target/release/mpa-basket
```

Together with the independent Python implementation, this repository provides
the public code and worked methodology needed to apply and verify the paper's
basket method on arbitrary DAG edge lists.

## Licence

MIT; see [`LICENSE`](LICENSE).
