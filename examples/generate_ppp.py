#!/usr/bin/env python3
"""Generate a random geometric DAG (a Poisson-point-process DAG) as an edge list.

This is the model of Section 4 of "Understanding Main Path Analysis": N points
in the unit D-cube, a source at the origin and a sink at the opposite corner,
with a directed edge from u to v when every coordinate increases *and* the
Euclidean separation is below R -- eq. (4.1).

R is set from a target out-degree by eq. (4.2):

    R = a (k_target 2^D / V_D)^(1/D),   a = (N-2)^(-1/D),   V_D = pi^(D/2)/Gamma(1+D/2)

These graphs are a better benchmark than lattices. A lattice is maximally
symmetric, so its path counts hit the multinomial bound and every path ties on
unit length -- the worst case for integer growth and for degeneracy, but not
representative. A PPP DAG is sparse and irregular, much closer to a real
citation network.

Usage:
    python3 generate_ppp.py --nodes 20000 --degree 22 --dim 2 > ppp20k.edges
    python3 generate_ppp.py --nodes 1000 --degree 22 --seed 7 > ppp1k.edges

Edges are emitted in sorted order, and the generator is seeded, so the same
arguments always give the same graph.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections import defaultdict


def unit_ball_volume(d: int) -> float:
    """V_D = pi^(D/2) / Gamma(1 + D/2)."""
    return math.pi ** (d / 2.0) / math.gamma(1.0 + d / 2.0)


def connection_radius(k_target: float, n: int, d: int) -> float:
    """Eq. (4.2)."""
    a = (n - 2) ** (-1.0 / d)
    return a * (k_target * (2 ** d) / unit_ball_volume(d)) ** (1.0 / d)


def generate(n: int, k_target: float, d: int, seed: int):
    rng = random.Random(seed)
    coords = [tuple([0.0] * d), tuple([1.0] * d)]
    coords += [tuple(rng.random() for _ in range(d)) for _ in range(n - 2)]

    r = connection_radius(k_target, n, d)
    r2 = r * r

    # Uniform grid of cell size R. An edge needs every coordinate to increase
    # and separation below R, so candidate targets lie in the 2^D cells offset
    # by 0 or +1 along each axis. That makes construction O(N k) rather than
    # the O(N^2) of an all-pairs scan.
    cells = max(int(1.0 / r), 1)

    def cell_of(c):
        return tuple(min(int(x * cells), cells - 1) for x in c)

    buckets = defaultdict(list)
    for i, c in enumerate(coords):
        buckets[cell_of(c)].append(i)

    offsets = []
    for mask in range(1 << d):
        offsets.append(tuple((mask >> k) & 1 for k in range(d)))

    edges = []
    for u, cu in enumerate(coords):
        base = cell_of(cu)
        for off in offsets:
            cell = tuple(base[k] + off[k] for k in range(d))
            if any(c >= cells for c in cell):
                continue
            for v in buckets.get(cell, ()):
                if v == u:
                    continue
                cv = coords[v]
                dist2 = 0.0
                ok = True
                for k in range(d):
                    delta = cv[k] - cu[k]
                    if delta <= 0.0:
                        ok = False
                        break
                    dist2 += delta * delta
                    if dist2 >= r2:
                        ok = False
                        break
                if ok:
                    edges.append((u, v))

    edges.sort()
    return coords, edges, r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--nodes", type=int, default=1002,
                    help="total nodes N, including the source and sink")
    ap.add_argument("--degree", type=float, default=22.0,
                    help="target out-degree k_target of eq. (4.2)")
    ap.add_argument("--dim", type=int, default=2, help="embedding dimension D")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--coords", help="also write node coordinates to this CSV")
    args = ap.parse_args(argv)

    if args.nodes < 3:
        print("need at least three nodes", file=sys.stderr)
        return 1

    coords, edges, r = generate(args.nodes, args.degree, args.dim, args.seed)

    out = sys.stdout
    out.write(f"# random geometric (PPP) DAG, N={args.nodes}, "
              f"k_target={args.degree}, D={args.dim}, seed={args.seed}\n")
    out.write(f"# connection radius R={r:.8f}; node 0 is the source, node 1 the sink\n")
    for u, v in edges:
        out.write(f"{u} {v}\n")

    if args.coords:
        with open(args.coords, "w", encoding="utf-8") as fh:
            fh.write("node," + ",".join(f"x{i}" for i in range(args.dim)) + "\n")
            for i, c in enumerate(coords):
                fh.write(str(i) + "," + ",".join(f"{x:.8f}" for x in c) + "\n")

    print(f"generated {len(coords)} nodes, {len(edges)} edges, R={r:.6f}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
