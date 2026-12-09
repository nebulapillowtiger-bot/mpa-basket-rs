#!/usr/bin/env python3
"""Generate a directed hypercubic lattice interval as an edge list.

This is the model of Section 3 of "Understanding Main Path Analysis": nodes sit
at integer coordinates inside the box [0, L_1] x ... x [0, L_D], and there is a
directed edge from u to its nearest neighbour v whenever v differs from u by +1
in exactly one coordinate.

Every source-to-sink path has the same unit length sum(L_i), which makes this a
useful exact test case: the number of paths between two nodes is the multinomial
coefficient of eq. (3.1).

Usage:
    python3 generate_lattice.py 15 17 19 > lattice_15_17_19.edges
"""

import sys
from itertools import product


def generate(sides):
    ranges = [range(s + 1) for s in sides]
    for coord in product(*ranges):
        for axis, side in enumerate(sides):
            if coord[axis] < side:
                nxt = list(coord)
                nxt[axis] += 1
                yield coord, tuple(nxt)


def label(coord):
    return "_".join(str(c) for c in coord)


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 1
    sides = [int(a) for a in argv[1:]]
    if any(s < 1 for s in sides):
        print("each side length must be >= 1", file=sys.stderr)
        return 1

    out = sys.stdout
    out.write("# hypercubic lattice interval, sides = %s\n" % (sides,))
    out.write("# source = %s, sink = %s\n" % (label([0] * len(sides)), label(sides)))
    for u, v in generate(sides):
        out.write("%s %s\n" % (label(u), label(v)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
