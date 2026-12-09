//! SPC, SPLC and SPNP against their definitions, by enumerating paths.
//!
//! Each traversal count of an edge is a number of paths through it:
//!
//! * SPC:  paths from a source to a sink (Batagelj 2003);
//! * SPLC: paths from any node to a sink (Hummon & Doreian 1989);
//! * SPNP: paths from any node to any node.
//!
//! The networks here are small enough to list every path. Most have several
//! sources or sinks, so the library works on an induced interval, and the
//! check is that the synthetic source and sink do not enter the counts of the
//! original edges.

use num_bigint::BigUint;

use mpa_basket::dag::build_interval;
use mpa_basket::weights::{path_counts, Scheme};

/// Every path starting at `x`, including the trivial one.
fn paths_from(adj: &[Vec<usize>], x: usize) -> Vec<Vec<usize>> {
    let mut out = vec![vec![x]];
    let mut stack = vec![vec![x]];
    while let Some(p) = stack.pop() {
        for &v in &adj[*p.last().unwrap()] {
            let mut q = p.clone();
            q.push(v);
            out.push(q.clone());
            stack.push(q);
        }
    }
    out
}

/// A small deterministic DAG on `n` nodes: edge i -> j (i < j) is kept when a
/// linear congruential sequence says so.
fn pseudo_random_dag(n: usize, seed: u64) -> Vec<(u32, u32)> {
    let mut state = seed;
    let mut edges = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if (state >> 33) % 100 < 35 {
                edges.push((i as u32, j as u32));
            }
        }
    }
    edges
}

fn check(n: usize, edges: &[(u32, u32)]) -> bool {
    let mut adj = vec![Vec::new(); n];
    let mut has_in = vec![false; n];
    let mut has_out = vec![false; n];
    for &(u, v) in edges {
        adj[u as usize].push(v as usize);
        has_out[u as usize] = true;
        has_in[v as usize] = true;
    }
    // Every node must appear in an edge, as it would in an edge list.
    if (0..n).any(|v| !has_in[v] && !has_out[v]) {
        return false;
    }

    let labels: Vec<String> = (0..n).map(|i| format!("n{i}")).collect();
    let loaded = build_interval(n, edges.to_vec(), labels, false);
    let topo = loaded.dag.topological_sort().unwrap();

    for scheme in [Scheme::Spc, Scheme::Splc, Scheme::Spnp] {
        let counts = path_counts(&loaded.dag, &topo, loaded.source, loaded.sink, scheme);
        for &(u, v) in edges {
            let (u, v) = (u as usize, v as usize);
            let mut expected = 0u32;
            for x in 0..n {
                for p in paths_from(&adj, x) {
                    let through = p.windows(2).any(|e| e[0] == u && e[1] == v);
                    let from_source = !has_in[p[0]];
                    let to_sink = !has_out[*p.last().unwrap()];
                    let counted = match scheme {
                        Scheme::Spc => from_source && to_sink,
                        Scheme::Splc => to_sink,
                        _ => true,
                    };
                    if through && counted {
                        expected += 1;
                    }
                }
            }
            assert_eq!(
                &counts.w[u] * &counts.x[v],
                BigUint::from(expected),
                "{scheme:?} count of edge {u}->{v} in {edges:?} (induced: {})",
                loaded.induced
            );
        }
    }
    loaded.induced
}

#[test]
fn counts_match_enumeration_on_a_true_interval() {
    // A diamond with a tail: one source, one sink, no synthetic nodes.
    let induced = check(5, &[(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]);
    assert!(!induced);
}

#[test]
fn counts_match_enumeration_with_several_sources_and_sinks() {
    // Three sources (0, 1, 2) and two sinks (4, 5).
    let induced = check(6, &[(0, 3), (0, 5), (1, 4), (1, 5), (2, 4), (3, 4)]);
    assert!(induced);
}

#[test]
fn counts_match_enumeration_on_many_small_dags() {
    let mut checked = 0;
    let mut induced = 0;
    for seed in 0..400u64 {
        let n = 4 + (seed % 6) as usize;
        let edges = pseudo_random_dag(n, seed);
        if edges.len() < 3 {
            continue;
        }
        let mut touched = vec![false; n];
        for &(u, v) in &edges {
            touched[u as usize] = true;
            touched[v as usize] = true;
        }
        if touched.iter().any(|&t| !t) {
            continue;
        }
        if check(n, &edges) {
            induced += 1;
        }
        checked += 1;
    }
    assert!(checked > 100, "only {checked} networks were checked");
    assert!(
        induced > 50,
        "only {induced} induced intervals were checked"
    );
}
