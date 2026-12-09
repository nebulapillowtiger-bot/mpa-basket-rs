//! Exact-arithmetic verification against the analytic results of Section 3.2.
//!
//! The hypercubic lattice is the one model in the paper with closed-form
//! answers, so it pins the implementation down exactly rather than
//! approximately. Every assertion here is an exact integer comparison — no
//! tolerances, no floating point.

use num_bigint::BigUint;
use num_traits::{One, Zero};

use mpa_basket::basket::{compute_criticality, count_optimal_paths};
use mpa_basket::dag::{build_interval, Dag};
use mpa_basket::weights::{build_weights, path_counts, Scheme, Weighting};

/// Build a directed hypercubic lattice interval with the given side lengths.
/// Node index is the mixed-radix encoding of the coordinates.
fn lattice(sides: &[usize]) -> (usize, Vec<(u32, u32)>, Vec<String>) {
    let dims: Vec<usize> = sides.iter().map(|s| s + 1).collect();
    let n: usize = dims.iter().product();

    let index_of = |coord: &[usize]| -> usize {
        let mut idx = 0usize;
        for (i, &c) in coord.iter().enumerate() {
            idx = idx * dims[i] + c;
        }
        idx
    };

    let mut coord = vec![0usize; sides.len()];
    let mut edges = Vec::new();
    let mut labels = vec![String::new(); n];

    for _ in 0..n {
        let here = index_of(&coord);
        labels[here] = coord
            .iter()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join("_");
        for axis in 0..sides.len() {
            if coord[axis] < sides[axis] {
                let mut next = coord.clone();
                next[axis] += 1;
                edges.push((here as u32, index_of(&next) as u32));
            }
        }
        // odometer increment
        for axis in (0..sides.len()).rev() {
            coord[axis] += 1;
            if coord[axis] < dims[axis] {
                break;
            }
            coord[axis] = 0;
        }
    }

    (n, edges, labels)
}

fn factorial(n: usize) -> BigUint {
    let mut acc = BigUint::one();
    for i in 2..=n {
        acc *= BigUint::from(i);
    }
    acc
}

/// Multinomial coefficient of eq. (3.1): the exact number of lattice paths.
fn multinomial(parts: &[usize]) -> BigUint {
    let total: usize = parts.iter().sum();
    let mut denom = BigUint::one();
    for &p in parts {
        denom *= factorial(p);
    }
    factorial(total) / denom
}

fn prepare(sides: &[usize]) -> (Dag, Vec<u32>, usize, usize) {
    let (n, edges, labels) = lattice(sides);
    let loaded = build_interval(n, edges, labels, false);
    let topo = loaded.dag.topological_sort().expect("lattice is acyclic");
    (loaded.dag, topo, loaded.source, loaded.sink)
}

#[test]
fn total_path_count_matches_multinomial_exactly() {
    // eq. (3.1): Omega_ts = (sum L_i)! / prod (L_i!)
    for sides in [
        vec![5usize, 3],
        vec![7, 4],
        vec![15, 17, 19],
        vec![6, 5, 4, 3],
    ] {
        let (dag, topo, s, t) = prepare(&sides);
        let counts = path_counts(&dag, &topo, s, t, Scheme::Spc);
        let want = multinomial(&sides);
        assert_eq!(
            counts.w[t], want,
            "W[sink] for sides {:?} should be the exact multinomial",
            sides
        );
        assert_eq!(
            counts.x[s], want,
            "X[source] must equal W[sink] for sides {:?}",
            sides
        );
    }
}

#[test]
fn node_path_counts_match_multinomial_at_every_node() {
    // W_u counts paths from the source to u, which for the lattice is the
    // multinomial of u's coordinates; X_v is the multinomial of (t - v).
    let sides = vec![5usize, 4, 3];
    let (dag, topo, s, t) = prepare(&sides);
    let counts = path_counts(&dag, &topo, s, t, Scheme::Spc);

    for v in 0..dag.len() {
        let label = &dag.labels[v];
        if label.is_empty() || label.starts_with("__") {
            continue;
        }
        let coord: Vec<usize> = label.split('_').map(|c| c.parse().unwrap()).collect();
        let to_sink: Vec<usize> = coord
            .iter()
            .zip(sides.iter())
            .map(|(&c, &l)| l - c)
            .collect();

        assert_eq!(counts.w[v], multinomial(&coord), "W at {}", label);
        assert_eq!(counts.x[v], multinomial(&to_sink), "X at {}", label);
    }
    let _ = (s, t);
}

#[test]
fn cut_identity_holds_exactly() {
    // Every anti-diagonal (constant coordinate sum) is a cut of the lattice, so
    // the paths through it must sum to the total path count:
    //     sum_{v : |v| = k} W_v X_v = Omega
    let sides = vec![6usize, 5, 4];
    let (dag, topo, s, t) = prepare(&sides);
    let counts = path_counts(&dag, &topo, s, t, Scheme::Spc);
    let omega = multinomial(&sides);
    let total: usize = sides.iter().sum();

    for k in 0..=total {
        let mut acc = BigUint::zero();
        for v in 0..dag.len() {
            let label = &dag.labels[v];
            if label.is_empty() || label.starts_with("__") {
                continue;
            }
            let coord: Vec<usize> = label.split('_').map(|c| c.parse().unwrap()).collect();
            if coord.iter().sum::<usize>() == k {
                acc += &counts.w[v] * &counts.x[v];
            }
        }
        assert_eq!(acc, omega, "cut identity failed at level {}", k);
    }
    let _ = (s, t);
}

#[test]
fn every_lattice_node_is_unit_critical() {
    // On a hypercubic interval every source-to-sink path has the same unit
    // length (Section 3.1), so no node has any unit-weight slack.
    let sides = vec![7usize, 5, 4];
    let (dag, topo, s, t) = prepare(&sides);
    let w = build_weights(&dag, &topo, s, t, Weighting::UNIT);
    let crit = compute_criticality(&dag, &topo, s, t, &w);

    assert_eq!(
        crit.h_max,
        BigUint::from(sides.iter().sum::<usize>()),
        "longest unit path must be sum of side lengths"
    );
    assert_eq!(
        crit.num_critical,
        dag.len(),
        "every node on the lattice interval should have zero unit criticality"
    );
}

#[test]
fn spc_criticality_is_zero_exactly_on_optimal_paths() {
    let sides = vec![9usize, 8];
    let (dag, topo, s, t) = prepare(&sides);
    let w = build_weights(&dag, &topo, s, t, Weighting::from_str_or_panic("spc"));
    let crit = compute_criticality(&dag, &topo, s, t, &w);

    // H^(G) must equal the weight of the reconstructed main path exactly.
    let path = crit.main_path(s, t);
    let weight = mpa_basket::paths::path_weight(&dag, &path, &w).expect("path is connected");
    assert_eq!(weight, crit.h_max, "main path weight must equal H^(G)");

    // Every node on that path has exactly zero criticality.
    for &v in &path {
        assert!(
            crit.criticality[v].is_zero(),
            "node {} on the main path has non-zero criticality",
            dag.labels[v]
        );
    }
}

#[test]
fn entropy_ordering_agrees_with_exact_product_comparison() {
    // Check a small nondegenerate comparison against exact integer products.
    let sides = vec![6usize, 5, 4];
    let (dag, topo, s, t) = prepare(&sides);

    let spc = build_weights(&dag, &topo, s, t, Weighting::from_str_or_panic("spc"));
    let spe = build_weights(&dag, &topo, s, t, Weighting::from_str_or_panic("spe"));

    let crit_spe = compute_criticality(&dag, &topo, s, t, &spe);
    let spe_path = crit_spe.main_path(s, t);

    // Exact product of SPC weights along the SPE-optimal path.
    let product = |path: &[usize]| -> BigUint {
        let mut acc = BigUint::one();
        for pair in path.windows(2) {
            let (u, v) = (pair[0], pair[1]);
            for (k, &vv) in dag.neighbors(u).iter().enumerate() {
                if vv as usize == v {
                    acc *= spc.get_by_id(dag.out_edge_id(u, k));
                    break;
                }
            }
        }
        acc
    };

    let best = product(&spe_path);

    // No other source-to-sink path reachable by a single detour should beat it.
    // Check against the unit-longest and SPC-optimal paths.
    let crit_spc = compute_criticality(&dag, &topo, s, t, &spc);
    let spc_path = crit_spc.main_path(s, t);
    let alt = product(&spc_path);

    // SPE maximises sum of logs == maximises the product, so the SPE path's
    // product must be >= any other path's product.
    assert!(
        best >= alt,
        "SPE-optimal path product {} is smaller than the SPC path product {}",
        best,
        alt
    );
}

#[test]
fn symmetric_lattice_exposes_fixed_point_tie_splitting() {
    let (dag, topo, s, t) = prepare(&[15usize, 17, 19]);
    let spc = build_weights(&dag, &topo, s, t, Weighting::from_str_or_panic("spc"));

    // Maximising a sum of logarithms is exactly equivalent to maximising the
    // product of the underlying positive SPC edge weights. This product oracle
    // avoids logarithmic rounding and is practical for this finite test model.
    let mut height = vec![BigUint::zero(); dag.len()];
    let mut path_count = vec![BigUint::zero(); dag.len()];
    height[s] = BigUint::one();
    path_count[s] = BigUint::one();
    for &uu in &topo {
        let u = uu as usize;
        for (k, &vv) in dag.neighbors(u).iter().enumerate() {
            let v = vv as usize;
            let eid = dag.out_edge_id(u, k);
            let candidate = &height[u] * spc.get_by_id(eid);
            if candidate > height[v] {
                height[v] = candidate;
                path_count[v] = path_count[u].clone();
            } else if candidate == height[v] {
                let add = path_count[u].clone();
                path_count[v] += add;
            }
        }
    }

    let mut depth = vec![BigUint::zero(); dag.len()];
    depth[t] = BigUint::one();
    for &vv in topo.iter().rev() {
        let v = vv as usize;
        for (u, eid) in dag.predecessors(v) {
            let candidate = spc.get_by_id(eid) * &depth[v];
            if candidate > depth[u] {
                depth[u] = candidate;
            }
        }
    }

    let exact_critical = (0..dag.len())
        .filter(|&v| &height[v] * &depth[v] == height[t])
        .count();
    assert_eq!(exact_critical, 58);
    assert_eq!(path_count[t], BigUint::from(24u32));

    // The released algorithm deliberately uses reproducible 18-place edge
    // weights. It preserves the 58-node critical set here but splits eight of
    // the 24 mathematically exact path ties.
    let spe = build_weights(&dag, &topo, s, t, Weighting::from_str_or_panic("spe"));
    let crit = compute_criticality(&dag, &topo, s, t, &spe);
    assert_eq!(crit.num_critical, 58);
    assert_eq!(
        count_optimal_paths(&dag, &topo, s, t, &spe, &crit),
        BigUint::from(16u32)
    );
}

/// Small helper so tests read cleanly.
trait FromStrOrPanic {
    fn from_str_or_panic(s: &str) -> Weighting;
}
impl FromStrOrPanic for Weighting {
    fn from_str_or_panic(s: &str) -> Weighting {
        s.parse().expect("valid weighting")
    }
}

#[test]
fn tie_rules_diverge_on_the_dna_example() {
    // The 39-node DNA historiograph of Hummon & Doreian (1989) has 16 nodes of
    // zero unit criticality, far more than the f = 1% budget. The two tie rules
    // therefore disagree sharply. The corrected paper follows eq. (2.16) and
    // includes all ties; ExactRank preserves the fixed-size comparison.
    use mpa_basket::basket::{select_basket_with, TieRule};

    // 16 nodes tied at zero, the rest strictly worse.
    let mut criticality: Vec<BigUint> = vec![BigUint::zero(); 16];
    for k in 1..=23u32 {
        criticality.push(BigUint::from(k));
    }
    let population = criticality.len(); // 39

    // Equation (2.16) as written admits every node tied at the threshold.
    let inclusive = select_basket_with(&criticality, 0.01, population, TieRule::IncludeTies);
    assert_eq!(inclusive.nodes.len(), 16);

    // The fixed-size comparison takes exactly round(f |V|) nodes.
    let exact_1pc = select_basket_with(&criticality, 0.01, population, TieRule::ExactRank);
    assert_eq!(exact_1pc.nodes.len(), 0, "round(0.01 * 39) = 0");

    let exact_5pc = select_basket_with(&criticality, 0.05, population, TieRule::ExactRank);
    assert_eq!(exact_5pc.nodes.len(), 2, "round(0.05 * 39) = 2");

    // f = 0 means the critical set under both rules.
    for rule in [TieRule::IncludeTies, TieRule::ExactRank] {
        let b = select_basket_with(&criticality, 0.0, population, rule);
        assert_eq!(b.nodes.len(), 16, "f = 0 selects all critical nodes");
    }
}

#[test]
fn optimal_path_count_matches_multinomial_exactly() {
    // On a hypercubic interval every source-to-sink path has the same unit
    // length, so *every* path is optimal under unit weights and the count of
    // maximal paths must equal the multinomial of eq. (3.1). This makes the
    // paper's degeneracy argument measurable rather than qualitative.
    use mpa_basket::basket::count_optimal_paths;

    for sides in [vec![9usize, 8], vec![5, 3], vec![4, 3, 2]] {
        let (dag, topo, s, t) = prepare(&sides);
        let w = build_weights(&dag, &topo, s, t, Weighting::UNIT);
        let crit = compute_criticality(&dag, &topo, s, t, &w);
        let got = count_optimal_paths(&dag, &topo, s, t, &w, &crit);
        assert_eq!(
            got,
            multinomial(&sides),
            "unit-weight optimal path count for sides {:?}",
            sides
        );
    }
}

#[test]
fn search_strategies_agree_on_a_path_that_exists() {
    // Local, backward-local and key-route searches are greedy, so they need not
    // find the global optimum, but each must return a genuine source-to-sink
    // path when one exists.
    use mpa_basket::paths::{key_route_main_path, local_backward_main_path, local_main_path};

    let sides = vec![9usize, 8];
    let (dag, topo, s, t) = prepare(&sides);
    let w = build_weights(&dag, &topo, s, t, Weighting::from_str_or_panic("spc"));

    for (name, path) in [
        ("local", local_main_path(&dag, &topo, s, t, &w)),
        (
            "local-backward",
            local_backward_main_path(&dag, &topo, s, t, &w),
        ),
        ("key-route", key_route_main_path(&dag, &topo, s, t, &w)),
    ] {
        assert!(!path.is_empty(), "{name} returned no path");
        assert_eq!(path[0], s, "{name} must start at the source");
        assert_eq!(*path.last().unwrap(), t, "{name} must end at the sink");
        assert!(
            mpa_basket::paths::path_weight(&dag, &path, &w).is_some(),
            "{name} returned a disconnected sequence"
        );
        // Greedy searches cannot beat the global optimum.
        let crit = compute_criticality(&dag, &topo, s, t, &w);
        let pw = mpa_basket::paths::path_weight(&dag, &path, &w).unwrap();
        assert!(pw <= crit.h_max, "{name} exceeded H^(G)");
    }
}

#[test]
fn max_traversal_count_is_realised_on_an_edge() {
    // The reported largest traversal count must be a value some edge actually
    // carries, not max(W) * max(X): those two maxima need not sit on the same
    // edge, and using the product overstated SCOTUS as 123 digits against 62.
    let sides = vec![7usize, 5];
    let (dag, topo, s, t) = prepare(&sides);

    for label in ["spc", "spe"] {
        let w = build_weights(&dag, &topo, s, t, Weighting::from_str_or_panic(label));
        let counts = path_counts(&dag, &topo, s, t, Scheme::Spc);

        // The true maximum over realised edges.
        let mut want = BigUint::zero();
        for u in 0..dag.len() {
            for &vv in dag.neighbors(u) {
                let c = &counts.w[u] * &counts.x[vv as usize];
                if c > want {
                    want = c;
                }
            }
        }
        assert_eq!(
            w.max_digits,
            want.to_string().len(),
            "{label}: reported digits must match a realised edge count"
        );
    }
}

#[test]
fn nominal_rank_is_not_lost_to_floating_point() {
    // 0.29 * 100 is 28.999... in f64; the rank of (2.16) is 29.
    let criticality: Vec<BigUint> = (0..100u32).map(BigUint::from).collect();
    let basket = mpa_basket::basket::select_basket(&criticality, 0.29, 100);
    assert_eq!(basket.nodes.len(), 29);
}
