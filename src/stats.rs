//! Network statistics and numerical diagnostics.
//!
//! These back Table E.1 of "Understanding Main Path Analysis" — node and edge
//! counts, sources, sinks, weakly connected components and the size of the
//! largest — plus a diagnostic for the numerical hazard the paper describes in
//! Section 2.6.

use num_bigint::BigUint;

use crate::dag::Dag;

/// Structural summary of a DAG, matching the columns of Table E.1.
pub struct NetworkStats {
    pub nodes: usize,
    pub edges: usize,
    pub mean_degree: f64,
    pub sources: usize,
    pub sinks: usize,
    pub weak_components: usize,
    /// Size of the largest weakly connected component.
    pub lwcc: usize,
    /// Fraction of nodes in the largest weakly connected component.
    pub lwcc_fraction: f64,
}

/// Weakly connected components, via union-find over the undirected skeleton.
///
/// Returns `(component_count, largest_size)`. Iterative and allocation-light,
/// so it handles the 3.8M-node US Patent network without trouble.
pub fn weak_components(dag: &Dag) -> (usize, usize) {
    let n = dag.len();
    if n == 0 {
        return (0, 0);
    }

    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut rank: Vec<u8> = vec![0; n];

    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        // Path halving: no recursion, no second pass.
        while parent[x as usize] != x {
            let grand = parent[parent[x as usize] as usize];
            parent[x as usize] = grand;
            x = grand;
        }
        x
    }

    for u in 0..n {
        for &vv in dag.neighbors(u) {
            let (mut a, mut b) = (find(&mut parent, u as u32), find(&mut parent, vv));
            if a == b {
                continue;
            }
            if rank[a as usize] < rank[b as usize] {
                std::mem::swap(&mut a, &mut b);
            }
            parent[b as usize] = a;
            if rank[a as usize] == rank[b as usize] {
                rank[a as usize] += 1;
            }
        }
    }

    let mut size = vec![0u32; n];
    for v in 0..n {
        let root = find(&mut parent, v as u32) as usize;
        size[root] += 1;
    }

    let count = size.iter().filter(|&&s| s > 0).count();
    let largest = size.iter().copied().max().unwrap_or(0) as usize;
    (count, largest)
}

/// Compute the Table E.1 row for a DAG.
///
/// `population` is the node count to report; pass the original count so that
/// synthetic interval endpoints are excluded.
pub fn network_stats(dag: &Dag, population: usize, original_edges: usize) -> NetworkStats {
    let sources = dag.sources().len();
    let sinks = dag.sinks().len();
    let (weak_components, lwcc) = weak_components(dag);

    NetworkStats {
        nodes: population,
        edges: original_edges,
        mean_degree: 2.0 * original_edges as f64 / population.max(1) as f64,
        sources,
        sinks,
        weak_components,
        lwcc,
        lwcc_fraction: lwcc as f64 / population.max(1) as f64,
    }
}

/// Degree distribution summary.
pub struct DegreeStats {
    pub mean: f64,
    pub median: f64,
    pub max: usize,
    pub std_dev: f64,
}

/// In-, out- and total-degree summaries over every node.
pub fn degree_distribution(dag: &Dag) -> (DegreeStats, DegreeStats, DegreeStats) {
    let n = dag.len();
    let mut out: Vec<usize> = Vec::with_capacity(n);
    let mut inn: Vec<usize> = Vec::with_capacity(n);
    let mut tot: Vec<usize> = Vec::with_capacity(n);
    for v in 0..n {
        let o = dag.out_degree_of(v);
        let i = dag.in_degree_of(v);
        out.push(o);
        inn.push(i);
        tot.push(o + i);
    }
    (
        summarise(&mut out),
        summarise(&mut inn),
        summarise(&mut tot),
    )
}

fn summarise(v: &mut [usize]) -> DegreeStats {
    if v.is_empty() {
        return DegreeStats {
            mean: f64::NAN,
            median: f64::NAN,
            max: 0,
            std_dev: f64::NAN,
        };
    }
    let n = v.len() as f64;
    let mean = v.iter().sum::<usize>() as f64 / n;
    let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
    let max = v.iter().copied().max().unwrap_or(0);
    v.sort_unstable();
    let median = if v.len() % 2 == 1 {
        v[v.len() / 2] as f64
    } else {
        0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2]) as f64
    };
    DegreeStats {
        mean,
        median,
        max,
        std_dev: var.sqrt(),
    }
}

/// How close the traversal counts come to overflowing an `f64`.
pub struct OverflowRisk {
    /// Decimal digits of the largest traversal count.
    pub max_digits: usize,
    /// Digits at which `f64` stops representing integers exactly (2^53).
    pub f64_exact_digits: usize,
    /// Digits at which `f64` overflows to infinity.
    pub f64_max_digits: usize,
    /// The counts exceed exact `f64` integer representation.
    pub exceeds_exact: bool,
    /// The counts exceed the `f64` range entirely.
    pub exceeds_range: bool,
}

impl OverflowRisk {
    pub fn describe(&self) -> String {
        if self.exceeds_range {
            format!(
                "SEVERE: traversal counts reach {} digits, past the ~{} where f64 \
                 overflows to infinity. Any f64 implementation is not merely \
                 imprecise here but wrong. This crate uses exact integers.",
                self.max_digits, self.f64_max_digits
            )
        } else if self.exceeds_exact {
            format!(
                "ELEVATED: traversal counts reach {} digits, past the {} where f64 \
                 stops representing integers exactly. An f64 implementation would \
                 silently lose low-order digits and could reorder paths.",
                self.max_digits, self.f64_exact_digits
            )
        } else {
            format!(
                "LOW: traversal counts reach {} digits, within the {} that f64 \
                 represents exactly.",
                self.max_digits, self.f64_exact_digits
            )
        }
    }
}

/// Assess the numerical hazard of Section 2.6 for a given largest count.
///
/// The paper notes that "IEEE 754 double precision represents integers exactly
/// only up to 2^53 ~ 9 x 10^15", and that its own networks reach hundreds of
/// digits. This reports where a given network sits relative to both limits.
pub fn overflow_risk(max_count: &BigUint) -> OverflowRisk {
    let digits = max_count.to_string().len();
    // 2^53 ~ 9.007e15, so 16 digits; f64 overflows just past 1.8e308.
    const EXACT: usize = 16;
    const RANGE: usize = 309;
    OverflowRisk {
        max_digits: digits,
        f64_exact_digits: EXACT,
        f64_max_digits: RANGE,
        exceeds_exact: digits > EXACT,
        exceeds_range: digits > RANGE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dag::Dag;

    #[test]
    fn weak_components_counts_disconnected_pieces() {
        // Two separate chains plus an isolated node.
        let edges = vec![(0u32, 1u32), (1, 2), (3, 4)];
        let labels: Vec<String> = (0..6).map(|i| i.to_string()).collect();
        let dag = Dag::from_edges(6, &edges, labels);
        let (count, largest) = weak_components(&dag);
        assert_eq!(count, 3, "two chains and one isolated node");
        assert_eq!(largest, 3, "the 0-1-2 chain");
    }

    #[test]
    fn weak_components_ignores_edge_direction() {
        // A converging fork is one weak component even though nothing is
        // reachable from node 0 to node 1.
        let edges = vec![(0u32, 2u32), (1, 2)];
        let labels: Vec<String> = (0..3).map(|i| i.to_string()).collect();
        let dag = Dag::from_edges(3, &edges, labels);
        assert_eq!(weak_components(&dag), (1, 3));
    }

    #[test]
    fn overflow_risk_thresholds() {
        let small = BigUint::from(12345u32);
        assert!(!overflow_risk(&small).exceeds_exact);

        let medium = BigUint::from(10u32).pow(40);
        let r = overflow_risk(&medium);
        assert!(r.exceeds_exact && !r.exceeds_range);

        // The paper's Fig. D.1 quantity has 422 digits.
        let huge = BigUint::from(10u32).pow(421);
        assert!(overflow_risk(&huge).exceeds_range);
    }
}
