//! Generalised height, depth, criticality, baskets and basket coverage.
//!
//! Direct implementation of Section 2.5 of "Understanding Main Path Analysis":
//!
//! * generalised height  `h^(G)(v) = max_{P in P(s,v)} L^(G)(P)`        (2.12)
//! * generalised depth   `d^(G)(v) = max_{P in P(v,t)} L^(G)(P)`        (2.13)
//! * generalised height of the DAG `H^(G) = max_{P in P(s,t)} L^(G)(P)` (2.14)
//! * generalised criticality `c^(G)(v) = H^(G) - h^(G)(v) - d^(G)(v)`   (2.15)
//! * basket `B^(G)(f) = { v : c^(G)_v <= c^(G)_r }, r = floor(f |V|)`   (2.16)
//! * basket coverage `phi(P,B) = |P ∩ B| / |P|`                         (2.17)
//!
//! All sweeps are O(N + E) over the topological order, with exact `BigUint`
//! arithmetic and no hashing in the inner loops.

use std::cmp::Ordering;

use num_bigint::BigUint;
use num_traits::{ToPrimitive, Zero};

use crate::dag::Dag;
use crate::weights::EdgeWeights;

/// Height, depth and criticality for every node under one weighting.
pub struct Criticality {
    /// `h^(G)(v)`, generalised height (2.12).
    pub height: Vec<BigUint>,
    /// `d^(G)(v)`, generalised depth (2.13).
    pub depth: Vec<BigUint>,
    /// `c^(G)(v)`, generalised criticality (2.15).
    pub criticality: Vec<BigUint>,
    /// `H^(G)`, generalised height of the DAG (2.14).
    pub h_max: BigUint,
    /// Nodes lying on at least one source-to-sink path.
    pub on_path: Vec<bool>,
    /// Predecessor on a maximal-weight path, for path reconstruction.
    parent: Vec<u32>,
    /// Count of nodes with `c = 0` in the DAG as given. On an induced
    /// interval this includes the synthetic source and sink.
    pub num_critical: usize,
}

const NO_PARENT: u32 = u32::MAX;

/// Compute (2.12)–(2.15) for the given weighting.
pub fn compute_criticality(
    dag: &Dag,
    topo: &[u32],
    source: usize,
    sink: usize,
    weights: &EdgeWeights,
) -> Criticality {
    let n = dag.len();

    // ---- forward sweep: generalised height h(v) (2.12) ----
    let mut height = vec![BigUint::zero(); n];
    let mut reach_fwd = vec![false; n];
    let mut parent = vec![NO_PARENT; n];
    reach_fwd[source] = true;

    for &uu in topo {
        let u = uu as usize;
        if !reach_fwd[u] {
            continue;
        }
        // Clone once per node rather than once per edge.
        let hu = height[u].clone();
        for (k, &vv) in dag.neighbors(u).iter().enumerate() {
            let v = vv as usize;
            let eid = dag.out_edge_id(u, k);
            if weights.is_off_path_edge(eid) {
                continue;
            }
            let cand = &hu + weights.get_by_id(eid);
            // On a tie keep the smaller-indexed immediate predecessor
            // (Appendix B.2.4). The rule is local: it does not make the whole
            // path lexicographically smallest.
            let better = !reach_fwd[v]
                || match cand.cmp(&height[v]) {
                    Ordering::Greater => true,
                    Ordering::Equal => (u as u32) < parent[v],
                    Ordering::Less => false,
                };
            if better {
                height[v] = cand;
                parent[v] = u as u32;
                reach_fwd[v] = true;
            }
        }
    }

    // ---- backward sweep: generalised depth d(v) (2.13) ----
    let mut depth = vec![BigUint::zero(); n];
    let mut reach_bwd = vec![false; n];
    reach_bwd[sink] = true;

    for &vv in topo.iter().rev() {
        let v = vv as usize;
        if !reach_bwd[v] {
            continue;
        }
        let dv = depth[v].clone();
        for (u, eid) in dag.predecessors(v) {
            if weights.is_off_path_edge(eid) {
                continue;
            }
            let cand = &dv + weights.get_by_id(eid);
            if !reach_bwd[u] || cand > depth[u] {
                depth[u] = cand;
                reach_bwd[u] = true;
            }
        }
    }

    // ---- H^(G) and criticality (2.14)–(2.15) ----
    let h_max = if reach_fwd[sink] {
        height[sink].clone()
    } else {
        BigUint::zero()
    };

    let mut criticality = Vec::with_capacity(n);
    let mut on_path = Vec::with_capacity(n);
    let mut num_critical = 0usize;

    for v in 0..n {
        let ok = reach_fwd[v] && reach_bwd[v];
        on_path.push(ok);
        if ok {
            let through = &height[v] + &depth[v];
            // `through <= h_max` always holds mathematically; clamp defensively.
            let c = if through <= h_max {
                &h_max - through
            } else {
                BigUint::zero()
            };
            if c.is_zero() {
                num_critical += 1;
            }
            criticality.push(c);
        } else {
            // Off any source-to-sink path: worst possible criticality.
            criticality.push(h_max.clone());
        }
    }

    Criticality {
        height,
        depth,
        criticality,
        h_max,
        on_path,
        parent,
        num_critical,
    }
}

impl Criticality {
    /// Tie-broken predecessor of each node on a maximal-weight path, or -1.
    ///
    /// Exposed so bindings can return it directly. Recovering it from the
    /// heights costs an O(E) pass with big-integer comparisons, which is more
    /// than the dynamic programme itself.
    pub fn parents(&self) -> Vec<i64> {
        self.parent
            .iter()
            .map(|&p| if p == NO_PARENT { -1 } else { p as i64 })
            .collect()
    }

    /// Reconstruct one maximal-weight source-to-sink path: the longest path
    /// under unit weights, or the SPC/SPE main path (2.7, 2.10).
    ///
    /// Deterministic: on a tie the forward sweep kept the smaller-indexed
    /// immediate predecessor (Appendix B.2.4). Node indices follow first
    /// appearance in the edge list, so reordering the input can change which
    /// of several tied paths is returned.
    pub fn main_path(&self, source: usize, sink: usize) -> Vec<usize> {
        if !self.on_path.get(sink).copied().unwrap_or(false) {
            return Vec::new();
        }
        let mut path = vec![sink];
        let mut cur = sink;
        while cur != source {
            let p = self.parent[cur];
            if p == NO_PARENT {
                return Vec::new();
            }
            cur = p as usize;
            path.push(cur);
        }
        path.reverse();
        path
    }
}

/// A basket of nodes together with the threshold that defined it.
pub struct Basket {
    /// Nodes in the basket, ascending by index.
    pub nodes: Vec<u32>,
    /// The criticality threshold `c_r` actually applied.
    pub threshold: BigUint,
    /// Requested budget `f`.
    pub budget: f64,
    /// `r = floor(f |V|)`.
    pub rank: usize,
}

/// Select the basket `B^(G)(f)` of (2.16).
///
/// `f = 0` selects exactly the critical nodes (`c = 0`), matching the `f = 0`
/// rows of Tables 9, 10 and D.6. For `f > 0` the threshold is the `r`-th
/// smallest criticality with `r = floor(f |V|)`; because the test is
/// `c_v <= c_r`, ties at the threshold are all included, so the basket can be
/// slightly larger than `f |V|`.
///
/// `population` is the node count used for `|V|`. Pass the original node count
/// so that synthetic interval endpoints do not inflate the budget.
pub fn select_basket(criticality: &[BigUint], budget: f64, population: usize) -> Basket {
    select_basket_with(criticality, budget, population, TieRule::IncludeTies)
}

/// How to treat nodes tied at the basket threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieRule {
    /// Equation (2.16) as written: `B = { v : c_v <= c_r }`, so every node tied
    /// at the threshold is included and the basket may exceed `f |V|`.
    IncludeTies,
    /// Take exactly `r = round(f |V|)` nodes, breaking ties by node index.
    ///
    /// This fixed-size comparison preserves the convention used by earlier
    /// draft tables. It differs from eq. (2.16) whenever many nodes share the
    /// threshold criticality, which is common on small networks: for the
    /// 39-node DNA graph 14 nodes are critical, far more than the `f = 1%`
    /// budget of zero nodes, and the two rules then give 0% and 100% coverage
    /// respectively.
    ExactRank,
}

/// `floor(f |V|)`, the nominal rank of (2.16), without the floating-point
/// shortfall: `0.29 * 100` is `28.999...` in `f64`, but the rank it stands for
/// is 29. Interpret the shortest decimal spelling of the budget exactly;
/// a tolerance around integers would also round genuinely smaller ranks up.
fn nominal_rank(budget: f64, population: usize) -> usize {
    if !budget.is_finite() || budget <= 0.0 {
        return (budget * population as f64) as usize;
    }
    let decimal = budget.to_string();
    let (whole, fraction) = decimal.split_once('.').unwrap_or((&decimal, ""));
    let numerator = BigUint::parse_bytes(format!("{whole}{fraction}").as_bytes(), 10)
        .expect("a positive finite float has a decimal spelling");
    let denominator = BigUint::from(10u8).pow(fraction.len() as u32);
    (numerator * population / denominator)
        .to_usize()
        .unwrap_or(usize::MAX)
}

/// Select the basket under an explicit tie rule.
pub fn select_basket_with(
    criticality: &[BigUint],
    budget: f64,
    population: usize,
    rule: TieRule,
) -> Basket {
    let n = criticality.len();
    if n == 0 {
        return Basket {
            nodes: Vec::new(),
            threshold: BigUint::zero(),
            budget,
            rank: 0,
        };
    }

    if rule == TieRule::ExactRank && budget > 0.0 {
        // Exactly r nodes, smallest criticality first, ties broken by index.
        let r = (budget * population as f64).round() as usize;
        let r = r.min(n);
        let mut idx: Vec<u32> = (0..n as u32).collect();
        idx.sort_by(|&a, &b| {
            criticality[a as usize]
                .cmp(&criticality[b as usize])
                .then(a.cmp(&b))
        });
        let mut nodes: Vec<u32> = idx.into_iter().take(r).collect();
        nodes.sort_unstable();
        let threshold = nodes
            .iter()
            .map(|&v| criticality[v as usize].clone())
            .max()
            .unwrap_or_else(BigUint::zero);
        return Basket {
            nodes,
            threshold,
            budget,
            rank: r,
        };
    }

    let threshold = if budget <= 0.0 {
        BigUint::zero()
    } else {
        let r = nominal_rank(budget, population).clamp(1, n);
        // Partial selection: only the r-th order statistic is needed.
        let mut idx: Vec<u32> = (0..n as u32).collect();
        let k = r - 1;
        idx.select_nth_unstable_by(k, |&a, &b| {
            criticality[a as usize].cmp(&criticality[b as usize])
        });
        criticality[idx[k] as usize].clone()
    };

    let rank = if budget <= 0.0 {
        0
    } else {
        nominal_rank(budget, population).clamp(1, n)
    };

    let nodes: Vec<u32> = (0..n as u32)
        .filter(|&v| criticality[v as usize] <= threshold)
        .collect();

    Basket {
        nodes,
        threshold,
        budget,
        rank,
    }
}

/// Fraction of nodes whose relative criticality `c / c_max` is at or below each
/// of the given thresholds — the statistic tabulated in Table 3.
///
/// Comparisons are done in exact integer arithmetic (`c * d <= num * c_max`)
/// so no floating-point rounding enters the counts.
pub fn relative_criticality_fractions(
    criticality: &[BigUint],
    thresholds: &[f64],
    population: usize,
) -> Vec<(f64, usize, f64)> {
    let c_max = criticality
        .iter()
        .max()
        .cloned()
        .unwrap_or_else(BigUint::zero);
    let denom = 1_000_000u64;

    thresholds
        .iter()
        .map(|&t| {
            let count = if c_max.is_zero() {
                criticality.len()
            } else {
                let num = BigUint::from((t * denom as f64).round() as u64);
                let rhs = &num * &c_max;
                let d = BigUint::from(denom);
                criticality.iter().filter(|c| *c * &d <= rhs).count()
            };
            let frac = count as f64 / population.max(1) as f64;
            (t, count, frac)
        })
        .collect()
}

/// Basket coverage `phi(P, B) = |P ∩ B| / |P|` of (2.17).
pub fn coverage(path: &[usize], basket: &Basket) -> f64 {
    if path.is_empty() {
        return f64::NAN;
    }
    let n = basket
        .nodes
        .last()
        .map(|&m| m as usize + 1)
        .unwrap_or(0)
        .max(path.iter().copied().max().unwrap_or(0) + 1);
    let mut in_basket = vec![false; n];
    for &v in &basket.nodes {
        in_basket[v as usize] = true;
    }
    let hits = path.iter().filter(|&&v| in_basket[v]).count();
    hits as f64 / path.len() as f64
}

/// Count the distinct maximal-weight source-to-sink paths, exactly.
///
/// The paper's central practical claim is that optimal paths are frequently
/// degenerate — "when the weights are small integers (unit paths) multiple
/// optima occur exactly" (Section 6.1) — and that reporting one of them
/// overstates precision. This makes that concrete: it returns how many distinct
/// paths achieve `H^(G)`, so a reader can see whether the single path an
/// implementation happened to return was one of many.
///
/// One forward sweep over the topological order, counting only edges that lie
/// on some maximal path. Counts can be astronomically large on unit weights, so
/// the accumulator is a `BigUint`.
pub fn count_optimal_paths(
    dag: &Dag,
    topo: &[u32],
    source: usize,
    sink: usize,
    weights: &EdgeWeights,
    crit: &Criticality,
) -> BigUint {
    use num_traits::One;
    let n = dag.len();
    let mut count = vec![BigUint::zero(); n];
    count[source] = BigUint::one();

    for &uu in topo {
        let u = uu as usize;
        if count[u].is_zero() {
            continue;
        }
        let cu = count[u].clone();
        let hu = &crit.height[u];
        for (k, &vv) in dag.neighbors(u).iter().enumerate() {
            let v = vv as usize;
            let eid = dag.out_edge_id(u, k);
            if weights.is_off_path_edge(eid) {
                continue;
            }
            // The edge extends a maximal path to v only when it is tight.
            if hu + weights.get_by_id(eid) == crit.height[v] {
                count[v] += &cu;
            }
        }
    }
    count[sink].clone()
}

#[cfg(test)]
mod rank_tests {
    use super::nominal_rank;

    #[test]
    fn decimal_rank_keeps_values_below_the_boundary() {
        for (budget, population, expected) in [
            (0.29, 100, 29),
            (0.2899999999, 100, 28),
            (0.49999999999, 1000, 499),
            (0.5000000001, 1_000_000_001, 500_000_000),
            (1e-7, 30_000_000, 3),
            (1e-30, 100, 0),
        ] {
            assert_eq!(nominal_rank(budget, population), expected);
        }
    }
}
