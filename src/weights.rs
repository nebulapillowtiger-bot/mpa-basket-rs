//! Edge weights: unit, and the traversal-count families SPC, SPLC and SPNP,
//! each optionally converted to its entropy (log) form.
//!
//! Traversal counts (Section 2.2) all have the product form
//!
//! ```text
//!     G_vu = X_v * A_vu * W_u                                    (2.5a)
//! ```
//!
//! and differ only in the boundary conditions of the two O(N + E) sweeps that
//! produce `W` and `X`:
//!
//! | scheme | `W_u` counts paths reaching `u` from | `X_v` counts paths from `v` to |
//! |--------|--------------------------------------|--------------------------------|
//! | SPC    | the source only                      | the sink only                  |
//! | SPLC   | any node                             | the sink only                  |
//! | SPNP   | any node                             | any node                       |
//!
//! SPC is the variant used throughout the paper (Section 2.2.2); SPLC and SPNP
//! are the other two traversal weights offered by pajek and discussed in
//! Appendix A.3, included here for comparison.
//!
//! "Any node" means any node of the network. The synthetic source and sink of
//! an induced interval ([`Dag::synthetic_ends`]) are not counted as an origin
//! or a destination, so on every original edge the three counts equal the
//! number of paths through it between the stated end points, as enumeration
//! confirms (`tests/traversal_counts.rs`).
//!
//! The entropy form takes `ln` of the traversal count (2.8a). Rather than
//! evaluate that in `f64` — where the original research code lost precision
//! above the `f64` range — `ln` is computed in fixed-point `BigUint` arithmetic
//! by an `atanh` series, so results are deterministic and correct to
//! `SPE_DECIMALS` places on any platform, with no MPFR/GMP dependency.

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};

use crate::dag::Dag;

/// Decimal places retained in scaled entropy (SPE) weights.
pub const SPE_DECIMALS: u32 = 18;
/// Internal working precision (decimal places) for the `ln` series.
const WORK_DECIMALS: u32 = 36;

fn pow10(k: u32) -> BigUint {
    BigUint::from(10u32).pow(k)
}

/// `2 * atanh(z)` for fixed-point `z` in `[0, 1/3]`, at the given scale.
///
/// `atanh(z) = z + z^3/3 + z^5/5 + ...`; for `z <= 1/3` successive terms fall
/// by about a factor of nine, so the loop ends once a term underflows the
/// working scale.
fn atanh_series_times_two(z: &BigUint, scale: &BigUint) -> BigUint {
    if z.is_zero() {
        return BigUint::zero();
    }
    let z2 = (z * z) / scale;
    let mut term = z.clone();
    let mut sum = z.clone();
    let mut k: u32 = 3;
    loop {
        term = (&term * &z2) / scale;
        if term.is_zero() {
            break;
        }
        sum += &term / BigUint::from(k);
        k += 2;
    }
    sum << 1
}

/// Fixed-point `ln 2` at the given scale, via `ln 2 = 2 atanh(1/3)`.
///
/// Computed rather than transcribed so there is no risk of a mistyped constant.
fn ln2_fixed(scale: &BigUint) -> BigUint {
    let z = scale / BigUint::from(3u32);
    atanh_series_times_two(&z, scale)
}

/// Reusable fixed-point logarithm context.
///
/// The scale constants and `ln 2` are derived once and then shared across every
/// call. Recomputing `ln 2` per logarithm — as a naive implementation does —
/// dominates the cost of building SPE weights, since the `atanh` series runs
/// tens of big-integer multiply/divide steps each time.
pub struct LnContext {
    work: BigUint,
    ln2: BigUint,
    factor: BigUint,
    half_factor: BigUint,
    decimals: u32,
}

impl LnContext {
    pub fn new(decimals: u32) -> Self {
        let work_dp = WORK_DECIMALS.max(decimals + 6);
        let work = pow10(work_dp);
        let ln2 = ln2_fixed(&work);
        let factor = &work / pow10(decimals);
        let half_factor = &factor >> 1;
        LnContext {
            work,
            ln2,
            factor,
            half_factor,
            decimals,
        }
    }

    pub fn decimals(&self) -> u32 {
        self.decimals
    }

    /// `round(ln(x) * 10^decimals)`.
    ///
    /// Uses `ln(x) = e ln 2 + ln(m)` with `m = x / 2^e` in `[1,2)`, evaluating
    /// `ln(m) = 2 atanh((m-1)/(m+1))` in fixed point. Unlike an `f64`
    /// implementation this stays correct for the several-hundred-digit counts
    /// of Section 2.6.
    pub fn ln(&self, x: &BigUint) -> BigUint {
        if x.is_zero() || x.is_one() {
            return BigUint::zero();
        }
        let e = x.bits() - 1; // 2^e <= x < 2^(e+1)

        // m_fp = x * work / 2^e, so m_fp lies in [work, 2*work)
        let m_fp = (x * &self.work) >> e;
        let z = ((&m_fp - &self.work) * &self.work) / (&m_fp + &self.work);

        let ln_x = BigUint::from(e) * &self.ln2 + atanh_series_times_two(&z, &self.work);
        (ln_x + &self.half_factor) / &self.factor
    }
}

/// Exact fixed-point natural logarithm: `round(ln(x) * 10^decimals)`.
///
/// Convenience wrapper; build an [`LnContext`] once when taking many logarithms.
pub fn ln_scaled(x: &BigUint, decimals: u32) -> BigUint {
    LnContext::new(decimals).ln(x)
}

/// Traversal-count family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// Every edge weighs 1: longest path by number of edges (2.2).
    Unit,
    /// Search Path Count: source to sink (2.5a).
    Spc,
    /// Search Path Link Count: any origin to sink.
    Splc,
    /// Search Path Node Pair: any origin to any destination.
    Spnp,
}

impl Scheme {
    pub fn as_str(&self) -> &'static str {
        match self {
            Scheme::Unit => "unit",
            Scheme::Spc => "spc",
            Scheme::Splc => "splc",
            Scheme::Spnp => "spnp",
        }
    }
}

/// A full weighting: a traversal-count family, optionally in entropy form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weighting {
    pub scheme: Scheme,
    /// Take `ln` of the traversal count (2.8a). `spc + entropy = SPE`.
    pub entropy: bool,
}

impl Weighting {
    pub const UNIT: Weighting = Weighting {
        scheme: Scheme::Unit,
        entropy: false,
    };

    pub fn label(&self) -> String {
        match (self.scheme, self.entropy) {
            (Scheme::Unit, _) => "unit".to_string(),
            (Scheme::Spc, true) => "spe".to_string(),
            (s, true) => format!("{}-entropy", s.as_str()),
            (s, false) => s.as_str().to_string(),
        }
    }

    /// Weights are integer path counts (exact) rather than scaled logs.
    pub fn is_integer_count(&self) -> bool {
        !self.entropy && self.scheme != Scheme::Unit
    }
}

impl std::str::FromStr for Weighting {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (base, entropy) = match s.to_ascii_lowercase().as_str() {
            "unit" => (Scheme::Unit, false),
            "spc" => (Scheme::Spc, false),
            "spe" => (Scheme::Spc, true),
            "splc" => (Scheme::Splc, false),
            "splc-entropy" | "sple" => (Scheme::Splc, true),
            "spnp" => (Scheme::Spnp, false),
            "spnp-entropy" | "spnpe" => (Scheme::Spnp, true),
            other => {
                return Err(format!(
                    "unknown weighting '{}' (expected one of: unit, spc, spe, splc, \
                     splc-entropy, spnp, spnp-entropy)",
                    other
                ))
            }
        };
        Ok(Weighting {
            scheme: base,
            entropy,
        })
    }
}

/// Edge weights indexed by forward CSR edge id.
pub struct EdgeWeights {
    pub weighting: Weighting,
    /// Empty for `Unit`, where every edge is implicitly 1.
    w: Vec<BigUint>,
    /// Edge carries no path under this scheme.
    off_path: Vec<bool>,
    one: BigUint,
    /// Decimal digits of the largest traversal count seen.
    pub max_digits: usize,
    /// Node counts `W_u` and `X_v`, retained for reporting.
    pub node_w: Vec<BigUint>,
    pub node_x: Vec<BigUint>,
    /// Largest traversal count, retained for the overflow diagnostic.
    max_count: Option<BigUint>,
}

impl EdgeWeights {
    /// Largest traversal count seen, for the overflow diagnostic.
    pub fn max_count(&self) -> Option<&BigUint> {
        self.max_count.as_ref()
    }

    #[inline]
    pub fn get_by_id(&self, eid: usize) -> &BigUint {
        if self.w.is_empty() {
            &self.one
        } else {
            &self.w[eid]
        }
    }

    #[inline]
    pub fn is_off_path_edge(&self, eid: usize) -> bool {
        !self.off_path.is_empty() && self.off_path[eid]
    }
}

/// Node path-count vectors of eqs. (2.5b–c): `W_u` counts paths reaching `u`,
/// `X_v` counts paths leaving `v`.
pub struct PathCounts {
    pub w: Vec<BigUint>,
    pub x: Vec<BigUint>,
}

/// Public wrapper over the two counting sweeps, for verification and for
/// callers that want `W` and `X` without materialising edge weights.
pub fn path_counts(
    dag: &Dag,
    topo: &[u32],
    source: usize,
    sink: usize,
    scheme: Scheme,
) -> PathCounts {
    let (w, x) = node_counts(dag, topo, source, sink, scheme);
    PathCounts { w, x }
}

/// Compute the node vectors `W` and `X` for a scheme, in O(N + E) with exact
/// arbitrary-precision integers (eq. 2.18–2.19).
fn node_counts(
    dag: &Dag,
    topo: &[u32],
    source: usize,
    sink: usize,
    scheme: Scheme,
) -> (Vec<BigUint>, Vec<BigUint>) {
    let n = dag.len();

    let synthetic = dag.synthetic_ends();
    let is_synthetic = |v: usize| synthetic.is_some_and(|(s, t)| v == s || v == t);

    // `W_u`: paths reaching u. SPC seeds the source only; SPLC and SPNP seed
    // every node of the network, so each node also counts the trivial path
    // starting at itself. A synthetic source is not an origin.
    let seed_all_origins = matches!(scheme, Scheme::Splc | Scheme::Spnp);
    let mut w = vec![BigUint::zero(); n];
    if seed_all_origins {
        for (v, slot) in w.iter_mut().enumerate() {
            if !is_synthetic(v) {
                *slot = BigUint::one();
            }
        }
    } else {
        w[source] = BigUint::one();
    }
    for &uu in topo {
        let u = uu as usize;
        if w[u].is_zero() {
            continue;
        }
        // Clone once per node, not once per edge.
        let wu = w[u].clone();
        for &vv in dag.neighbors(u) {
            w[vv as usize] += &wu;
        }
    }

    // `X_v`: paths leaving v. SPC and SPLC end at the sink only; SPNP ends at
    // any node of the network. A synthetic sink is not a destination.
    let seed_all_targets = matches!(scheme, Scheme::Spnp);
    let mut x = vec![BigUint::zero(); n];
    if seed_all_targets {
        for (v, slot) in x.iter_mut().enumerate() {
            if !is_synthetic(v) {
                *slot = BigUint::one();
            }
        }
    } else {
        x[sink] = BigUint::one();
    }
    for &vv in topo.iter().rev() {
        let v = vv as usize;
        if x[v].is_zero() {
            continue;
        }
        let xv = x[v].clone();
        for (u, _eid) in dag.predecessors(v) {
            x[u] += &xv;
        }
    }

    // The synthetic ends were left out of the sweeps above. Give them the
    // unit count they have under SPC, so that the edge from the synthetic
    // source to a source carries that source's X, and the edge from a sink to
    // the synthetic sink carries that sink's W.
    if let Some((s, t)) = synthetic {
        if seed_all_origins {
            w[s] = BigUint::one();
        }
        if seed_all_targets {
            x[t] = BigUint::one();
        }
    }

    (w, x)
}

/// Build edge weights for the chosen weighting.
pub fn build_weights(
    dag: &Dag,
    topo: &[u32],
    source: usize,
    sink: usize,
    weighting: Weighting,
) -> EdgeWeights {
    if weighting.scheme == Scheme::Unit {
        return EdgeWeights {
            weighting,
            w: Vec::new(),
            off_path: Vec::new(),
            one: BigUint::one(),
            max_digits: 1,
            node_w: Vec::new(),
            node_x: Vec::new(),
            max_count: None,
        };
    }

    let (node_w, node_x) = node_counts(dag, topo, source, sink, weighting.scheme);
    let n = dag.len();
    let e = dag.edge_count();

    let mut w: Vec<BigUint> = Vec::with_capacity(e);
    w.resize(e, BigUint::zero());
    let mut off_path = vec![false; e];

    // Entropy form uses eq. (2.8a) directly:
    //     G^(spe)_vu = W^(spe)_u + X^(spe)_v = ln(W_u) + ln(X_v)
    // so we take one logarithm per node (2N of them) rather than one per edge
    // of the product W_u * X_v (E of them, each on a several-hundred-digit
    // operand). On the large citation networks this is the dominant saving.
    let (ln_w, ln_x) = if weighting.entropy {
        // One shared context: the scale constants and ln 2 are derived once.
        let ctx = LnContext::new(SPE_DECIMALS);
        let lw: Vec<BigUint> = node_w.iter().map(|c| ctx.ln(c)).collect();
        let lx: Vec<BigUint> = node_x.iter().map(|c| ctx.ln(c)).collect();
        (lw, lx)
    } else {
        (Vec::new(), Vec::new())
    };

    // Track the largest traversal count actually realised on an edge of the
    // network. The edges of a synthetic source or sink are left out: the one
    // into a source carries every path below it and would set the maximum.
    //
    // An earlier version reported max(W) * max(X), which is only an upper
    // bound: those two maxima need not sit on the same edge. On SCOTUS it
    // overstated the largest count as 123 digits against a true 62.
    //
    // For integer counts the product is formed per edge anyway, so tracking the
    // maximum is free. For entropy weights no product is formed, but
    // ln(W_u) + ln(X_v) is monotone in W_u * X_v, so the maximising edge can be
    // found from the sums and its single product computed at the end.
    let mut max_count = BigUint::zero();
    let mut best_entropy: Option<(BigUint, usize, usize)> = None;
    let synthetic = dag.synthetic_ends();
    let synthetic_edge = |u: usize, v: usize| synthetic.is_some_and(|(s, t)| u == s || v == t);

    for u in 0..n {
        let wu = &node_w[u];
        let wu_zero = wu.is_zero();
        for (k, &vv) in dag.neighbors(u).iter().enumerate() {
            let eid = dag.out_edge_id(u, k);
            let v = vv as usize;
            let xv = &node_x[v];
            if wu_zero || xv.is_zero() {
                off_path[eid] = true;
                continue;
            }
            if weighting.entropy {
                let sum = &ln_w[u] + &ln_x[v];
                if !synthetic_edge(u, v) && best_entropy.as_ref().is_none_or(|(b, _, _)| &sum > b) {
                    best_entropy = Some((sum.clone(), u, v));
                }
                w[eid] = sum;
            } else {
                // G_vu = W_u * X_v  (2.5a)
                let count = wu * xv;
                if !synthetic_edge(u, v) && count > max_count {
                    max_count = count.clone();
                }
                w[eid] = count;
            }
        }
    }

    if let Some((_, u, v)) = best_entropy {
        max_count = &node_w[u] * &node_x[v];
    }
    let max_digits = if max_count.is_zero() {
        1
    } else {
        max_count.to_string().len()
    };

    EdgeWeights {
        weighting,
        w,
        off_path,
        one: BigUint::one(),
        max_digits,
        node_w,
        node_x,
        max_count: Some(max_count),
    }
}

/// Render a scaled entropy quantity back to a decimal string.
pub fn format_scaled(value: &BigUint, decimals: u32) -> String {
    let s = value.to_string();
    let d = decimals as usize;
    if s.len() <= d {
        format!("0.{:0>width$}", s, width = d)
    } else {
        format!("{}.{}", &s[..s.len() - d], &s[s.len() - d..])
    }
}

/// Human-readable rendering of a weight under a given weighting.
pub fn render_weight(value: &BigUint, weighting: Weighting) -> String {
    if weighting.entropy {
        format_scaled(value, SPE_DECIMALS)
    } else {
        value.to_string()
    }
}

/// Best-effort `f64` view, for summaries only — never for comparisons.
pub fn approx_f64(value: &BigUint) -> f64 {
    value.to_f64().unwrap_or(f64::INFINITY)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ln_f64(x: &BigUint) -> f64 {
        ln_scaled(x, 12).to_f64().unwrap() / 1e12
    }

    #[test]
    fn ln_matches_f64_for_small_values() {
        for v in [2u32, 3, 10, 12345, 999983] {
            let got = ln_f64(&BigUint::from(v));
            let want = (v as f64).ln();
            assert!((got - want).abs() < 1e-9, "ln({}) = {} vs {}", v, got, want);
        }
    }

    #[test]
    fn ln_is_correct_beyond_f64_range() {
        let x = BigUint::from(10u32).pow(400);
        let got = ln_f64(&x);
        let want = 400.0 * std::f64::consts::LN_10;
        assert!(
            (got - want).abs() < 1e-6,
            "ln(10^400) = {} vs {}",
            got,
            want
        );
    }

    #[test]
    fn ln_has_no_off_by_ln2_at_the_f64_boundary() {
        // Regression guard: the original research helper was low by exactly
        // ln(2) for values above the f64 range.
        for digits in [300u32, 308, 309, 400, 422] {
            let x = BigUint::from(7u32) * BigUint::from(10u32).pow(digits);
            let got = ln_f64(&x);
            let want = 7f64.ln() + (digits as f64) * std::f64::consts::LN_10;
            assert!(
                (got - want).abs() < 1e-6,
                "ln(7e{}) = {} vs {} (off by {})",
                digits,
                got,
                want,
                got - want
            );
        }
    }

    #[test]
    fn ln2_series_is_accurate() {
        let work = pow10(WORK_DECIMALS);
        let got = ln2_fixed(&work);
        let want = BigUint::parse_bytes(b"693147180559945309417232121458176568", 10).unwrap();
        let diff = if got > want {
            &got - &want
        } else {
            &want - &got
        };
        assert!(diff < BigUint::from(1000u32), "ln2 off by {}", diff);
    }

    #[test]
    fn entropy_is_additive_over_the_product_form() {
        // ln(W*X) should equal ln(W) + ln(X) to within rounding (2.8a).
        let w = BigUint::from(123456789u64).pow(7);
        let x = BigUint::from(987654321u64).pow(9);
        let lhs = ln_scaled(&(&w * &x), 18);
        let rhs = ln_scaled(&w, 18) + ln_scaled(&x, 18);
        let diff = if lhs > rhs { lhs - rhs } else { rhs - lhs };
        assert!(diff <= BigUint::from(2u32), "additivity off by {}", diff);
    }
}
