//! `mpa-basket` — generalised criticality and basket extraction for DAGs.
//!
//! A fast, exact implementation of the methods in
//! *Understanding Main Path Analysis* (H.C.W. Price & T.S. Evans,
//! [arXiv:2512.12355](https://arxiv.org/abs/2512.12355)).
//!
//! The library computes, for any DAG:
//!
//! * traversal-count edge weights — SPC, SPLC, SPNP (Section 2.2, Appendix A.3)
//! * their entropy forms, `SPE = ln(SPC)` (Section 2.2.3)
//! * generalised height, depth and criticality (Section 2.5)
//! * baskets `B^(G)(f)` and basket coverage `phi(P,B)` (eqs. 2.16–2.17)
//! * main paths and the comparison paths of Section 2.3
//!
//! All path counts use exact arbitrary-precision integers, and entropies are
//! computed in fixed-point rather than `f64`, so results are reproducible and
//! free of the precision artefacts discussed in Section 2.6 and Appendix B.2.

pub mod basket;
pub mod dag;
pub mod paths;
pub mod stats;
pub mod weights;

pub use basket::{compute_criticality, coverage, select_basket, Basket, Criticality};
pub use dag::{build_interval, load_edge_list, Dag, Loaded};
pub use paths::{DegreeKind, DegreeRule, Rng};
pub use weights::{build_weights, EdgeWeights, Scheme, Weighting};

/// Convenience: load an edge list, induce an interval, and topologically sort.
pub fn prepare(
    path: &str,
    has_header: bool,
    reverse: bool,
    force_interval: bool,
) -> Result<(Loaded, Vec<u32>), String> {
    let (n, edges, labels) = load_edge_list(path, has_header, reverse)?;
    let loaded = build_interval(n, edges, labels, force_interval);
    let topo = loaded.dag.topological_sort()?;
    Ok((loaded, topo))
}
