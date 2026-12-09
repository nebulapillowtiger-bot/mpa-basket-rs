//! Comparison paths of Section 2.3, plus path measurement helpers.
//!
//! The main paths themselves (longest unit path, SPC and SPE main paths) come
//! from the maximal-weight DP in `basket.rs`. This module supplies the baseline
//! paths the paper compares them against on a network with no embedding:
//!
//! * shortest path by unit length (used throughout Section 4.2)
//! * greedy degree path (Section 2.3.3)
//! * random path (Section 2.3.4)
//!
//! The greedy perpendicular distance (GPD) path and the geodesic of
//! Sections 2.3.1–2.3.2 need an embedding space and a geodesic, so they are
//! only defined for the toy models, not for a DAG loaded from data.

use num_bigint::BigUint;
use num_traits::Zero;

use crate::dag::Dag;
use crate::weights::EdgeWeights;

/// Deterministic, dependency-free PRNG (xoshiro256**), so random paths are
/// reproducible from a seed across platforms.
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn seed_from_u64(seed: u64) -> Self {
        // SplitMix64 to fill the state.
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Rng {
            s: [next(), next(), next(), next()],
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform integer in `[0, n)`, using Lemire's debiased method.
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        let n = n as u64;
        let mut m = (self.next_u64() as u128) * (n as u128);
        let mut low = m as u64;
        if low < n {
            let threshold = n.wrapping_neg() % n;
            while low < threshold {
                m = (self.next_u64() as u128) * (n as u128);
                low = m as u64;
            }
        }
        (m >> 64) as usize
    }
}

/// Shortest source-to-sink path by unit length.
///
/// A single reverse pass over the topological order; ties break towards the
/// smallest node index, matching the deterministic rule of Appendix B.2.4.
pub fn shortest_path_unit(dag: &Dag, topo: &[u32], source: usize, sink: usize) -> Vec<usize> {
    let n = dag.len();
    const INF: u32 = u32::MAX;
    let mut dist = vec![INF; n];
    let mut next = vec![u32::MAX; n];
    dist[sink] = 0;

    for &uu in topo.iter().rev() {
        let u = uu as usize;
        if u == sink {
            continue;
        }
        let mut best = INF;
        let mut best_v = u32::MAX;
        for &vv in dag.neighbors(u) {
            let d = dist[vv as usize];
            if d != INF && d + 1 < best {
                best = d + 1;
                best_v = vv;
            }
        }
        dist[u] = best;
        next[u] = best_v;
    }

    if dist[source] == INF {
        return Vec::new();
    }
    let mut path = vec![source];
    let mut cur = source;
    while cur != sink {
        cur = next[cur] as usize;
        path.push(cur);
    }
    path
}

/// Which degree the greedy degree path should follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DegreeRule {
    /// Highest-degree successor: Section 2.3.3, and the behaviour that
    /// reproduces Table 8 (greedy-degree mean out-degree above the Poisson
    /// baseline).
    Highest,
    /// Lowest-degree successor: the literal reading of eq. (B.2) in
    /// Appendix B.1, which appears to be a typo. Kept for comparison.
    Lowest,
}

/// Which degree measure to rank successors by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DegreeKind {
    Out,
    In,
    Total,
}

#[inline]
fn degree_of(dag: &Dag, v: usize, kind: DegreeKind) -> usize {
    match kind {
        DegreeKind::Out => dag.out_degree_of(v),
        DegreeKind::In => dag.in_degree_of(v),
        DegreeKind::Total => dag.out_degree_of(v) + dag.in_degree_of(v),
    }
}

/// Greedy degree path of Section 2.3.3.
///
/// From the current node, step to the successor with the highest (or lowest)
/// degree; ties break towards the smallest node index. Only successors that can
/// still reach the sink are considered, so the walk always terminates at `t`.
///
/// On an induced interval ([`Dag::synthetic_ends`]) degrees are those of the
/// original graph: the edge every original sink has to the synthetic sink, and
/// every original source has from the synthetic source, is not counted.
pub fn greedy_degree_path(
    dag: &Dag,
    topo: &[u32],
    source: usize,
    sink: usize,
    rule: DegreeRule,
    kind: DegreeKind,
) -> Vec<usize> {
    let reaches = reaches_sink(dag, topo, sink);
    if !reaches[source] {
        return Vec::new();
    }
    let synthetic_ends = dag.synthetic_ends() == Some((source, sink));

    let degree = |v: usize| -> usize {
        let d = degree_of(dag, v, kind);
        if !synthetic_ends {
            return d;
        }
        // Only an original sink links to the synthetic sink, and only an
        // original source is linked from the synthetic source.
        let to_sink = usize::from(dag.neighbors(v) == [sink as u32]);
        let from_source =
            usize::from(dag.in_degree_of(v) == 1 && dag.predecessors(v).all(|(u, _)| u == source));
        match kind {
            DegreeKind::Out => d - to_sink,
            DegreeKind::In => d - from_source,
            DegreeKind::Total => d - to_sink - from_source,
        }
    };

    let mut path = vec![source];
    let mut cur = source;
    while cur != sink {
        let mut best: Option<(usize, u32)> = None;
        for &vv in dag.neighbors(cur) {
            let v = vv as usize;
            if !reaches[v] {
                continue;
            }
            let d = degree(v);
            let better = match best {
                None => true,
                Some((bd, _)) => match rule {
                    DegreeRule::Highest => d > bd,
                    DegreeRule::Lowest => d < bd,
                },
            };
            if better {
                best = Some((d, vv));
            }
        }
        match best {
            Some((_, vv)) => {
                cur = vv as usize;
                path.push(cur);
            }
            None => break,
        }
    }
    path
}

/// Random path of Section 2.3.4: step uniformly at random among successors.
///
/// Restricted to successors that can still reach the sink, so the walk always
/// completes. As the paper notes, this does not sample uniformly from the set
/// of all source-to-sink paths.
pub fn random_path(
    dag: &Dag,
    topo: &[u32],
    source: usize,
    sink: usize,
    rng: &mut Rng,
) -> Vec<usize> {
    let reaches = reaches_sink(dag, topo, sink);
    if !reaches[source] {
        return Vec::new();
    }

    let mut path = vec![source];
    let mut cur = source;
    let mut candidates: Vec<u32> = Vec::new();
    while cur != sink {
        candidates.clear();
        for &vv in dag.neighbors(cur) {
            if reaches[vv as usize] {
                candidates.push(vv);
            }
        }
        if candidates.is_empty() {
            break;
        }
        let pick = candidates[rng.below(candidates.len())] as usize;
        path.push(pick);
        cur = pick;
    }
    path
}

/// Mark every node that can reach `sink`.
fn reaches_sink(dag: &Dag, topo: &[u32], sink: usize) -> Vec<bool> {
    let mut reaches = vec![false; dag.len()];
    reaches[sink] = true;
    for &uu in topo.iter().rev() {
        let u = uu as usize;
        if reaches[u] {
            continue;
        }
        for &vv in dag.neighbors(u) {
            if reaches[vv as usize] {
                reaches[u] = true;
                break;
            }
        }
    }
    reaches
}

/// Weight `L^(G)(P)` of a path under a given weighting (2.1).
///
/// Returns `None` if consecutive nodes in `path` are not joined by an edge.
pub fn path_weight(dag: &Dag, path: &[usize], weights: &EdgeWeights) -> Option<BigUint> {
    let mut total = BigUint::zero();
    for pair in path.windows(2) {
        let (u, v) = (pair[0], pair[1]);
        let mut found = None;
        for (k, &vv) in dag.neighbors(u).iter().enumerate() {
            if vv as usize == v {
                found = Some(dag.out_edge_id(u, k));
                break;
            }
        }
        let eid = found?;
        total += weights.get_by_id(eid);
    }
    Some(total)
}

/// Summary of node degrees along a path, as reported in Tables 8 and D.5.
pub struct DegreeStats {
    pub mean: f64,
    pub median: f64,
    pub std_dev: f64,
    pub count: usize,
}

/// Out-degree statistics along a path, excluding the endpoints (the source and
/// sink of the interval), matching the convention of Table 8.
pub fn degree_stats(dag: &Dag, path: &[usize], kind: DegreeKind) -> DegreeStats {
    if path.len() <= 2 {
        return DegreeStats {
            mean: f64::NAN,
            median: f64::NAN,
            std_dev: f64::NAN,
            count: 0,
        };
    }
    let mut vals: Vec<f64> = path[1..path.len() - 1]
        .iter()
        .map(|&v| degree_of(dag, v, kind) as f64)
        .collect();

    let count = vals.len();
    let mean = vals.iter().sum::<f64>() / count as f64;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / count as f64;
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if count % 2 == 1 {
        vals[count / 2]
    } else {
        0.5 * (vals[count / 2 - 1] + vals[count / 2])
    };

    DegreeStats {
        mean,
        median,
        std_dev: var.sqrt(),
        count,
    }
}

// ---------------------------------------------------------------------------
// Main path search strategies (Appendix A.3)
// ---------------------------------------------------------------------------

use crate::weights::EdgeWeights as EW;

/// How the main path is searched for.
///
/// The paper's Appendix A.3 notes that results are "sensitive to path-selection
/// strategy (local versus global versus key-route)", and pajek offers all
/// three. They agree less often than one might expect, which is itself an
/// argument for the paper's basket approach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchStrategy {
    /// Maximise the total path weight by dynamic programming over the whole
    /// DAG: eqs. (2.3), (2.7) and (2.10). O(N + E).
    Global,
    /// Greedy forward construction: from the source, repeatedly take the
    /// highest-weight outgoing edge. O(E) in the worst case. This is the
    /// classic local search of Hummon and Doreian.
    Local,
    /// Greedy backward construction: from the sink, repeatedly take the
    /// highest-weight incoming edge. Appendix A.3's "backward local search
    /// (revealing convergent streams)".
    LocalBackward,
    /// Start from the single highest-weight edge in the DAG — the key route —
    /// then extend greedily backwards to a source and forwards to a sink.
    KeyRoute,
}

impl std::str::FromStr for SearchStrategy {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().replace('_', "-").as_str() {
            "global" => Ok(SearchStrategy::Global),
            "local" | "local-forward" => Ok(SearchStrategy::Local),
            "local-backward" | "backward" => Ok(SearchStrategy::LocalBackward),
            "key-route" | "keyroute" => Ok(SearchStrategy::KeyRoute),
            other => Err(format!(
                "unknown search strategy '{}' (expected global, local, \
                 local-backward or key-route)",
                other
            )),
        }
    }
}

impl SearchStrategy {
    pub fn label(&self) -> &'static str {
        match self {
            SearchStrategy::Global => "global",
            SearchStrategy::Local => "local",
            SearchStrategy::LocalBackward => "local-backward",
            SearchStrategy::KeyRoute => "key-route",
        }
    }
}

/// Step forward from `u` to the successor joined by the heaviest edge.
/// Ties break towards the smallest node index.
fn heaviest_successor(dag: &Dag, u: usize, w: &EW, reaches: &[bool]) -> Option<usize> {
    let mut best: Option<(&num_bigint::BigUint, usize)> = None;
    for (k, &vv) in dag.neighbors(u).iter().enumerate() {
        let v = vv as usize;
        if !reaches[v] {
            continue;
        }
        let eid = dag.out_edge_id(u, k);
        if w.is_off_path_edge(eid) {
            continue;
        }
        let weight = w.get_by_id(eid);
        if best.is_none_or(|(b, _)| weight > b) {
            best = Some((weight, v));
        }
    }
    best.map(|(_, v)| v)
}

/// Step backward from `v` to the predecessor joined by the heaviest edge.
fn heaviest_predecessor(dag: &Dag, v: usize, w: &EW, from_source: &[bool]) -> Option<usize> {
    let mut best: Option<(num_bigint::BigUint, usize)> = None;
    for (u, eid) in dag.predecessors(v) {
        if !from_source[u] || w.is_off_path_edge(eid) {
            continue;
        }
        let weight = w.get_by_id(eid).clone();
        if best.as_ref().is_none_or(|(b, _)| &weight > b) {
            best = Some((weight, u));
        }
    }
    best.map(|(_, u)| u)
}

/// Nodes that can still reach the sink.
fn reaches_sink_mask(dag: &Dag, topo: &[u32], sink: usize) -> Vec<bool> {
    let mut r = vec![false; dag.len()];
    r[sink] = true;
    for &uu in topo.iter().rev() {
        let u = uu as usize;
        if r[u] {
            continue;
        }
        for &v in dag.neighbors(u) {
            if r[v as usize] {
                r[u] = true;
                break;
            }
        }
    }
    r
}

/// Nodes reachable from the source.
fn from_source_mask(dag: &Dag, topo: &[u32], source: usize) -> Vec<bool> {
    let mut r = vec![false; dag.len()];
    r[source] = true;
    for &uu in topo {
        let u = uu as usize;
        if !r[u] {
            continue;
        }
        for &v in dag.neighbors(u) {
            r[v as usize] = true;
        }
    }
    r
}

/// Greedy local main path, forward from the source (Appendix A.3).
///
/// On an induced interval ([`Dag::synthetic_ends`]) the walk begins with the
/// heaviest edge leaving any source of the network, which is the usual rule
/// for a network with several sources. The edges of the synthetic source are
/// not edges of the network and do not take part in that choice.
pub fn local_main_path(dag: &Dag, topo: &[u32], source: usize, sink: usize, w: &EW) -> Vec<usize> {
    let reaches = reaches_sink_mask(dag, topo, sink);
    if !reaches[source] {
        return Vec::new();
    }
    let mut path = vec![source];
    let mut cur = source;
    if dag.synthetic_ends() == Some((source, sink)) {
        let mut best: Option<(&num_bigint::BigUint, usize, usize)> = None;
        for &ss in dag.neighbors(source) {
            let s0 = ss as usize;
            for (k, &vv) in dag.neighbors(s0).iter().enumerate() {
                let v = vv as usize;
                let eid = dag.out_edge_id(s0, k);
                if v == sink || !reaches[v] || w.is_off_path_edge(eid) {
                    continue;
                }
                let weight = w.get_by_id(eid);
                if best.is_none_or(|(b, _, _)| weight > b) {
                    best = Some((weight, s0, v));
                }
            }
        }
        if let Some((_, s0, v)) = best {
            path.extend([s0, v]);
            cur = v;
        }
    }
    while cur != sink {
        match heaviest_successor(dag, cur, w, &reaches) {
            Some(v) => {
                cur = v;
                path.push(v);
            }
            None => break,
        }
    }
    path
}

/// Greedy local main path, backward from the sink (Appendix A.3).
pub fn local_backward_main_path(
    dag: &Dag,
    topo: &[u32],
    source: usize,
    sink: usize,
    w: &EW,
) -> Vec<usize> {
    let from_src = from_source_mask(dag, topo, source);
    if !from_src[sink] {
        return Vec::new();
    }
    let mut path = vec![sink];
    let mut cur = sink;
    // On an induced interval, begin with the heaviest edge entering any sink
    // of the network; the synthetic sink's own edges take no part.
    if dag.synthetic_ends() == Some((source, sink)) {
        let mut best: Option<(&num_bigint::BigUint, usize, usize)> = None;
        for (t0, _) in dag.predecessors(sink) {
            for (u, eid) in dag.predecessors(t0) {
                if u == source || !from_src[u] || w.is_off_path_edge(eid) {
                    continue;
                }
                let weight = w.get_by_id(eid);
                if best.is_none_or(|(b, _, _)| weight > b) {
                    best = Some((weight, t0, u));
                }
            }
        }
        if let Some((_, t0, u)) = best {
            path.extend([t0, u]);
            cur = u;
        }
    }
    while cur != source {
        match heaviest_predecessor(dag, cur, w, &from_src) {
            Some(u) => {
                cur = u;
                path.push(u);
            }
            None => break,
        }
    }
    path.reverse();
    path
}

/// Key-route main path: start from the heaviest edge in the DAG, then extend
/// greedily backwards to a source and forwards to a sink (Appendix A.3).
///
/// On an induced interval ([`Dag::synthetic_ends`]) the edges of the synthetic
/// source and sink are not candidates for the key route: the edge from the
/// synthetic source to an original source carries every path leaving that
/// source, so it would otherwise outweigh every real edge below it.
pub fn key_route_main_path(
    dag: &Dag,
    topo: &[u32],
    source: usize,
    sink: usize,
    w: &EW,
) -> Vec<usize> {
    let reaches = reaches_sink_mask(dag, topo, sink);
    let from_src = from_source_mask(dag, topo, source);
    let synthetic_ends = dag.synthetic_ends() == Some((source, sink));

    // Locate the key route: the single heaviest edge on a source-to-sink path.
    let mut best: Option<(num_bigint::BigUint, usize, usize)> = None;
    for (u, &is_reachable) in from_src.iter().enumerate() {
        if !is_reachable {
            continue;
        }
        for (k, &vv) in dag.neighbors(u).iter().enumerate() {
            let v = vv as usize;
            if !reaches[v] || (synthetic_ends && (u == source || v == sink)) {
                continue;
            }
            let eid = dag.out_edge_id(u, k);
            if w.is_off_path_edge(eid) {
                continue;
            }
            let weight = w.get_by_id(eid).clone();
            if best.as_ref().is_none_or(|(b, _, _)| &weight > b) {
                best = Some((weight, u, v));
            }
        }
    }
    let (_, ku, kv) = match best {
        Some(x) => x,
        None => return Vec::new(),
    };

    // Backwards from the key edge's tail to a source.
    let mut head = vec![ku];
    let mut cur = ku;
    while cur != source {
        match heaviest_predecessor(dag, cur, w, &from_src) {
            Some(u) => {
                cur = u;
                head.push(u);
            }
            None => break,
        }
    }
    head.reverse();

    // Forwards from the key edge's head to a sink.
    let mut tail = vec![kv];
    let mut cur = kv;
    while cur != sink {
        match heaviest_successor(dag, cur, w, &reaches) {
            Some(v) => {
                cur = v;
                tail.push(v);
            }
            None => break,
        }
    }

    head.extend(tail);
    head
}

/// Key-route main paths for the `k` heaviest edges, not just the single
/// heaviest.
///
/// Appendix A.3 refers to key-*document* paths in the plural, and the earlier
/// `dag-analysis` library exposed `key_route_main_paths`. Different key routes
/// often surface different parts of the network, which is the same multiplicity
/// argument the paper makes for baskets.
///
/// Returns up to `k` paths, ordered by descending key-edge weight, skipping any
/// route whose path duplicates one already found. Synthetic interval ends are
/// handled as in [`key_route_main_path`].
pub fn key_route_main_paths(
    dag: &Dag,
    topo: &[u32],
    source: usize,
    sink: usize,
    w: &EW,
    k: usize,
) -> Vec<Vec<usize>> {
    let reaches = reaches_sink_mask(dag, topo, sink);
    let from_src = from_source_mask(dag, topo, source);
    let synthetic_ends = dag.synthetic_ends() == Some((source, sink));

    // Collect every on-path edge with its weight, then take the k heaviest.
    let mut candidates: Vec<(num_bigint::BigUint, usize, usize)> = Vec::new();
    for (u, &is_reachable) in from_src.iter().enumerate() {
        if !is_reachable {
            continue;
        }
        for (i, &vv) in dag.neighbors(u).iter().enumerate() {
            let v = vv as usize;
            if !reaches[v] || (synthetic_ends && (u == source || v == sink)) {
                continue;
            }
            let eid = dag.out_edge_id(u, i);
            if w.is_off_path_edge(eid) {
                continue;
            }
            candidates.push((w.get_by_id(eid).clone(), u, v));
        }
    }
    // Descending by weight; ties break towards the smaller endpoints so the
    // result is deterministic.
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    let mut out: Vec<Vec<usize>> = Vec::new();
    for (_, ku, kv) in candidates.into_iter() {
        if out.len() >= k {
            break;
        }
        let mut head = vec![ku];
        let mut cur = ku;
        while cur != source {
            match heaviest_predecessor(dag, cur, w, &from_src) {
                Some(u) => {
                    cur = u;
                    head.push(u);
                }
                None => break,
            }
        }
        head.reverse();

        let mut cur = kv;
        head.push(kv);
        while cur != sink {
            match heaviest_successor(dag, cur, w, &reaches) {
                Some(v) => {
                    cur = v;
                    head.push(v);
                }
                None => break,
            }
        }

        if !out.contains(&head) {
            out.push(head);
        }
    }
    out
}
