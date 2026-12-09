//! DAG loading, topological ordering, and induced-interval construction.
//!
//! Implements the formal definitions of Section 2.1.1 of "Understanding Main
//! Path Analysis" (Price & Evans).
//!
//! The graph is held in compressed sparse row (CSR) form, forward and reverse.
//! Every edge has a stable integer id equal to its CSR slot, so edge weights
//! live in a flat `Vec` indexed by that id rather than a
//! `HashMap<(usize, usize), _>`. That removes all hashing from the inner loops
//! of the O(N + E) sweeps, which dominate runtime on the million-node networks.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::fs;

/// Compact adjacency representation of a DAG, forward and reverse.
pub struct Dag {
    /// Forward CSR offsets, length n + 1.
    offsets: Vec<u64>,
    /// Forward CSR targets, length E.
    targets: Vec<u32>,
    /// Reverse CSR offsets, length n + 1.
    rev_offsets: Vec<u64>,
    /// Reverse CSR sources, length E.
    rev_sources: Vec<u32>,
    /// For each reverse slot, the forward edge id of the same edge.
    rev_edge_ids: Vec<u64>,
    /// Original node label for each internal index.
    pub labels: Vec<String>,
    /// The synthetic source and sink, when this is an induced interval.
    synthetic_ends: Option<(u32, u32)>,
}

impl Dag {
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn edge_count(&self) -> usize {
        self.targets.len()
    }

    /// The synthetic source and sink of an induced interval, if this DAG is
    /// one (see [`build_interval`]).
    ///
    /// Those two nodes and their edges are an artefact of the construction,
    /// not part of the network. The weightings and searches consult this so
    /// that wherever a definition speaks of the nodes or edges of the network,
    /// the synthetic ones are left out.
    #[inline]
    pub fn synthetic_ends(&self) -> Option<(usize, usize)> {
        self.synthetic_ends.map(|(s, t)| (s as usize, t as usize))
    }

    /// Record that `source` and `sink` are synthetic nodes added to induce an
    /// interval. [`build_interval`] does this; call it yourself only if you
    /// attach a global source and sink by hand.
    pub fn set_synthetic_ends(&mut self, source: usize, sink: usize) {
        assert!(source < self.len() && sink < self.len());
        self.synthetic_ends = Some((source as u32, sink as u32));
    }

    /// Successor nodes of `u`.
    #[inline]
    pub fn neighbors(&self, u: usize) -> &[u32] {
        let lo = self.offsets[u] as usize;
        let hi = self.offsets[u + 1] as usize;
        &self.targets[lo..hi]
    }

    /// Forward edge id of the `k`-th out-edge of `u`.
    #[inline]
    pub fn out_edge_id(&self, u: usize, k: usize) -> usize {
        self.offsets[u] as usize + k
    }

    /// Range of forward edge ids leaving `u`.
    #[inline]
    pub fn out_edges(&self, u: usize) -> std::ops::Range<usize> {
        self.offsets[u] as usize..self.offsets[u + 1] as usize
    }

    /// Predecessors of `v`, paired with the forward edge id of each in-edge.
    #[inline]
    pub fn predecessors(&self, v: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let lo = self.rev_offsets[v] as usize;
        let hi = self.rev_offsets[v + 1] as usize;
        self.rev_sources[lo..hi]
            .iter()
            .zip(self.rev_edge_ids[lo..hi].iter())
            .map(|(&u, &e)| (u as usize, e as usize))
    }

    #[inline]
    pub fn in_degree_of(&self, v: usize) -> usize {
        (self.rev_offsets[v + 1] - self.rev_offsets[v]) as usize
    }

    #[inline]
    pub fn out_degree_of(&self, u: usize) -> usize {
        (self.offsets[u + 1] - self.offsets[u]) as usize
    }

    /// Build from an explicit edge list over `n` nodes.
    ///
    /// Adjacency slices are sorted so that tie-breaking downstream is
    /// deterministic (Appendix B.2.4).
    pub fn from_edges(n: usize, edges: &[(u32, u32)], labels: Vec<String>) -> Self {
        assert!(n <= u32::MAX as usize, "node count exceeds u32 index space");

        // ---- forward CSR (counting sort, no per-node Vec allocation) ----
        let mut offsets = vec![0u64; n + 1];
        for &(u, _) in edges {
            offsets[u as usize + 1] += 1;
        }
        for u in 0..n {
            offsets[u + 1] += offsets[u];
        }

        let mut cursor: Vec<u64> = offsets[..n].to_vec();
        let mut targets = vec![0u32; edges.len()];
        for &(u, v) in edges {
            let slot = &mut cursor[u as usize];
            targets[*slot as usize] = v;
            *slot += 1;
        }
        for u in 0..n {
            let lo = offsets[u] as usize;
            let hi = offsets[u + 1] as usize;
            targets[lo..hi].sort_unstable();
        }

        // ---- reverse CSR, carrying the forward edge id ----
        let mut rev_offsets = vec![0u64; n + 1];
        for &v in &targets {
            rev_offsets[v as usize + 1] += 1;
        }
        for v in 0..n {
            rev_offsets[v + 1] += rev_offsets[v];
        }

        let mut rev_cursor: Vec<u64> = rev_offsets[..n].to_vec();
        let mut rev_sources = vec![0u32; targets.len()];
        let mut rev_edge_ids = vec![0u64; targets.len()];
        for u in 0..n {
            let lo = offsets[u] as usize;
            let hi = offsets[u + 1] as usize;
            for (eid, &target) in targets.iter().enumerate().take(hi).skip(lo) {
                let v = target as usize;
                let slot = &mut rev_cursor[v];
                rev_sources[*slot as usize] = u as u32;
                rev_edge_ids[*slot as usize] = eid as u64;
                *slot += 1;
            }
        }

        Dag {
            offsets,
            targets,
            rev_offsets,
            rev_sources,
            rev_edge_ids,
            labels,
            synthetic_ends: None,
        }
    }

    /// Kahn topological sort. Returns `Err` if the input contains a cycle.
    ///
    /// Seeded in increasing index order and using a FIFO queue, so the order is
    /// reproducible across runs and platforms.
    pub fn topological_sort(&self) -> Result<Vec<u32>, String> {
        let n = self.len();
        let mut in_degree: Vec<u32> = (0..n).map(|v| self.in_degree_of(v) as u32).collect();

        let mut order: Vec<u32> = Vec::with_capacity(n);
        for (v, &degree) in in_degree.iter().enumerate() {
            if degree == 0 {
                order.push(v as u32);
            }
        }

        let mut head = 0usize;
        while head < order.len() {
            let u = order[head] as usize;
            head += 1;
            for &v in self.neighbors(u) {
                let d = &mut in_degree[v as usize];
                *d -= 1;
                if *d == 0 {
                    order.push(v);
                }
            }
        }

        if order.len() != n {
            return Err(format!(
                "input is not acyclic: {} of {} nodes lie on or after a cycle",
                n - order.len(),
                n
            ));
        }
        Ok(order)
    }

    pub fn sources(&self) -> Vec<u32> {
        (0..self.len())
            .filter(|&v| self.in_degree_of(v) == 0)
            .map(|v| v as u32)
            .collect()
    }

    pub fn sinks(&self) -> Vec<u32> {
        (0..self.len())
            .filter(|&v| self.out_degree_of(v) == 0)
            .map(|v| v as u32)
            .collect()
    }
}

/// Result of loading an edge list.
pub struct Loaded {
    pub dag: Dag,
    /// Index of the (possibly synthetic) single source.
    pub source: usize,
    /// Index of the (possibly synthetic) single sink.
    pub sink: usize,
    /// True when synthetic global source/sink nodes were added.
    pub induced: bool,
    pub original_nodes: usize,
    pub original_edges: usize,
}

/// Intern a label, tying the borrowed key to the lifetime of the file buffer so
/// no per-node `String` allocation is needed for repeat occurrences.
#[inline]
fn intern<'a>(map: &mut HashMap<&'a str, u32>, labels: &mut Vec<String>, s: &'a str) -> u32 {
    match map.entry(s) {
        Entry::Occupied(e) => *e.get(),
        Entry::Vacant(e) => {
            let idx = labels.len() as u32;
            labels.push(s.to_string());
            e.insert(idx);
            idx
        }
    }
}

/// Load a whitespace/comma/tab delimited edge list, one `u v` pair per line.
///
/// Lines beginning with `#` or `%` are ignored, as is any third column.
/// Edges are taken as `u -> v` as written; pass `reverse` when your citation
/// file lists `citing cited` and you want information-flow order.
pub type LoadedEdgeList = (usize, Vec<(u32, u32)>, Vec<String>);

pub fn load_edge_list(
    path: &str,
    has_header: bool,
    reverse: bool,
) -> Result<LoadedEdgeList, String> {
    let content = fs::read_to_string(path).map_err(|e| format!("cannot read {}: {}", path, e))?;

    // One pass, interning labels as we go. Capacity guesses keep rehashing down
    // on the large citation networks.
    let approx_lines = content.len() / 24 + 16;
    let mut label_to_idx: HashMap<&str, u32> = HashMap::with_capacity(approx_lines);
    let mut labels: Vec<String> = Vec::with_capacity(approx_lines);
    let mut edges: Vec<(u32, u32)> = Vec::with_capacity(approx_lines);

    let mut self_loops = 0usize;
    let mut malformed = 0usize;

    for (i, raw) in content.lines().enumerate() {
        if i == 0 && has_header {
            continue;
        }
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('%') {
            continue;
        }

        let mut parts = line
            .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
            .filter(|s| !s.is_empty());
        let (a, b) = match (parts.next(), parts.next()) {
            (Some(a), Some(b)) => (a, b),
            _ => {
                malformed += 1;
                continue;
            }
        };
        let (a, b) = if reverse { (b, a) } else { (a, b) };

        let u = intern(&mut label_to_idx, &mut labels, a);
        let v = intern(&mut label_to_idx, &mut labels, b);
        if u == v {
            self_loops += 1;
            continue;
        }
        edges.push((u, v));
    }

    // Deduplicate without hashing pairs: sort then dedup.
    let before = edges.len();
    edges.sort_unstable();
    edges.dedup();
    let duplicates = before - edges.len();

    if self_loops > 0 {
        eprintln!("note: dropped {} self-loop(s)", self_loops);
    }
    if duplicates > 0 {
        eprintln!("note: dropped {} duplicate edge(s)", duplicates);
    }
    if malformed > 0 {
        eprintln!("note: skipped {} unparseable line(s)", malformed);
    }

    Ok((labels.len(), edges, labels))
}

/// Build the induced interval DAG `D(s,t)` used throughout Section 5: when the
/// input has multiple sources or sinks, attach a synthetic global source to
/// every source and a synthetic global sink from every sink.
///
/// Per Section 5 this leaves the SPC and SPE path counts on the original edges
/// unchanged, and adds one to both the height and the depth of every node under
/// unit weights.
pub fn build_interval(
    n: usize,
    edges: Vec<(u32, u32)>,
    mut labels: Vec<String>,
    force: bool,
) -> Loaded {
    let original_nodes = n;
    let original_edges = edges.len();

    let probe = Dag::from_edges(n, &edges, labels.clone());
    let sources = probe.sources();
    let sinks = probe.sinks();

    if sources.len() == 1 && sinks.len() == 1 && !force {
        let source = sources[0] as usize;
        let sink = sinks[0] as usize;
        return Loaded {
            dag: probe,
            source,
            sink,
            induced: false,
            original_nodes,
            original_edges,
        };
    }
    drop(probe);

    let mut edges = edges;
    edges.reserve(sources.len() + sinks.len() + 1);
    let global_source = n as u32;
    let global_sink = n as u32 + 1;
    labels.push("__SOURCE__".to_string());
    labels.push("__SINK__".to_string());

    for &s in &sources {
        edges.push((global_source, s));
    }
    for &t in &sinks {
        edges.push((t, global_sink));
    }
    if sources.is_empty() && sinks.is_empty() {
        // Degenerate input with no edges at all.
        edges.push((global_source, global_sink));
    }

    let mut dag = Dag::from_edges(n + 2, &edges, labels);
    dag.set_synthetic_ends(global_source as usize, global_sink as usize);
    Loaded {
        dag,
        source: global_source as usize,
        sink: global_sink as usize,
        induced: true,
        original_nodes,
        original_edges,
    }
}

/// Result of breaking cycles in a raw edge list.
pub struct Decycled {
    pub edges: Vec<(u32, u32)>,
    pub removed: Vec<(u32, u32)>,
}

/// Break every cycle by depth-first back-edge elimination.
///
/// Section 5 notes that raw citation data "often produces directed networks
/// with a few cycles ... such as the multiple 'publication' dates assigned to
/// documents ... or simply errors in the data", and that these are removed
/// before analysis. This performs that step in one pass rather than requiring a
/// separate Python pre-processing script, which matters on the 16.5M-edge US
/// Patent network.
///
/// The traversal is iterative — no recursion limit — and visits nodes in
/// ascending index order, so the same input always yields the same DAG.
pub fn remove_cycles(n: usize, edges: &[(u32, u32)]) -> Decycled {
    // Forward adjacency with sorted targets, so the DFS is deterministic.
    let mut offsets = vec![0u64; n + 1];
    for &(u, _) in edges {
        offsets[u as usize + 1] += 1;
    }
    for u in 0..n {
        offsets[u + 1] += offsets[u];
    }
    let mut cursor: Vec<u64> = offsets[..n].to_vec();
    let mut targets = vec![0u32; edges.len()];
    for &(u, v) in edges {
        let slot = &mut cursor[u as usize];
        targets[*slot as usize] = v;
        *slot += 1;
    }
    for u in 0..n {
        let (lo, hi) = (offsets[u] as usize, offsets[u + 1] as usize);
        targets[lo..hi].sort_unstable();
    }

    const WHITE: u8 = 0;
    const GREY: u8 = 1;
    const BLACK: u8 = 2;
    let mut colour = vec![WHITE; n];
    let mut removed: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();

    // Stack frames hold (node, next child offset).
    let mut stack: Vec<(u32, u64)> = Vec::new();
    for root in 0..n {
        if colour[root] != WHITE {
            continue;
        }
        colour[root] = GREY;
        stack.push((root as u32, offsets[root]));

        while let Some(&mut (u, ref mut next)) = stack.last_mut() {
            let end = offsets[u as usize + 1];
            if *next < end {
                let v = targets[*next as usize];
                *next += 1;
                match colour[v as usize] {
                    // v is on the current stack: (u, v) closes a cycle.
                    GREY => {
                        removed.insert((u, v));
                    }
                    WHITE => {
                        colour[v as usize] = GREY;
                        stack.push((v, offsets[v as usize]));
                    }
                    _ => {}
                }
            } else {
                colour[u as usize] = BLACK;
                stack.pop();
            }
        }
    }

    let kept: Vec<(u32, u32)> = edges
        .iter()
        .copied()
        .filter(|e| !removed.contains(e))
        .collect();
    let mut removed: Vec<(u32, u32)> = removed.into_iter().collect();
    removed.sort_unstable();

    Decycled {
        edges: kept,
        removed,
    }
}
