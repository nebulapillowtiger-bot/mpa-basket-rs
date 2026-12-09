//! The command line on an induced interval.
//!
//! An input with several sources or sinks is given a synthetic global source
//! and sink (Section 5). Those two nodes and their edges are an artefact of
//! the construction: they must not be counted as nodes of the network, as
//! critical nodes, as basket members, as covered path nodes, in path lengths
//! or in degrees.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// Two disjoint chains, a-b-c and d-e: two sources, two sinks. The only longest
/// path is a-b-c, so a, b and c are unit-critical and d and e are not.
const TWO_CHAINS: &str = "a b\nb c\nd e\n";

fn write_edges(name: &str, body: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mpa-basket-cli-{}-{}", std::process::id(), name));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("net.edges");
    fs::write(&path, body).unwrap();
    path
}

/// Run the CLI and return (stdout, stderr).
fn run(args: &[&str]) -> (String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mpa-basket"))
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "{:?} failed: {}", args, stderr);
    (String::from_utf8(out.stdout).unwrap(), stderr)
}

fn row<'a>(stdout: &'a str, first: &str) -> Vec<&'a str> {
    stdout
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .find(|cols| cols.first() == Some(&first))
        .unwrap_or_else(|| panic!("no row starting with {first:?} in:\n{stdout}"))
}

#[test]
fn info_reports_the_original_network() {
    let edges = write_edges("info", TWO_CHAINS);
    let (out, _) = run(&["info", edges.to_str().unwrap(), "--degrees"]);

    assert!(out.contains("nodes                5\n"), "{out}");
    assert!(out.contains("sources              2\n"), "{out}");
    assert!(out.contains("sinks                2\n"), "{out}");
    assert!(out.contains("induced interval     true\n"), "{out}");
    assert!(out.contains("longest path (unit)  2\n"), "{out}");
    assert!(out.contains("unit-critical nodes  3 (60.000%)\n"), "{out}");
    assert!(out.contains("weak components      2\n"), "{out}");

    // Out-degrees are 1, 1, 0, 1, 0. The synthetic source has out-degree 2.
    assert_eq!(row(&out, "out"), ["out", "0.600", "1.0", "1", "0.490"]);
    assert_eq!(row(&out, "in"), ["in", "0.600", "1.0", "1", "0.490"]);
}

#[test]
fn basket_excludes_the_synthetic_endpoints() {
    let edges = write_edges("basket", TWO_CHAINS);
    let (out, _) = run(&["basket", edges.to_str().unwrap(), "--all-nodes"]);

    assert!(out.contains("# critical nodes     3\n"), "{out}");
    assert!(
        out.contains("# basket size        3 (60.0000% of 5 nodes)\n"),
        "{out}"
    );
    assert!(out.contains("# induced interval   "), "{out}");
    assert!(
        !out.contains("__SOURCE__") && !out.contains("__SINK__"),
        "{out}"
    );

    let rows: Vec<&str> = out
        .lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .collect();
    assert_eq!(rows.len(), 5);
    assert_eq!(rows.iter().filter(|r| r.ends_with(",true")).count(), 3);
}

#[test]
fn coverage_is_measured_over_original_nodes() {
    let edges = write_edges("coverage", TWO_CHAINS);
    let (out, _) = run(&[
        "coverage",
        edges.to_str().unwrap(),
        "--basket-weights",
        "unit",
        "--path-weights",
        "unit",
        "--budgets",
        "0",
    ]);
    // The main path a-b-c lies wholly in the critical set {a, b, c}.
    assert_eq!(row(&out, "unit"), ["unit", "0", "100.0%", "3"]);
}

#[test]
fn paths_report_original_edges_and_degrees() {
    let edges = write_edges("paths", TWO_CHAINS);
    let (out, _) = run(&["paths", edges.to_str().unwrap(), "--weights", "unit"]);

    assert!(out.contains("# induced interval"), "{out}");
    // a-b-c has 2 edges; the interval objective adds the two synthetic end
    // edges. Its one internal node, b, has out-degree 1.
    assert_eq!(
        row(&out, "longest[unit]"),
        ["longest[unit]", "2", "4", "1.000", "0.000"]
    );
}

#[test]
fn greedy_degree_path_uses_original_degrees() {
    // From a the choice is b, a sink, or c, which leads on to d. In the
    // interval b also has one edge, to the synthetic sink, and would tie with c.
    let edges = write_edges("greedy", "a b\na c\nc d\n");
    let (out, _) = run(&["paths", edges.to_str().unwrap(), "--weights", "unit"]);
    assert_eq!(row(&out, "greedy[degree]")[1], "2", "{out}");
}

#[test]
fn key_route_starts_from_an_original_edge() {
    // Source a has four paths below it and source g has three, so the
    // synthetic edge into a (count 4) outweighs every real edge. The heaviest
    // real edges are g-h and h-i (count 3), against 2 for a-b and a-c.
    let edges = write_edges(
        "keyroute",
        "a b\na c\nb b1\nb b2\nc c1\nc c2\ng h\nh i\ni i1\ni i2\ni i3\n",
    );
    let (out, _) = run(&[
        "paths",
        edges.to_str().unwrap(),
        "--weights",
        "spc",
        "--search",
        "key-route",
    ]);
    // g-h-i-i1: three edges, interval weight 3 + 3 + 3 + 1 + 1, and internal
    // nodes h and i with out-degrees 1 and 3.
    assert_eq!(
        row(&out, "key-route[spc]"),
        ["key-route[spc]", "3", "11", "2.000", "1.000"]
    );
}

#[test]
fn local_searches_start_from_the_heaviest_real_edge() {
    // Forward: the heaviest edge leaving a source is g-h (count 3). The
    // synthetic edge into a is heavier (4), but it is not an edge of the
    // network and a's own edges carry only 2.
    let edges = write_edges(
        "local",
        "a b\na c\nb b1\nb b2\nc c1\nc c2\ng h\nh i\ni i1\ni i2\ni i3\n",
    );
    let (out, _) = run(&[
        "paths",
        edges.to_str().unwrap(),
        "--weights",
        "spc",
        "--search",
        "local",
    ]);
    assert_eq!(
        row(&out, "local[spc]"),
        ["local[spc]", "3", "11", "2.000", "1.000"]
    );

    // Backward, on the same network reversed: the heaviest edge entering a
    // sink is h-g (count 3).
    let edges = write_edges(
        "local-backward",
        "b a\nc a\nb1 b\nb2 b\nc1 c\nc2 c\nh g\ni h\ni1 i\ni2 i\ni3 i\n",
    );
    let (out, _) = run(&[
        "paths",
        edges.to_str().unwrap(),
        "--weights",
        "spc",
        "--search",
        "local-backward",
    ]);
    assert_eq!(
        row(&out, "local-backward[spc]"),
        ["local-backward[spc]", "3", "11", "1.000", "0.000"]
    );
}

#[test]
fn ties_keep_the_smaller_indexed_predecessor() {
    // Appendix B.2.4. Nodes are indexed by first appearance: a, x, r, y, d.
    // Two longest paths reach d, through x (index 1) or y (index 3). The
    // topological order visits y before x, because x also waits for r, so
    // keeping the first predecessor met would give a-y-d.
    let edges = write_edges("ties", "a x\nr x\na y\ny d\nx d\n");
    let dir = edges.with_file_name("paths");
    run(&[
        "paths",
        edges.to_str().unwrap(),
        "--weights",
        "unit",
        "--output-dir",
        dir.to_str().unwrap(),
    ]);
    let path = fs::read_to_string(dir.join("longest_unit_.txt")).unwrap();
    assert_eq!(path, "a\nx\nd\n");
}

#[test]
fn largest_count_is_taken_over_real_edges() {
    // One hub with ten leaves: every real edge carries one path. The synthetic
    // edge into the hub carries ten, which is two digits.
    let body: String = (1..=10).map(|i| format!("h k{i}\n")).collect();
    let edges = write_edges("hub", &body);
    let (_, err) = run(&["basket", edges.to_str().unwrap(), "--weight", "spc"]);
    assert!(
        err.contains("largest traversal count has 1 decimal digits"),
        "{err}"
    );
}

#[test]
fn an_input_with_no_edges_has_no_longest_path() {
    let edges = write_edges("empty", "# no edges\n");
    let (out, _) = run(&["info", edges.to_str().unwrap()]);
    assert!(out.contains("nodes                0\n"), "{out}");
    assert!(out.contains("sources              0\n"), "{out}");
    assert!(out.contains("sinks                0\n"), "{out}");
    assert!(out.contains("longest path (unit)  0\n"), "{out}");
}

#[test]
fn a_true_interval_is_left_alone() {
    let edges = write_edges("chain", "a b\nb c\nc d\n");
    let path = edges.to_str().unwrap();

    let (info, _) = run(&["info", path]);
    assert!(info.contains("induced interval     false\n"), "{info}");
    assert!(info.contains("longest path (unit)  3\n"), "{info}");
    assert!(
        info.contains("unit-critical nodes  4 (100.000%)\n"),
        "{info}"
    );

    let (paths, _) = run(&["paths", path, "--weights", "unit"]);
    assert!(!paths.contains("# induced interval"), "{paths}");
    // Internal nodes b and c both have out-degree 1.
    assert_eq!(
        row(&paths, "longest[unit]"),
        ["longest[unit]", "3", "3", "1.000", "0.000"]
    );

    let (basket, _) = run(&["basket", path]);
    assert!(!basket.contains("# induced interval"), "{basket}");
}

#[test]
fn prepare_counts_the_nodes_it_writes() {
    // c appears only in a self-loop, and one of a->b, b->a is a back-edge, so
    // the clean DAG has 4 nodes and 2 edges.
    let edges = write_edges("prepare", "a b\nb a\nc c\nd e\n");
    let clean = edges.with_file_name("clean.edges");
    let (_, err) = run(&[
        "prepare",
        edges.to_str().unwrap(),
        clean.to_str().unwrap(),
        "--keep-labels",
    ]);

    assert!(err.contains("read      5 nodes, 3 edges"), "{err}");
    assert!(err.contains("dropped 1 back-edge(s)"), "{err}");
    assert!(
        err.contains("dropped 1 node(s) left with no edges"),
        "{err}"
    );
    assert!(err.contains("wrote     4 nodes, 2 edges"), "{err}");

    let written = fs::read_to_string(&clean).unwrap();
    assert!(
        written.contains("# 4 nodes, 2 edges; removed 1 back-edges\n"),
        "{written}"
    );

    // `info` on the prepared file agrees with what `prepare` said it wrote.
    let (info, _) = run(&["info", clean.to_str().unwrap()]);
    assert!(info.contains("nodes                4\n"), "{info}");
    assert!(info.contains("edges                2\n"), "{info}");
}
